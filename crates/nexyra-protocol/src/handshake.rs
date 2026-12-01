//! X25519 のハンドシェイクとセッション。
//!
//! 双方が公開鍵を 1 フレームずつ交換し、共有値から AEAD の鍵とノンスを派生する。
//! 署名は行わないため、相手の身元は認証されない（中間者攻撃は防げない）。
//! 認証が必要な場合は、この後に署名や事前共有の指紋確認を足すこと。
//!
//! 同じセッションで複数のテンソルを送るときは、送受信のたびにノンスの
//! カウンタを進める（チャンク数だけ進める）。順序は両側で一致させること。

use nexyra_core::{Error, Result};

use crate::crypto;
use crate::sha256::derive_session;
use crate::x25519::x25519;
use crate::{recv_tensor_encrypted, send_tensor_encrypted, MessageType, MuxConnection, TensorMeta};

/// X25519 のベースポイント（u = 9）。
pub const BASE_POINT: [u8; 32] = {
    let mut b = [0u8; 32];
    b[0] = 9;
    b
};

/// 秘密鍵から公開鍵を作る。
pub fn public_key(secret: &[u8; 32]) -> Result<[u8; 32]> {
    x25519(secret, &BASE_POINT)
}

/// ハンドシェイク後のセッション鍵。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Session {
    key: [u8; 32],
    nonce: [u8; 12],
    counter: u32,
}

impl Session {
    /// 派生した AEAD 鍵。
    pub fn key(&self) -> &[u8; 32] {
        &self.key
    }

    /// 現在のノンス。
    pub fn nonce(&self) -> [u8; 12] {
        let mut nonce = self.nonce;
        let base = u32::from_le_bytes([nonce[8], nonce[9], nonce[10], nonce[11]]);
        nonce[8..12].copy_from_slice(&base.wrapping_add(self.counter).to_le_bytes());
        nonce
    }

    /// このセッションで暗号化してテンソルを送る。
    pub fn send_tensor(
        &mut self,
        mux: &mut MuxConnection,
        stream: u32,
        meta: &TensorMeta,
        data: &[u8],
    ) -> Result<()> {
        let nonce = self.nonce();
        send_tensor_encrypted(mux, stream, meta, data, &self.key, &nonce)?;
        self.advance(meta, data.len());
        Ok(())
    }

    /// このセッションで暗号化されたテンソルを受信する。
    pub fn recv_tensor(
        &mut self,
        mux: &mut MuxConnection,
        stream: u32,
    ) -> Result<(TensorMeta, Vec<u8>)> {
        let nonce = self.nonce();
        let (meta, data) = recv_tensor_encrypted(mux, stream, &self.key, &nonce)?;
        self.advance(&meta, data.len());
        Ok((meta, data))
    }

    fn advance(&mut self, meta: &TensorMeta, len: usize) {
        let chunks = if len == 0 {
            1
        } else {
            len.div_ceil(meta.chunk_size as usize)
        };
        self.counter = self.counter.wrapping_add(chunks as u32);
    }
}

/// 1 ストリーム上でハンドシェイクし、セッションを作る。
///
/// 両側が同時に呼ぶこと（各自が公開鍵を送ってから相手のを待つ）。
/// `label` は用途ごとに変える。相手の公開鍵が不正（小位数など）ならエラー。
pub fn handshake(
    mux: &mut MuxConnection,
    stream: u32,
    secret: &[u8; 32],
    label: &[u8],
) -> Result<Session> {
    let public = public_key(secret)?;
    mux.send(stream, MessageType::Auth, public.to_vec())?;
    let frame = mux.recv(stream)?;
    if frame.kind != MessageType::Auth {
        return Err(Error::invalid_argument(format!(
            "handshake: expected auth, got {:?}",
            frame.kind
        )));
    }
    if frame.payload.len() != 32 {
        return Err(Error::invalid_argument(format!(
            "handshake: public key must be 32 bytes, got {}",
            frame.payload.len()
        )));
    }
    let mut peer = [0u8; 32];
    peer.copy_from_slice(&frame.payload);
    let shared = x25519(secret, &peer)?;
    let (key, nonce) = derive_session(&shared, label)?;
    Ok(Session {
        key,
        nonce,
        counter: 0,
    })
}

/// 署名付きハンドシェイク。相手の署名鍵を検証してからセッションを作る。
///
/// 各側は `X25519 公開鍵 || Ed25519 公開鍵 || 署名`（32+32+64 バイト）を送る。
/// 署名は `X25519 公開鍵 || Ed25519 公開鍵 || label` に対して行う。
/// `expected_peer` を渡すと、相手の署名鍵が一致することを要求する（TOFU を避ける）。
pub fn handshake_authenticated(
    mux: &mut MuxConnection,
    stream: u32,
    secret: &[u8; 32],
    signing_seed: &[u8; 32],
    expected_peer: Option<&[u8; 32]>,
    label: &[u8],
) -> Result<(Session, [u8; 32])> {
    let x_public = public_key(secret)?;
    let ed_public = crate::ed25519::public_key(signing_seed);
    let mut signed = Vec::with_capacity(64 + label.len());
    signed.extend_from_slice(&x_public);
    signed.extend_from_slice(&ed_public);
    signed.extend_from_slice(label);
    let signature = crate::ed25519::sign(signing_seed, &signed);

    let mut payload = Vec::with_capacity(128);
    payload.extend_from_slice(&x_public);
    payload.extend_from_slice(&ed_public);
    payload.extend_from_slice(&signature);
    mux.send(stream, MessageType::Auth, payload)?;

    let frame = mux.recv(stream)?;
    if frame.kind != MessageType::Auth || frame.payload.len() != 128 {
        return Err(Error::invalid_argument(
            "handshake: authenticated auth frame must be 128 bytes",
        ));
    }
    let peer_x: [u8; 32] = frame.payload[..32].try_into().expect("length checked");
    let peer_ed: [u8; 32] = frame.payload[32..64].try_into().expect("length checked");
    let peer_sig: [u8; 64] = frame.payload[64..].try_into().expect("length checked");
    if let Some(expected) = expected_peer {
        if expected != &peer_ed {
            return Err(Error::invalid_argument(
                "handshake: peer signing key does not match",
            ));
        }
    }
    let mut transcript = Vec::with_capacity(64 + label.len());
    transcript.extend_from_slice(&peer_x);
    transcript.extend_from_slice(&peer_ed);
    transcript.extend_from_slice(label);
    crate::ed25519::verify(&peer_ed, &transcript, &peer_sig)?;

    let shared = x25519(secret, &peer_x)?;
    let (key, nonce) = derive_session(&shared, label)?;
    Ok((
        Session {
            key,
            nonce,
            counter: 0,
        },
        peer_ed,
    ))
}

/// ハンドシェイクで受け取った鍵で、単発の AEAD 暗号化を行う。
///
/// セッションを使わない簡単な用途向け。ノンスの再利用を避けるため、
/// 呼び出し側で `nonce` をメッセージごとに変えること。
pub fn seal(session: &Session, nonce: &[u8; 12], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    crypto::encrypt(session.key(), nonce, aad, plaintext)
}

/// [`seal`] の逆。
pub fn open(session: &Session, nonce: &[u8; 12], aad: &[u8], ciphertext: &[u8]) -> Result<Vec<u8>> {
    crypto::decrypt(session.key(), nonce, aad, ciphertext)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Connection;
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    fn pair() -> (MuxConnection, MuxConnection) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = thread::spawn(move || {
            MuxConnection::new(
                Connection::connect(&addr.to_string(), Duration::from_secs(5)).unwrap(),
            )
        });
        let (stream, _) = listener.accept().unwrap();
        let server = MuxConnection::new(Connection::new(stream).unwrap());
        (client.join().unwrap(), server)
    }

    fn meta(len: u64) -> TensorMeta {
        TensorMeta {
            name: "hs".into(),
            dtype: 0,
            shape: vec![len],
            data_len: len,
            chunk_size: 256,
        }
    }

    #[test]
    fn handshake_derives_same_key() {
        let (mut a, mut b) = pair();
        let sa = [11u8; 32];
        let sb = [22u8; 32];
        let ta = thread::spawn(move || handshake(&mut a, 1, &sa, b"nexyra-test").unwrap());
        let sb_session = handshake(&mut b, 1, &sb, b"nexyra-test").unwrap();
        let sa_session = ta.join().unwrap();
        assert_eq!(sa_session.key(), sb_session.key());
        assert_eq!(sa_session.nonce(), sb_session.nonce());
    }

    #[test]
    fn session_transfers_multiple_tensors() {
        let (mut a, mut b) = pair();
        let ta = thread::spawn(move || {
            let mut session = handshake(&mut a, 1, &[3u8; 32], b"labels").unwrap();
            for i in 0..2u8 {
                let data = vec![i + 1; 300];
                session.send_tensor(&mut a, 2, &meta(300), &data).unwrap();
            }
            session
        });
        let mut session = handshake(&mut b, 1, &[4u8; 32], b"labels").unwrap();
        for i in 0..2u8 {
            let (m, got) = session.recv_tensor(&mut b, 2).unwrap();
            assert_eq!(m.data_len, 300);
            assert_eq!(got, vec![i + 1; 300]);
        }
        let sender = ta.join().unwrap();
        assert_eq!(sender.key(), session.key());
        // 2 テンソル × 2 チャンクずつ進んでいる。
        assert_eq!(sender.nonce(), session.nonce());
    }

    #[test]
    fn authenticated_handshake_verifies_peer() {
        let (mut a, mut b) = pair();
        let seed_a = [0x11u8; 32];
        let seed_b = [0x22u8; 32];
        let ed_a = crate::ed25519::public_key(&seed_a);
        let ed_b = crate::ed25519::public_key(&seed_b);
        let ta = thread::spawn(move || {
            handshake_authenticated(&mut a, 1, &[1u8; 32], &seed_a, Some(&ed_b), b"auth").unwrap()
        });
        let (sb, peer_a) =
            handshake_authenticated(&mut b, 1, &[2u8; 32], &seed_b, Some(&ed_a), b"auth").unwrap();
        let (sa, peer_b) = ta.join().unwrap();
        assert_eq!(peer_a, ed_a);
        assert_eq!(peer_b, ed_b);
        assert_eq!(sa.key(), sb.key());
    }

    #[test]
    fn authenticated_handshake_rejects_wrong_peer_key() {
        let (mut a, mut b) = pair();
        let seed_a = [0x33u8; 32];
        let seed_b = [0x44u8; 32];
        let ta = thread::spawn(move || {
            let _ = handshake_authenticated(&mut a, 1, &[3u8; 32], &seed_a, None, b"auth");
        });
        // 相手の署名鍵が違うと拒否する。
        let wrong = [0x55u8; 32];
        let result = handshake_authenticated(&mut b, 1, &[4u8; 32], &seed_b, Some(&wrong), b"auth");
        let _ = ta.join();
        assert!(result.is_err());
    }

    #[test]
    fn seal_and_open_roundtrip() {
        let (mut a, mut b) = pair();
        let ta = thread::spawn(move || handshake(&mut a, 1, &[5u8; 32], b"seal").unwrap());
        let session = handshake(&mut b, 1, &[6u8; 32], b"seal").unwrap();
        let peer = ta.join().unwrap();
        let nonce = [9u8; 12];
        let sealed = seal(&peer, &nonce, b"aad", b"secret");
        assert_eq!(open(&session, &nonce, b"aad", &sealed).unwrap(), b"secret");
        assert!(open(&session, &nonce, b"other", &sealed).is_err());
    }
}
