//! # nexyra-protocol
//!
//! Nexyra Protocol のフレーム表現。TCP 上で固定長ヘッダ + 可変長ペイロードを
//! やり取りするための最小実装で、外部 crate に依存しない。
//!
//! ## フレーム
//!
//! ```text
//! magic(4) | version(1) | type(1) | flags(2) | stream(4) | length(4) | payload
//! ```
//!
//! すべてリトルエンディアン。ヘッダは 16 バイトで、`length` はペイロード長。
//! バージョン不一致・未知の種別・未知のフラグ・大きすぎるペイロードは拒否する。
//!
//! 設計上の位置づけはリポジトリ直下の `docs/protocol.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use nexyra_core::{Error, Result};

mod messages;
mod mux;
mod tensor;
mod transport;

pub use messages::{
    decode_heartbeat, decode_hello, decode_node_info, encode_heartbeat, encode_hello,
    encode_node_info, Hello,
};
pub use mux::MuxConnection;
pub use tensor::{
    recv_tensor, recv_tensor_acked, recv_tensor_encrypted, recv_tensors, send_tensor,
    send_tensor_acked, send_tensor_acked_adaptive, send_tensor_acked_retry, send_tensor_encrypted,
    send_tensors, CongestionWindow, TensorMeta, MAX_TENSOR_BYTES, MAX_TENSOR_RANK,
};
pub use transport::Connection;

pub mod crypto;
pub mod ed25519;
pub mod handshake;
pub mod sha256;
pub mod sha512;
pub mod x25519;

pub use crypto::{decrypt, encrypt};
pub use handshake::{handshake, handshake_authenticated, public_key, Session};
pub use sha256::{derive_session, sha256};
pub use sha512::sha512;
pub use x25519::x25519;

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-protocol";

/// フレーム先頭のマジック。
pub const MAGIC: [u8; 4] = *b"NXYR";

/// プロトコルバージョン。
///
/// v2 で `NodeInfo` に GPU 一覧を追加した。v1 とは相互運用できない。
pub const VERSION: u8 = 2;

/// 固定ヘッダ長（バイト）。
pub const HEADER_LEN: usize = 16;

/// 1 フレームのペイロード上限（16 MiB）。
pub const MAX_PAYLOAD: usize = 16 * 1024 * 1024;

/// ペイロードが圧縮されている。
pub const FLAG_COMPRESSED: u16 = 1 << 0;
/// ペイロードが量子化されている。
pub const FLAG_QUANTIZED: u16 = 1 << 1;
/// テンソル転送の最終チャンク。
pub const FLAG_FINAL_CHUNK: u16 = 1 << 2;

/// 定義済みフラグのビットマスク。
pub const KNOWN_FLAGS: u16 = FLAG_COMPRESSED | FLAG_QUANTIZED | FLAG_FINAL_CHUNK;

/// メッセージ種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MessageType {
    /// バージョンと機能フラグの交換。
    Hello = 0x01,
    /// 公開鍵認証。
    Auth = 0x02,
    /// ノードの参加・離脱・ハートビート。
    Membership = 0x03,
    /// トポロジと資源情報。
    Topology = 0x04,
    /// テンソルのメタデータ。
    TensorMeta = 0x10,
    /// テンソルのチャンク。
    TensorChunk = 0x11,
    /// チャンクの受信確認・再送要求。
    TensorAck = 0x12,
    /// 計算グラフの実行要求。
    GraphExec = 0x20,
    /// 計算グラフの実行結果。
    GraphResult = 0x21,
    /// 集合通信。
    Collective = 0x30,
    /// エラー。
    Error = 0x40,
    /// 疎通確認。
    Ping = 0x41,
    /// 疎通確認への応答。
    Pong = 0x42,
}

impl MessageType {
    /// 数値から変換する。未知の値は `None`。
    pub const fn from_u8(value: u8) -> Option<Self> {
        Some(match value {
            0x01 => Self::Hello,
            0x02 => Self::Auth,
            0x03 => Self::Membership,
            0x04 => Self::Topology,
            0x10 => Self::TensorMeta,
            0x11 => Self::TensorChunk,
            0x12 => Self::TensorAck,
            0x20 => Self::GraphExec,
            0x21 => Self::GraphResult,
            0x30 => Self::Collective,
            0x40 => Self::Error,
            0x41 => Self::Ping,
            0x42 => Self::Pong,
            _ => return None,
        })
    }

    /// 数値表現。
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// 1 つのフレーム。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// メッセージ種別。
    pub kind: MessageType,
    /// フラグ（`FLAG_*` のビット和）。
    pub flags: u16,
    /// 多重化用のストリーム ID。
    pub stream: u32,
    /// ペイロード。
    pub payload: Vec<u8>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_argument(format!("protocol: {}", message.into()))
}

impl Frame {
    /// ペイロード付きのフレームを作る。
    pub fn new(kind: MessageType, stream: u32, payload: impl Into<Vec<u8>>) -> Result<Self> {
        let payload = payload.into();
        if payload.len() > MAX_PAYLOAD {
            return Err(invalid(format!(
                "payload is {} bytes (max {MAX_PAYLOAD})",
                payload.len()
            )));
        }
        Ok(Self {
            kind,
            flags: 0,
            stream,
            payload,
        })
    }

    /// フラグを設定する。未知のビットは拒否する。
    pub fn with_flags(mut self, flags: u16) -> Result<Self> {
        if flags & !KNOWN_FLAGS != 0 {
            return Err(invalid(format!("unknown flags 0x{flags:04x}")));
        }
        self.flags = flags;
        Ok(self)
    }

    /// このフレームの符号化後バイト数。
    pub fn encoded_len(&self) -> usize {
        HEADER_LEN + self.payload.len()
    }

    /// バイト列へ符号化する。
    pub fn encode(&self) -> Result<Vec<u8>> {
        let len = u32::try_from(self.payload.len()).map_err(|_| Error::Overflow)?;
        if self.payload.len() > MAX_PAYLOAD {
            return Err(invalid("payload too large"));
        }
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(&MAGIC);
        out.push(VERSION);
        out.push(self.kind.as_u8());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.stream.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// 先頭から 1 フレームを復号する。
    ///
    /// ヘッダまたはペイロードが不足している場合は `Ok(None)`。
    /// 復号できた場合は `(frame, consumed_bytes)` を返す（後続のフレームは残る）。
    pub fn decode(bytes: &[u8]) -> Result<Option<(Self, usize)>> {
        if bytes.len() < HEADER_LEN {
            return Ok(None);
        }
        if bytes[0..4] != MAGIC {
            return Err(invalid("bad magic"));
        }
        if bytes[4] != VERSION {
            return Err(invalid(format!("unsupported version {}", bytes[4])));
        }
        let Some(kind) = MessageType::from_u8(bytes[5]) else {
            return Err(invalid(format!("unknown message type 0x{:02x}", bytes[5])));
        };
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        if flags & !KNOWN_FLAGS != 0 {
            return Err(invalid(format!("unknown flags 0x{flags:04x}")));
        }
        let stream = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let length = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if length > MAX_PAYLOAD {
            return Err(invalid(format!("payload {length} exceeds {MAX_PAYLOAD}")));
        }
        let end = HEADER_LEN + length;
        let Some(payload) = bytes.get(HEADER_LEN..end) else {
            return Ok(None);
        };
        Ok(Some((
            Self {
                kind,
                flags,
                stream,
                payload: payload.to_vec(),
            },
            end,
        )))
    }
}

/// 断片化したバイト列からフレームを順に取り出すデコーダ。
#[derive(Debug, Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
}

impl FrameDecoder {
    /// 空のデコーダ。
    pub fn new() -> Self {
        Self::default()
    }

    /// 受信したバイト列を追加する。
    ///
    /// 復号前のバッファが上限（`MAX_PAYLOAD + HEADER_LEN`）を超える場合は
    /// `Error::InvalidArgument`。呼び出し側は [`FrameDecoder::next_frame`] で
    /// 取り出しながら追加すること。
    pub fn push(&mut self, bytes: &[u8]) -> Result<()> {
        let cap = MAX_PAYLOAD + HEADER_LEN;
        if self.buf.len().saturating_add(bytes.len()) > cap {
            return Err(invalid("decoder buffer overflow"));
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    /// バッファ先頭のフレームを 1 つ取り出す。不足していれば `Ok(None)`。
    pub fn next_frame(&mut self) -> Result<Option<Frame>> {
        let Some((frame, used)) = Frame::decode(&self.buf)? else {
            return Ok(None);
        };
        self.buf.drain(..used);
        Ok(Some(frame))
    }

    /// 復号待ちのバイト数。
    pub fn buffered(&self) -> usize {
        self.buf.len()
    }

    /// 復号待ちのバイトが無いか。
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

/// リトルエンディアンの `u32` を追記する。
pub fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// 先頭からリトルエンディアンの `u32` を読み、`pos` を進める。
pub fn get_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    let end = pos.checked_add(4).ok_or(Error::Overflow)?;
    let slice = bytes
        .get(*pos..end)
        .ok_or_else(|| invalid("truncated u32"))?;
    *pos = end;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// リトルエンディアンの `u64` を追記する。
pub fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// 先頭からリトルエンディアンの `u64` を読み、`pos` を進める。
pub fn get_u64(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let end = pos.checked_add(8).ok_or(Error::Overflow)?;
    let slice = bytes
        .get(*pos..end)
        .ok_or_else(|| invalid("truncated u64"))?;
    *pos = end;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// リトルエンディアンの `u16` を追記する。
pub fn put_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// 先頭からリトルエンディアンの `u16` を読み、`pos` を進める。
pub fn get_u16(bytes: &[u8], pos: &mut usize) -> Result<u16> {
    let end = pos.checked_add(2).ok_or(Error::Overflow)?;
    let slice = bytes
        .get(*pos..end)
        .ok_or_else(|| invalid("truncated u16"))?;
    *pos = end;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

/// 長さ（u32）+ UTF-8 バイト列で文字列を追記する。
pub fn put_string(out: &mut Vec<u8>, value: &str) -> Result<()> {
    let len = u32::try_from(value.len()).map_err(|_| Error::Overflow)?;
    if value.len() > 64 * 1024 {
        return Err(invalid("string too long"));
    }
    put_u32(out, len);
    out.extend_from_slice(value.as_bytes());
    Ok(())
}

/// 先頭から文字列を読み、`pos` を進める。
pub fn get_string(bytes: &[u8], pos: &mut usize) -> Result<String> {
    let len = get_u32(bytes, pos)? as usize;
    if len > 64 * 1024 {
        return Err(invalid("string too long"));
    }
    let end = pos.checked_add(len).ok_or(Error::Overflow)?;
    let slice = bytes
        .get(*pos..end)
        .ok_or_else(|| invalid("truncated string"))?;
    *pos = end;
    String::from_utf8(slice.to_vec()).map_err(|_| invalid("string is not valid UTF-8"))
}

/// `f32` の列をリトルエンディアンのバイト列にする。
///
/// テンソルの転送で使う。長さの上限は [`MAX_PAYLOAD`]（呼び出し側で確認）。
pub fn encode_f32(values: &[f32]) -> Result<Vec<u8>> {
    let bytes = values.len().checked_mul(4).ok_or(Error::Overflow)?;
    if bytes > MAX_PAYLOAD {
        return Err(invalid("f32 payload too large"));
    }
    let mut out = Vec::with_capacity(bytes);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(out)
}

/// [`encode_f32`] の逆。長さが 4 の倍数でなければエラー。
pub fn decode_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(invalid("f32 payload length is not a multiple of 4"));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_flags() {
        let f = Frame::new(MessageType::TensorChunk, 7, vec![1, 2, 3])
            .unwrap()
            .with_flags(FLAG_FINAL_CHUNK)
            .unwrap();
        let bytes = f.encode().unwrap();
        assert_eq!(bytes.len(), HEADER_LEN + 3);
        let (got, used) = Frame::decode(&bytes).unwrap().unwrap();
        assert_eq!(used, bytes.len());
        assert_eq!(got, f);
    }

    #[test]
    fn rejects_bad_header_fields() {
        let f = Frame::new(MessageType::Ping, 0, vec![]).unwrap();
        let mut bytes = f.encode().unwrap();
        bytes[0] = b'X';
        assert!(Frame::decode(&bytes).is_err());

        let mut bytes = f.encode().unwrap();
        bytes[4] = 99;
        assert!(Frame::decode(&bytes).is_err());

        let mut bytes = f.encode().unwrap();
        bytes[5] = 0x77;
        assert!(Frame::decode(&bytes).is_err());

        let mut bytes = f.encode().unwrap();
        bytes[6] = 0x80;
        assert!(Frame::decode(&bytes).is_err());

        let mut bytes = f.encode().unwrap();
        let len = (MAX_PAYLOAD as u32 + 1).to_le_bytes();
        bytes[12..16].copy_from_slice(&len);
        assert!(Frame::decode(&bytes).is_err());
    }

    #[test]
    fn incomplete_frames_are_none() {
        let f = Frame::new(MessageType::Hello, 1, b"abc".to_vec()).unwrap();
        let bytes = f.encode().unwrap();
        for cut in 0..bytes.len() {
            assert!(Frame::decode(&bytes[..cut]).unwrap().is_none(), "{cut}");
        }
        assert!(Frame::decode(&bytes).unwrap().is_some());
    }

    #[test]
    fn decoder_handles_byte_by_byte_and_multiple_frames() {
        let a = Frame::new(MessageType::Hello, 1, b"a".to_vec()).unwrap();
        let b = Frame::new(MessageType::Ping, 2, b"bb".to_vec()).unwrap();
        let mut stream = a.encode().unwrap();
        stream.extend_from_slice(&b.encode().unwrap());

        let mut dec = FrameDecoder::new();
        let mut out = Vec::new();
        for &byte in &stream {
            dec.push(&[byte]).unwrap();
            while let Some(f) = dec.next_frame().unwrap() {
                out.push(f);
            }
        }
        assert_eq!(out, vec![a, b]);
        assert!(dec.is_empty());
    }

    #[test]
    fn decoder_buffer_limit() {
        let mut dec = FrameDecoder::new();
        let big = vec![0u8; MAX_PAYLOAD];
        dec.push(&big).unwrap();
        assert!(dec.push(&big).is_err());
    }

    #[test]
    fn helpers_roundtrip() {
        let mut out = Vec::new();
        put_u32(&mut out, 42);
        put_string(&mut out, "ねくしら").unwrap();
        let mut pos = 0;
        assert_eq!(get_u32(&out, &mut pos).unwrap(), 42);
        assert_eq!(get_string(&out, &mut pos).unwrap(), "ねくしら");
        assert_eq!(pos, out.len());
        assert!(get_u32(&out, &mut pos).is_err());
    }

    #[test]
    fn max_payload_is_enforced() {
        assert!(Frame::new(MessageType::TensorChunk, 0, vec![0u8; MAX_PAYLOAD + 1]).is_err());
        let f = Frame::new(MessageType::TensorChunk, 0, vec![0u8; MAX_PAYLOAD]).unwrap();
        assert_eq!(f.encoded_len(), HEADER_LEN + MAX_PAYLOAD);
    }

    #[test]
    fn f32_slice_roundtrip() {
        let values = [0.0f32, -1.5, 3.25, f32::MAX, f32::MIN_POSITIVE];
        let bytes = encode_f32(&values).unwrap();
        assert_eq!(bytes.len(), values.len() * 4);
        assert_eq!(decode_f32(&bytes).unwrap(), values);
        assert!(decode_f32(&bytes[..3]).is_err());
        assert_eq!(decode_f32(&[]).unwrap(), Vec::<f32>::new());
    }
}
