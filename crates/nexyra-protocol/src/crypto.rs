//! チャンク暗号化用の ChaCha20-Poly1305 AEAD。
//!
//! RFC 8439 の ChaCha20 と Poly1305 を実装する。鍵は 32 バイト、ノンスは
//! 12 バイト。`encrypt` は暗号文の末尾に 16 バイトのタグを付ける。
//! 鍵共有・公開鍵認証は呼び出し側の責務で、ここでは共通鍵の AEAD だけを提供する。
//!
//! 外部 crate を使わない方針のため自前実装だが、RFC のテストベクトルで検証している。
//! ただし監査は受けていないため、本番では実績のある実装の利用を検討すること。

use nexyra_core::{Error, Result};

/// ChaCha20 の 1 ブロック（64 バイト）。
fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut state = [0u32; 16];
    state[0] = 0x6170_7865;
    state[1] = 0x3320_646e;
    state[2] = 0x7962_2d32;
    state[3] = 0x6b20_6574;
    for i in 0..8 {
        state[4 + i] =
            u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
    }
    state[12] = counter;
    for i in 0..3 {
        state[13 + i] = u32::from_le_bytes([
            nonce[i * 4],
            nonce[i * 4 + 1],
            nonce[i * 4 + 2],
            nonce[i * 4 + 3],
        ]);
    }
    let mut x = state;
    for _ in 0..10 {
        quarter_round(&mut x, 0, 4, 8, 12);
        quarter_round(&mut x, 1, 5, 9, 13);
        quarter_round(&mut x, 2, 6, 10, 14);
        quarter_round(&mut x, 3, 7, 11, 15);
        quarter_round(&mut x, 0, 5, 10, 15);
        quarter_round(&mut x, 1, 6, 11, 12);
        quarter_round(&mut x, 2, 7, 8, 13);
        quarter_round(&mut x, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let v = x[i].wrapping_add(state[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

/// `data` を `counter` から始まる鍵ストリームで XOR する。
fn chacha20_xor(key: &[u8; 32], counter: u32, nonce: &[u8; 12], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut ctr = counter;
    for chunk in data.chunks(64) {
        let block = chacha20_block(key, ctr, nonce);
        for (i, &b) in chunk.iter().enumerate() {
            out.push(b ^ block[i]);
        }
        ctr = ctr.wrapping_add(1);
    }
    out
}

fn load32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Poly1305 の MAC（16 バイト）。
fn poly1305(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    let r0 = load32(key, 0) & 0x3ff_ffff;
    let r1 = (load32(key, 3) >> 2) & 0x3ff_ff03;
    let r2 = (load32(key, 6) >> 4) & 0x3ff_c0ff;
    let r3 = (load32(key, 9) >> 6) & 0x3f0_3fff;
    let r4 = (load32(key, 12) >> 8) & 0x00f_ffff;
    let r = [r0, r1, r2, r3, r4];
    let s = [r1 * 5, r2 * 5, r3 * 5, r4 * 5];
    let mut h = [0u32; 5];

    let mut blocks = msg.chunks_exact(16);
    for m in &mut blocks {
        h[0] += load32(m, 0) & 0x3ff_ffff;
        h[1] += (load32(m, 3) >> 2) & 0x3ff_ffff;
        h[2] += (load32(m, 6) >> 4) & 0x3ff_ffff;
        h[3] += (load32(m, 9) >> 6) & 0x3ff_ffff;
        h[4] += (load32(m, 12) >> 8) | (1 << 24);
        poly_mul_reduce(&mut h, &r, &s);
    }
    let rem = blocks.remainder();
    if !rem.is_empty() {
        let mut buf = [0u8; 17];
        buf[..rem.len()].copy_from_slice(rem);
        buf[rem.len()] = 1;
        h[0] += load32(&buf, 0) & 0x3ff_ffff;
        h[1] += (load32(&buf, 3) >> 2) & 0x3ff_ffff;
        h[2] += (load32(&buf, 6) >> 4) & 0x3ff_ffff;
        h[3] += (load32(&buf, 9) >> 6) & 0x3ff_ffff;
        h[4] += load32(&buf, 12) >> 8;
        poly_mul_reduce(&mut h, &r, &s);
    }

    // 最終キャリー。
    let mut c = h[1] >> 26;
    h[1] &= 0x3ff_ffff;
    h[2] += c;
    c = h[2] >> 26;
    h[2] &= 0x3ff_ffff;
    h[3] += c;
    c = h[3] >> 26;
    h[3] &= 0x3ff_ffff;
    h[4] += c;
    c = h[4] >> 26;
    h[4] &= 0x3ff_ffff;
    h[0] += c * 5;
    c = h[0] >> 26;
    h[0] &= 0x3ff_ffff;
    h[1] += c;

    // h + -p を計算し、h >= p ならそちらを選ぶ。
    let mut g = [0u32; 5];
    g[0] = h[0] + 5;
    c = g[0] >> 26;
    g[0] &= 0x3ff_ffff;
    g[1] = h[1] + c;
    c = g[1] >> 26;
    g[1] &= 0x3ff_ffff;
    g[2] = h[2] + c;
    c = g[2] >> 26;
    g[2] &= 0x3ff_ffff;
    g[3] = h[3] + c;
    c = g[3] >> 26;
    g[3] &= 0x3ff_ffff;
    g[4] = h[4].wrapping_add(c).wrapping_sub(1 << 26);
    let mask = if g[4] & 0x8000_0000 != 0 {
        0
    } else {
        0xffff_ffff
    };
    for i in 0..5 {
        h[i] = (h[i] & !mask) | (g[i] & mask);
    }

    let f0 = h[0] | (h[1] << 26);
    let f1 = (h[1] >> 6) | (h[2] << 20);
    let f2 = (h[2] >> 12) | (h[3] << 14);
    let f3 = (h[3] >> 18) | (h[4] << 8);

    let mut out = [0u8; 16];
    let mut carry = f0 as u64 + load32(key, 16) as u64;
    out[0..4].copy_from_slice(&(carry as u32).to_le_bytes());
    carry = f1 as u64 + load32(key, 20) as u64 + (carry >> 32);
    out[4..8].copy_from_slice(&(carry as u32).to_le_bytes());
    carry = f2 as u64 + load32(key, 24) as u64 + (carry >> 32);
    out[8..12].copy_from_slice(&(carry as u32).to_le_bytes());
    carry = f3 as u64 + load32(key, 28) as u64 + (carry >> 32);
    out[12..16].copy_from_slice(&(carry as u32).to_le_bytes());
    out
}

fn poly_mul_reduce(h: &mut [u32; 5], r: &[u32; 5], s: &[u32; 4]) {
    let d0 = h[0] as u64 * r[0] as u64
        + h[1] as u64 * s[3] as u64
        + h[2] as u64 * s[2] as u64
        + h[3] as u64 * s[1] as u64
        + h[4] as u64 * s[0] as u64;
    let d1 = h[0] as u64 * r[1] as u64
        + h[1] as u64 * r[0] as u64
        + h[2] as u64 * s[3] as u64
        + h[3] as u64 * s[2] as u64
        + h[4] as u64 * s[1] as u64;
    let d2 = h[0] as u64 * r[2] as u64
        + h[1] as u64 * r[1] as u64
        + h[2] as u64 * r[0] as u64
        + h[3] as u64 * s[3] as u64
        + h[4] as u64 * s[2] as u64;
    let d3 = h[0] as u64 * r[3] as u64
        + h[1] as u64 * r[2] as u64
        + h[2] as u64 * r[1] as u64
        + h[3] as u64 * r[0] as u64
        + h[4] as u64 * s[3] as u64;
    let d4 = h[0] as u64 * r[4] as u64
        + h[1] as u64 * r[3] as u64
        + h[2] as u64 * r[2] as u64
        + h[3] as u64 * r[1] as u64
        + h[4] as u64 * r[0] as u64;

    let mut c = d0 >> 26;
    h[0] = (d0 as u32) & 0x3ff_ffff;
    let d1 = d1 + c;
    c = d1 >> 26;
    h[1] = (d1 as u32) & 0x3ff_ffff;
    let d2 = d2 + c;
    c = d2 >> 26;
    h[2] = (d2 as u32) & 0x3ff_ffff;
    let d3 = d3 + c;
    c = d3 >> 26;
    h[3] = (d3 as u32) & 0x3ff_ffff;
    let d4 = d4 + c;
    c = d4 >> 26;
    h[4] = (d4 as u32) & 0x3ff_ffff;
    h[0] += (c as u32) * 5;
    c = (h[0] >> 26) as u64;
    h[0] &= 0x3ff_ffff;
    h[1] += c as u32;
}

fn pad16(out: &mut Vec<u8>, len: usize) {
    let rem = len % 16;
    if rem != 0 {
        out.extend(std::iter::repeat(0u8).take(16 - rem));
    }
}

/// 32 バイト鍵と 12 バイトノンスで暗号化する。戻り値は暗号文 + 16 バイトタグ。
pub fn encrypt(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    let poly_key = {
        let block = chacha20_block(key, 0, nonce);
        let mut k = [0u8; 32];
        k.copy_from_slice(&block[..32]);
        k
    };
    let mut ciphertext = chacha20_xor(key, 1, nonce, plaintext);
    let mut mac = Vec::with_capacity(aad.len() + ciphertext.len() + 32);
    mac.extend_from_slice(aad);
    pad16(&mut mac, aad.len());
    mac.extend_from_slice(&ciphertext);
    pad16(&mut mac, ciphertext.len());
    mac.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac.extend_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    let tag = poly1305(&poly_key, &mac);
    ciphertext.extend_from_slice(&tag);
    ciphertext
}

/// [`encrypt`] の逆。タグが合わなければ `Error::InvalidArgument`。
pub fn decrypt(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], ciphertext: &[u8]) -> Result<Vec<u8>> {
    if ciphertext.len() < 16 {
        return Err(Error::invalid_argument("aead: ciphertext is too short"));
    }
    let (body, tag) = ciphertext.split_at(ciphertext.len() - 16);
    let poly_key = {
        let block = chacha20_block(key, 0, nonce);
        let mut k = [0u8; 32];
        k.copy_from_slice(&block[..32]);
        k
    };
    let mut mac = Vec::with_capacity(aad.len() + body.len() + 32);
    mac.extend_from_slice(aad);
    pad16(&mut mac, aad.len());
    mac.extend_from_slice(body);
    pad16(&mut mac, body.len());
    mac.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac.extend_from_slice(&(body.len() as u64).to_le_bytes());
    let expected = poly1305(&poly_key, &mac);
    let mut diff = 0u8;
    for (a, b) in expected.iter().zip(tag.iter()) {
        diff |= a ^ b;
    }
    if diff != 0 {
        return Err(Error::invalid_argument("aead: authentication failed"));
    }
    Ok(chacha20_xor(key, 1, nonce, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn chacha20_block_rfc8439() {
        let mut key = [0u8; 32];
        for (i, k) in key.iter_mut().enumerate() {
            *k = i as u8;
        }
        let nonce: [u8; 12] = [0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0];
        let block = chacha20_block(&key, 1, &nonce);
        let want = hex("10 f1 e7 e4 d1 3b 59 15 50 0f dd 1f a3 20 71 c4
             c7 d1 f4 c7 33 c0 68 03 04 22 aa 9a c3 d4 6c 4e
             d2 82 64 46 07 9f aa 09 14 c2 d7 05 d9 8b 02 a2
             b5 12 9c d1 de 16 4e b9 cb d0 83 e8 a2 50 3c 4e");
        assert_eq!(block.to_vec(), want);
    }

    #[test]
    fn poly1305_rfc8439() {
        let key: [u8; 32] = hex("85 d6 be 78 57 55 6d 33 7f 44 52 fe 42 d5 06 a8
             01 03 80 8a fb 0d b2 fd 4a bf f6 af 41 49 f5 1b")
        .try_into()
        .unwrap();
        let tag = poly1305(&key, b"Cryptographic Forum Research Group");
        assert_eq!(
            tag.to_vec(),
            hex("a8 06 1d c1 30 51 36 c6 c2 2b 8b af 0c 01 27 a9")
        );
    }

    #[test]
    fn aead_rfc8439() {
        let key: [u8; 32] = (0x80..=0x9f).collect::<Vec<u8>>().try_into().unwrap();
        let nonce: [u8; 12] = hex("07 00 00 00 40 41 42 43 44 45 46 47")
            .try_into()
            .unwrap();
        let aad = hex("50 51 52 53 c0 c1 c2 c3 c4 c5 c6 c7");
        let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let got = encrypt(&key, &nonce, &aad, plaintext);
        let want = hex("d3 1a 8d 34 64 8e 60 db 7b 86 af bc 53 ef 7e c2
             a4 ad ed 51 29 6e 08 fe a9 e2 b5 a7 36 ee 62 d6
             3d be a4 5e 8c a9 67 12 82 fa fb 69 da 92 72 8b
             1a 71 de 0a 9e 06 0b 29 05 d6 a5 b6 7e cd 3b 36
             92 dd bd 7f 2d 77 8b 8c 98 03 ae e3 28 09 1b 58
             fa b3 24 e4 fa d6 75 94 55 85 80 8b 48 31 d7 bc
             3f f4 de f0 8e 4b 7a 9d e5 76 d2 65 86 ce c6 4b
             61 16 1a e1 0b 59 4f 09 e2 6a 7e 90 2e cb d0 60
             06 91");
        assert_eq!(got, want);
        assert_eq!(decrypt(&key, &nonce, &aad, &got).unwrap(), plaintext);
    }

    #[test]
    fn roundtrip_and_tamper_detection() {
        let key = [7u8; 32];
        let nonce = [3u8; 12];
        let aad = b"chunk-0";
        let data: Vec<u8> = (0..300).map(|i| (i * 11 % 251) as u8).collect();
        let sealed = encrypt(&key, &nonce, aad, &data);
        assert_eq!(sealed.len(), data.len() + 16);
        assert_eq!(decrypt(&key, &nonce, aad, &sealed).unwrap(), data);

        let mut bad = sealed.clone();
        bad[0] ^= 1;
        assert!(decrypt(&key, &nonce, aad, &bad).is_err());
        // AAD の改ざんも検出する。
        assert!(decrypt(&key, &nonce, b"chunk-1", &sealed).is_err());
        // 短すぎる入力。
        assert!(decrypt(&key, &nonce, aad, &[0u8; 4]).is_err());
    }

    #[test]
    fn empty_plaintext_roundtrip() {
        let key = [1u8; 32];
        let nonce = [2u8; 12];
        let sealed = encrypt(&key, &nonce, b"", b"");
        assert_eq!(sealed.len(), 16);
        assert_eq!(
            decrypt(&key, &nonce, b"", &sealed).unwrap(),
            Vec::<u8>::new()
        );
    }
}
