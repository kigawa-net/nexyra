//! Ed25519 署名（RFC 8032）。
//!
//! SHA-512 と、X25519 と同じ 4×64bit のフィールド演算（mod 2^255-19）を使う。
//! 署名は 64 バイト（R 32 + S 32）。外部 crate を使わない方針のため自前実装で、
//! RFC 8032 のテストベクトルで検証している。監査は受けていない。

use nexyra_core::{Error, Result};

use crate::sha512::sha512;
use crate::x25519::U256;

/// ベースポイントのエンコード（y = 4/5、x は偶数側）。
const BASE_ENCODED: [u8; 32] = {
    let mut b = [0x66u8; 32];
    b[0] = 0x58;
    b
};

const L: [u64; 4] = [
    0x5812631A5CF5D3ED,
    0x14DEF9DEA2F79CD6,
    0x0000000000000000,
    0x1000000000000000,
];

fn two() -> U256 {
    U256::one().add(&U256::one())
}

fn d_const() -> U256 {
    // d = -121665 / 121666
    let num = U256::one().mul_small(121665);
    let den = U256::one().mul_small(121666);
    U256::zero().sub(&num.mul(&den.invert()))
}

fn pow(base: &U256, exp: &[u8; 32]) -> U256 {
    let mut r = U256::one();
    for i in (0..256).rev() {
        r = r.square();
        if (exp[i / 8] >> (i % 8)) & 1 == 1 {
            r = r.mul(base);
        }
    }
    r
}

fn sqrt(u: &U256) -> Option<U256> {
    let mut exp = [0xFFu8; 32];
    exp[0] = 0xFE;
    exp[31] = 0x0F;
    let mut x = pow(u, &exp);
    if x.square() != *u {
        let mut e2 = [0xFFu8; 32];
        e2[0] = 0xFB;
        e2[31] = 0x1F;
        x = x.mul(&pow(&two(), &e2));
    }
    if x.square() == *u {
        Some(x)
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct Point {
    x: U256,
    y: U256,
    z: U256,
    t: U256,
}

impl Point {
    fn identity() -> Self {
        Point {
            x: U256::zero(),
            y: U256::one(),
            z: U256::one(),
            t: U256::zero(),
        }
    }

    fn add(&self, q: &Point) -> Point {
        let d2 = d_const().mul(&two());
        let a = self.y.sub(&self.x).mul(&q.y.sub(&q.x));
        let b = self.y.add(&self.x).mul(&q.y.add(&q.x));
        let c = self.t.mul(&d2).mul(&q.t);
        let d = self.z.mul(&two()).mul(&q.z);
        let e = b.sub(&a);
        let f = d.sub(&c);
        let g = d.add(&c);
        let h = b.add(&a);
        Point {
            x: e.mul(&f),
            y: g.mul(&h),
            t: e.mul(&h),
            z: f.mul(&g),
        }
    }

    fn encode(&self) -> [u8; 32] {
        let zinv = self.z.invert();
        let x = self.x.mul(&zinv);
        let y = self.y.mul(&zinv);
        let mut out = y.to_bytes();
        if x.is_odd() {
            out[31] |= 0x80;
        }
        out
    }

    fn decode(bytes: &[u8; 32]) -> Result<Self> {
        let sign = bytes[31] >> 7;
        let mut yb = *bytes;
        yb[31] &= 0x7F;
        let y = U256::from_bytes(&yb);
        let y2 = y.square();
        let num = y2.sub(&U256::one());
        let den = d_const().mul(&y2).add(&U256::one());
        let x2 = num.mul(&den.invert());
        let mut x = sqrt(&x2)
            .ok_or_else(|| Error::invalid_argument("ed25519: point is not on the curve"))?;
        if x.is_odd() != (sign == 1) {
            x = U256::zero().sub(&x);
        }
        if x.square() != x2 || (x == U256::zero() && sign == 1) {
            return Err(Error::invalid_argument("ed25519: invalid point encoding"));
        }
        Ok(Point {
            x,
            y,
            z: U256::one(),
            t: x.mul(&y),
        })
    }
}

fn base_point() -> Point {
    Point::decode(&BASE_ENCODED).expect("base point")
}

fn scalar_mul(scalar: &[u8; 32], p: &Point) -> Point {
    let mut acc = Point::identity();
    for i in (0..256).rev() {
        acc = acc.add(&acc);
        if (scalar[i / 8] >> (i % 8)) & 1 == 1 {
            acc = acc.add(p);
        }
    }
    acc
}

fn scalar_bytes(s: &[u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, limb) in s.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&limb.to_le_bytes());
    }
    out
}

fn ge_l(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

fn sub_l(a: &[u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d, b1) = a[i].overflowing_sub(L[i]);
        let (d, b2) = d.overflowing_sub(borrow);
        out[i] = d;
        borrow = u64::from(b1 || b2);
    }
    out
}

fn add_mod_l(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut carry = 0u64;
    for i in 0..4 {
        let (s, c1) = a[i].overflowing_add(b[i]);
        let (s, c2) = s.overflowing_add(carry);
        out[i] = s;
        carry = u64::from(c1 || c2);
    }
    if ge_l(&out, &L) {
        sub_l(&out)
    } else {
        out
    }
}

fn mod_l(bytes: &[u8; 64]) -> [u64; 4] {
    let mut r = [0u64; 4];
    for i in (0..512).rev() {
        let bit = u64::from((bytes[i / 8] >> (i % 8)) & 1);
        let mut carry = bit;
        for limb in r.iter_mut() {
            let v = ((*limb as u128) << 1) | carry as u128;
            *limb = v as u64;
            carry = (v >> 64) as u64;
        }
        if ge_l(&r, &L) {
            r = sub_l(&r);
        }
    }
    r
}

fn mul_mod_l(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut acc = [0u64; 4];
    for i in (0..256).rev() {
        acc = add_mod_l(&acc, &acc);
        if (a[i / 64] >> (i % 64)) & 1 == 1 {
            acc = add_mod_l(&acc, b);
        }
    }
    acc
}

fn scalar_from_bytes(b: &[u8; 32]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (i, limb) in out.iter_mut().enumerate() {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&b[i * 8..i * 8 + 8]);
        *limb = u64::from_le_bytes(buf);
    }
    out
}

/// 32 バイトの秘密鍵（seed）で `msg` に署名する。
pub fn sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let h = sha512(seed);
    let mut a = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
    let a_scalar = mod_l(&{
        let mut b = [0u8; 64];
        b[..32].copy_from_slice(&a);
        b
    });
    let public = scalar_mul(&a, &base_point()).encode();

    let mut input = Vec::with_capacity(32 + msg.len());
    input.extend_from_slice(&h[32..]);
    input.extend_from_slice(msg);
    let r = mod_l(&sha512(&input));
    let r_enc = scalar_mul(&scalar_bytes(&r), &base_point()).encode();

    let mut kinput = Vec::with_capacity(64 + msg.len());
    kinput.extend_from_slice(&r_enc);
    kinput.extend_from_slice(&public);
    kinput.extend_from_slice(msg);
    let k = mod_l(&sha512(&kinput));
    let s = add_mod_l(&r, &mul_mod_l(&k, &a_scalar));

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_enc);
    sig[32..].copy_from_slice(&scalar_bytes(&s));
    sig
}

/// `public`（32 バイト）で `msg` の署名 `sig` を検証する。
pub fn verify(public: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> Result<()> {
    let mut s = [0u8; 32];
    s.copy_from_slice(&sig[32..]);
    if ge_l(&scalar_from_bytes(&s), &L) {
        return Err(Error::invalid_argument("ed25519: S is out of range"));
    }
    let a = Point::decode(public)?;
    let r = Point::decode(&{
        let mut b = [0u8; 32];
        b.copy_from_slice(&sig[..32]);
        b
    })?;
    let mut kinput = Vec::with_capacity(64 + msg.len());
    kinput.extend_from_slice(&sig[..32]);
    kinput.extend_from_slice(public);
    kinput.extend_from_slice(msg);
    let k = mod_l(&sha512(&kinput));
    let lhs = scalar_mul(&s, &base_point());
    let rhs = r.add(&scalar_mul(&scalar_bytes(&k), &a));
    if lhs.encode() == rhs.encode() {
        Ok(())
    } else {
        Err(Error::invalid_argument("ed25519: signature mismatch"))
    }
}

/// 秘密鍵（seed）から公開鍵を作る。
pub fn public_key(seed: &[u8; 32]) -> [u8; 32] {
    let h = sha512(seed);
    let mut a = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
    scalar_mul(&a, &base_point()).encode()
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

    fn seed(s: &str) -> [u8; 32] {
        hex(s).try_into().unwrap()
    }

    #[test]
    fn rfc8032_test_1() {
        // 空メッセージ。
        let sk = seed("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        let pk: [u8; 32] = hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
            .try_into()
            .unwrap();
        let sig = sign(&sk, b"");
        assert_eq!(public_key(&sk), pk);
        assert_eq!(
            sig.to_vec(),
            hex(
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155
                 5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
            )
        );
        verify(&pk, b"", &sig).unwrap();
        assert!(verify(&pk, b"x", &sig).is_err());
    }

    #[test]
    fn roundtrip_and_rejects_tampering() {
        let sk = [7u8; 32];
        let pk = public_key(&sk);
        let sig = sign(&sk, b"nexyra");
        verify(&pk, b"nexyra", &sig).unwrap();
        let mut bad = sig;
        bad[0] ^= 1;
        assert!(verify(&pk, b"nexyra", &bad).is_err());
        let other = public_key(&[8u8; 32]);
        assert!(verify(&other, b"nexyra", &sig).is_err());
    }
}
