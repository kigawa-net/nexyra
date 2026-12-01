//! X25519 の鍵共有（RFC 7748）。
//!
//! 32 バイトの秘密鍵と相手の公開鍵から共有秘密を計算する。フィールド演算は
//! 4×64bit の符号なし整数で行い、`2^256 ≡ 38 (mod 2^255-19)` を使って還元する。
//! 署名は扱わない。共有秘密はそのまま鍵にせず、ハッシュ等で派生させること。

use nexyra_core::{Error, Result};

const P: [u64; 4] = [
    0xFFFF_FFFF_FFFF_FFED,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct U256(pub(crate) [u64; 4]);

impl U256 {
    pub(crate) fn zero() -> Self {
        U256([0; 4])
    }

    pub(crate) fn one() -> Self {
        U256([1, 0, 0, 0])
    }

    pub(crate) fn from_bytes(b: &[u8; 32]) -> Self {
        let mut w = [0u64; 4];
        for (i, limb) in w.iter_mut().enumerate() {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&b[i * 8..i * 8 + 8]);
            *limb = u64::from_le_bytes(buf);
        }
        w[3] &= 0x7FFF_FFFF_FFFF_FFFF;
        U256(w)
    }

    pub(crate) fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, limb) in self.0.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&limb.to_le_bytes());
        }
        out
    }

    pub(crate) fn cmp(&self, other: &U256) -> core::cmp::Ordering {
        for i in (0..4).rev() {
            if self.0[i] != other.0[i] {
                return self.0[i].cmp(&other.0[i]);
            }
        }
        core::cmp::Ordering::Equal
    }

    pub(crate) fn sub_raw(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
        let mut out = [0u64; 4];
        let mut borrow = 0u64;
        for ((o, &ai), &bi) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
            let (d, b1) = ai.overflowing_sub(bi);
            let (d, b2) = d.overflowing_sub(borrow);
            *o = d;
            borrow = u64::from(b1 || b2);
        }
        (out, borrow != 0)
    }

    pub(crate) fn add(&self, other: &U256) -> U256 {
        let mut out = [0u64; 4];
        let mut carry = 0u64;
        for ((o, &a), &b) in out.iter_mut().zip(self.0.iter()).zip(other.0.iter()) {
            let (s, c1) = a.overflowing_add(b);
            let (s, c2) = s.overflowing_add(carry);
            *o = s;
            carry = u64::from(c1 || c2);
        }
        let mut r = U256(out);
        if carry != 0 {
            // 2^256 ≡ 38 (mod p)
            r = r.add_small(38);
        }
        r.reduce()
    }

    pub(crate) fn add_small(&self, k: u64) -> U256 {
        let mut out = self.0;
        let mut carry = k as u128;
        for limb in out.iter_mut() {
            let v = *limb as u128 + carry;
            *limb = v as u64;
            carry = v >> 64;
            if carry == 0 {
                break;
            }
        }
        U256(out)
    }

    pub(crate) fn sub(&self, other: &U256) -> U256 {
        let (d, borrow) = Self::sub_raw(&self.0, &other.0);
        if borrow {
            // d = a - b + 2^256 ≡ a - b + 38 なので、p - 38 を足して a - b + p にする。
            let mut t = P;
            t[0] -= 38;
            U256(d).add(&U256(t))
        } else {
            U256(d)
        }
    }

    pub(crate) fn reduce(self) -> U256 {
        let mut r = self;
        while r.cmp(&U256(P)) != core::cmp::Ordering::Less {
            let (d, _) = Self::sub_raw(&r.0, &P);
            r = U256(d);
        }
        r
    }

    pub(crate) fn mul(&self, other: &U256) -> U256 {
        let a = &self.0;
        let b = &other.0;
        let mut t = [0u64; 8];
        for i in 0..4 {
            let mut carry = 0u128;
            for j in 0..4 {
                let cur = t[i + j] as u128 + a[i] as u128 * b[j] as u128 + carry;
                t[i + j] = cur as u64;
                carry = cur >> 64;
            }
            t[i + 4] = carry as u64;
        }
        // hi * 38 を lo に足す。hi は最大 4 リム。
        let mut lo = [t[0], t[1], t[2], t[3]];
        let mut hi = [t[4], t[5], t[6], t[7]];
        loop {
            let mut prod = [0u64; 5];
            let mut carry = 0u128;
            for i in 0..4 {
                let cur = hi[i] as u128 * 38 + carry;
                prod[i] = cur as u64;
                carry = cur >> 64;
            }
            prod[4] = carry as u64;
            let mut acc = [0u64; 5];
            let mut c = 0u128;
            for i in 0..5 {
                let v = if i < 4 { lo[i] as u128 } else { 0 } + prod[i] as u128 + c;
                acc[i] = v as u64;
                c = v >> 64;
            }
            lo = [acc[0], acc[1], acc[2], acc[3]];
            hi = [acc[4], 0, 0, 0];
            if hi[0] == 0 {
                break;
            }
        }
        U256(lo).reduce()
    }

    pub(crate) fn square(&self) -> U256 {
        self.mul(self)
    }

    pub(crate) fn is_odd(&self) -> bool {
        self.0[0] & 1 == 1
    }

    pub(crate) fn mul_small(&self, k: u64) -> U256 {
        self.mul(&U256([k, 0, 0, 0]))
    }

    pub(crate) fn invert(&self) -> U256 {
        // p - 2 = 2^255 - 21 のビットで平方・乗算を繰り返す。
        let mut exp = [0xFFu8; 32];
        exp[0] = 0xEB;
        exp[31] = 0x7F;
        let mut result = U256::one();
        for i in (0..255).rev() {
            result = result.square();
            if (exp[i / 8] >> (i % 8)) & 1 == 1 {
                result = result.mul(self);
            }
        }
        result
    }
}

fn cswap(swap: u64, a: &mut U256, b: &mut U256) {
    let mask = 0u64.wrapping_sub(swap);
    for i in 0..4 {
        let t = mask & (a.0[i] ^ b.0[i]);
        a.0[i] ^= t;
        b.0[i] ^= t;
    }
}

/// `scalar` と `point`（u 座標）から X25519 の共有値を計算する。
///
/// 秘密鍵のクランプは内部で行う。`point` の最上位ビットは無視する。
pub fn x25519(scalar: &[u8; 32], point: &[u8; 32]) -> Result<[u8; 32]> {
    let mut k = *scalar;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;
    let x1 = U256::from_bytes(point);
    let mut x2 = U256::one();
    let mut z2 = U256::zero();
    let mut x3 = x1;
    let mut z3 = U256::one();
    let mut swap = 0u64;
    for t in (0..255).rev() {
        let bit = u64::from((k[t / 8] >> (t % 8)) & 1);
        swap ^= bit;
        cswap(swap, &mut x2, &mut x3);
        cswap(swap, &mut z2, &mut z3);
        swap = bit;
        let a = x2.add(&z2);
        let aa = a.square();
        let b = x2.sub(&z2);
        let bb = b.square();
        let e = aa.sub(&bb);
        let c = x3.add(&z3);
        let d = x3.sub(&z3);
        let da = d.mul(&a);
        let cb = c.mul(&b);
        x3 = da.add(&cb).square();
        z3 = x1.mul(&da.sub(&cb).square());
        x2 = aa.mul(&bb);
        z2 = e.mul(&aa.add(&e.mul_small(121665)));
    }
    cswap(swap, &mut x2, &mut x3);
    cswap(swap, &mut z2, &mut z3);
    if z2 == U256::zero() {
        return Err(Error::invalid_argument(
            "x25519: point has small order (shared secret is zero)",
        ));
    }
    Ok(x2.mul(&z2.invert()).to_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn hex32(s: &str) -> [u8; 32] {
        let s: String = s.split_whitespace().collect();
        let mut out = [0u8; 32];
        for (i, b) in out.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap();
        }
        out
    }

    #[test]
    pub(crate) fn rfc7748_vector_1() {
        let k = hex32("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4");
        let u = hex32("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c");
        let want = hex32("c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552");
        assert_eq!(x25519(&k, &u).unwrap(), want);
    }

    #[test]
    pub(crate) fn rfc7748_vector_2() {
        let k = hex32("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d");
        let u = hex32("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493");
        let want = hex32("95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957");
        assert_eq!(x25519(&k, &u).unwrap(), want);
    }

    #[test]
    pub(crate) fn base_point_matches_rfc() {
        let k = hex32("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
        let base = {
            let mut b = [0u8; 32];
            b[0] = 9;
            b
        };
        let want = hex32("8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a");
        assert_eq!(x25519(&k, &base).unwrap(), want);
    }

    #[test]
    pub(crate) fn shared_secret_is_symmetric() {
        let a = hex32("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
        let b = hex32("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
        let mut base = [0u8; 32];
        base[0] = 9;
        let pa = x25519(&a, &base).unwrap();
        let pb = x25519(&b, &base).unwrap();
        let sa = x25519(&a, &pb).unwrap();
        let sb = x25519(&b, &pa).unwrap();
        assert_eq!(sa, sb);
    }

    #[test]
    pub(crate) fn rejects_zero_point() {
        let k = [1u8; 32];
        let zero = [0u8; 32];
        assert!(x25519(&k, &zero).is_err());
    }
}
