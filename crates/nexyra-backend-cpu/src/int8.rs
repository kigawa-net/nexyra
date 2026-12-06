//! INT8 カーネル（量子化推論用）。
//!
//! `i8` の内積と行列積を i32 で累積する。x86_64 で AVX2 が使えれば
//! 16 要素ずつ `vpmaddwd` で計算し、残りはスカラーで処理する。

use crate::{check_len, checked_mul};
use nexyra_core::Result;

/// `a` と `b` の内積。長さが違えば `Error::Shape`。
pub fn dot(a: &[i8], b: &[i8]) -> Result<i32> {
    check_len("int8::dot: a", a.len(), b.len())?;
    Ok(dot_unchecked(a, b))
}

/// 行優先 `out[m, n] = a[m, k] * b[k, n]`（i8 × i8 → i32）。
pub fn matmul(a: &[i8], b: &[i8], out: &mut [i32], m: usize, k: usize, n: usize) -> Result<()> {
    check_len("int8::matmul: a", a.len(), checked_mul(m, k)?)?;
    check_len("int8::matmul: b", b.len(), checked_mul(k, n)?)?;
    check_len("int8::matmul: out", out.len(), checked_mul(m, n)?)?;
    matmul_unchecked(a, b, out, m, k, n);
    Ok(())
}

/// 長さ検査済みの前提。
fn matmul_unchecked(a: &[i8], b: &[i8], out: &mut [i32], m: usize, k: usize, n: usize) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0);
        return;
    }
    // 列アクセスを連続にするため B を転置してから内積を取る。
    let mut bt = vec![0i8; k * n];
    for p in 0..k {
        for j in 0..n {
            bt[j * k + p] = b[p * n + j];
        }
    }
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..n {
            out[i * n + j] = dot_unchecked(arow, &bt[j * k..(j + 1) * k]);
        }
    }
}

/// `x[m, k]` × `w[n, k]`（出力行が連続）→ `[m, n]`（i32）。
///
/// 量子化推論の重みは 1 出力分が連続な `[n, k]` で保持される。この形式なら
/// 転置が不要で、出力ごとに [`dot`] を呼べる。毎回転置する [`matmul`] と違い、
/// 重みを追加で書き換えない。
pub fn matmul_nk(x: &[i8], w: &[i8], m: usize, k: usize, n: usize) -> Result<Vec<i32>> {
    check_len("int8::matmul_nk: x", x.len(), checked_mul(m, k)?)?;
    check_len("int8::matmul_nk: w", w.len(), checked_mul(n, k)?)?;
    let mut out = vec![0i32; checked_mul(m, n)?];
    for t in 0..m {
        let xrow = &x[t * k..(t + 1) * k];
        for r in 0..n {
            let wrow = &w[r * k..(r + 1) * k];
            out[t * n + r] = dot_unchecked(xrow, wrow);
        }
    }
    Ok(out)
}

/// `x[m, k]` × パック済み `w[n, k]`（INT4、2 値パック）→ `[m, n]`（i32）。
///
/// 重みは下位ニブルが先。行ごとに一度だけ展開してから [`dot`] を使う。
pub fn matmul_i4_nk(x: &[i8], w: &[u8], m: usize, k: usize, n: usize) -> Result<Vec<i32>> {
    check_len("int8::matmul_i4_nk: x", x.len(), checked_mul(m, k)?)?;
    check_len(
        "int8::matmul_i4_nk: w",
        w.len(),
        checked_mul(n, k)?.div_ceil(2),
    )?;
    let mut out = vec![0i32; checked_mul(m, n)?];
    if k == 0 {
        return Ok(out);
    }
    let mut row = vec![0i8; k];
    for r in 0..n {
        let base = r * k;
        unpack_i4_row(w, base, &mut row);
        for t in 0..m {
            let xrow = &x[t * k..(t + 1) * k];
            out[t * n + r] = dot_unchecked(xrow, &row);
        }
    }
    Ok(out)
}

/// パックされた INT4 を 1 つ取り出して符号拡張する。
fn unpack_i4(data: &[u8], index: usize) -> i8 {
    let nibble = (data[index / 2] >> ((index % 2) * 4)) & 0x0f;
    ((nibble << 4) as i8) >> 4
}

/// パック済み INT4 の 1 行（`k` ニブル、`base` から）を `out` に展開する。
fn unpack_i4_row(data: &[u8], base: usize, out: &mut [i8]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 は x86_64 の必須機能。呼び出し元が `data` の長さを
    // `n*k` のパック長に検査済みで、行のニブルが範囲内であることを保証する。
    unsafe {
        unpack_i4_row_sse2(data, base, out)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for (c, slot) in out.iter_mut().enumerate() {
            *slot = unpack_i4(data, base + c);
        }
    }
}

/// 16 バイト（32 ニブル）ずつ SSE2 で展開する。ズレていても端はスカラーで埋める。
///
/// `base` が奇数のときは先頭をスカラーで 1 つ消費し、残りを 32 ニブル単位で処理する。
///
/// # Safety
/// `data` が `base + out.len()` ニブル（`(base + out.len()).div_ceil(2)` バイト）
/// 以上を持つこと。
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn unpack_i4_row_sse2(data: &[u8], base: usize, out: &mut [i8]) {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_cmpgt_epi8, _mm_loadu_si128, _mm_set1_epi8, _mm_srli_epi16,
        _mm_storeu_si128, _mm_sub_epi8, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };

    let k = out.len();
    let mut idx = base;
    let mut o = 0;
    if idx % 2 == 1 && o < k {
        out[0] = unpack_i4(data, idx);
        idx += 1;
        o = 1;
    }
    let mask = unsafe { _mm_set1_epi8(0x0F) };
    let seven = unsafe { _mm_set1_epi8(7) };
    let sixteen = unsafe { _mm_set1_epi8(16) };
    while o + 32 <= k {
        let byte = idx / 2;
        // SAFETY: 行の最後のニブルは base + k - 1 で、byte + 15 は
        // (base + k - 1) / 2 以下（o + 32 <= k）なので範囲内。
        unsafe {
            let v = _mm_loadu_si128(data.as_ptr().add(byte).cast());
            // バイトごとの下位ニブル / 上位ニブル（上位は 16 ビットシフト後の
            // マスクで、隣のバイトの汚染を落とす）。
            let lo = _mm_and_si128(v, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
            // 下位・上位をニブル順に interleave する。
            let a = _mm_unpacklo_epi8(lo, hi);
            let b = _mm_unpackhi_epi8(lo, hi);
            // 4 ビット符号拡張: n >= 8 なら 16 を引く（SSE2 にバイトシフトが
            // ないので比較と減算で作る）。
            let a = _mm_sub_epi8(a, _mm_and_si128(_mm_cmpgt_epi8(a, seven), sixteen));
            let b = _mm_sub_epi8(b, _mm_and_si128(_mm_cmpgt_epi8(b, seven), sixteen));
            _mm_storeu_si128(out.as_mut_ptr().add(o).cast(), a);
            _mm_storeu_si128(out.as_mut_ptr().add(o + 16).cast(), b);
        }
        idx += 32;
        o += 32;
    }
    while o < k {
        out[o] = unpack_i4(data, idx);
        idx += 1;
        o += 1;
    }
}

fn dot_unchecked(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: 実行時検出で AVX2 の対応を確認済み。a と b は同じ長さ。
        return unsafe { avx2::dot(a, b) };
    }
    dot_scalar(a, b)
}

fn dot_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_madd_epi16, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm_loadu_si128,
    };

    /// 16 要素ずつ符号拡張して `vpmaddwd` で i32 に累積する。
    ///
    /// # Safety
    /// CPU が AVX2 に対応し、`a.len() == b.len()` であること。
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot(a: &[i8], b: &[i8]) -> i32 {
        debug_assert_eq!(a.len(), b.len());
        let len = a.len();
        let mut acc = _mm256_setzero_si256();
        let mut i = 0;
        while i + 16 <= len {
            // SAFETY: i+16 <= len なので 16 バイトの読み取りは範囲内。loadu は整列不要。
            unsafe {
                let va = _mm_loadu_si128(a.as_ptr().add(i).cast());
                let vb = _mm_loadu_si128(b.as_ptr().add(i).cast());
                let wa = _mm256_cvtepi8_epi16(va);
                let wb = _mm256_cvtepi8_epi16(vb);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wa, wb));
            }
            i += 16;
        }
        let mut lanes = [0i32; 8];
        // SAFETY: lanes は 8 個の i32（32 バイト）を持つ。
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc) };
        let mut sum: i32 = lanes.iter().sum();
        while i < len {
            sum += i32::from(a[i]) * i32::from(b[i]);
            i += 1;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexyra_core::Error;

    fn reference(a: &[i8], b: &[i8]) -> i32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| i32::from(x) * i32::from(y))
            .sum()
    }

    #[test]
    fn dot_matches_scalar_for_all_lengths() {
        let a: Vec<i8> = (0..70).map(|i| (i % 19) as i8 - 9).collect();
        let b: Vec<i8> = (0..70).map(|i| 7 - (i % 15) as i8).collect();
        for len in 0..=70 {
            assert_eq!(
                dot(&a[..len], &b[..len]).unwrap(),
                reference(&a[..len], &b[..len])
            );
        }
    }

    #[test]
    fn dot_extremes() {
        let a = [127i8; 33];
        let b = [127i8; 33];
        assert_eq!(dot(&a, &b).unwrap(), 127 * 127 * 33);
        let c = [-128i8; 33];
        let d = [127i8; 33];
        assert_eq!(dot(&c, &d).unwrap(), -128 * 127 * 33);
    }

    #[test]
    fn matmul_2x3_3x2() {
        // [[1,2,3],[4,5,6]] * [[7,8],[9,10],[11,12]]
        let a = [1i8, 2, 3, 4, 5, 6];
        let b = [7i8, 8, 9, 10, 11, 12];
        let mut out = [0i32; 4];
        matmul(&a, &b, &mut out, 2, 3, 2).unwrap();
        assert_eq!(out, [58, 64, 139, 154]);
    }

    #[test]
    fn matmul_nk_matches_scalar() {
        // 重みは [n, k]（出力行が連続）。
        let x: Vec<i8> = (0..3 * 5).map(|i| (i % 13) as i8 - 6).collect();
        let w: Vec<i8> = (0..4 * 5).map(|i| (i % 7) as i8 - 3).collect();
        let got = super::matmul_nk(&x, &w, 3, 5, 4).expect("shapes");
        for t in 0..3 {
            for r in 0..4 {
                let mut acc = 0i32;
                for c in 0..5 {
                    acc += i32::from(x[t * 5 + c]) * i32::from(w[r * 5 + c]);
                }
                assert_eq!(got[t * 4 + r], acc, "t={t} r={r}");
            }
        }
    }

    #[test]
    fn matmul_nk_zero_dims_and_errors() {
        let be_empty = super::matmul_nk(&[], &[], 0, 0, 0).expect("empty");
        assert!(be_empty.is_empty());
        // k = 0 はすべて 0。
        assert_eq!(super::matmul_nk(&[], &[], 2, 0, 3).expect("k0"), vec![0; 6]);
        assert!(super::matmul_nk(&[0; 5], &[0; 6], 1, 5, 2).is_err());
        assert!(super::matmul_nk(&[0; 6], &[0; 6], 1, 5, 2).is_err());
    }

    #[test]
    fn unpack_i4_row_matches_scalar() {
        let raw: Vec<u8> = (0..64).map(|i| (i * 37 % 256) as u8).collect();
        for base in 0..4 {
            for k in [1usize, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63] {
                let mut got = vec![0i8; k];
                super::unpack_i4_row(&raw, base, &mut got);
                let expect: Vec<i8> = (0..k)
                    .map(|c| {
                        let idx = base + c;
                        let nibble = (raw[idx / 2] >> ((idx % 2) * 4)) & 0x0f;
                        ((nibble << 4) as i8) >> 4
                    })
                    .collect();
                assert_eq!(got, expect, "base={base} k={k}");
            }
        }
    }

    #[test]
    fn matmul_i4_nk_matches_scalar() {
        let x: Vec<i8> = (0..2 * 8).map(|i| (i % 15) as i8 - 7).collect();
        let raw: Vec<i8> = (0..3 * 8).map(|i| (i % 9) as i8 - 4).collect();
        // 下位ニブルが先でパックする。
        let mut packed = vec![0u8; 24usize.div_ceil(2)];
        for (i, &v) in raw.iter().enumerate() {
            let byte = v as u8 & 0x0f;
            if i % 2 == 0 {
                packed[i / 2] |= byte;
            } else {
                packed[i / 2] |= byte << 4;
            }
        }
        let got = super::matmul_i4_nk(&x, &packed, 2, 8, 3).expect("shapes");
        for t in 0..2 {
            for r in 0..3 {
                let mut acc = 0i32;
                for c in 0..8 {
                    acc += i32::from(x[t * 8 + c]) * i32::from(raw[r * 8 + c]);
                }
                assert_eq!(got[t * 3 + r], acc, "t={t} r={r}");
            }
        }
        assert!(super::matmul_i4_nk(&x, &packed, 2, 8, 4).is_err());
    }

    #[test]
    fn matmul_zero_dims() {
        let mut out = [9i32; 6];
        matmul(&[], &[], &mut out, 2, 0, 3).unwrap();
        assert_eq!(out, [0; 6]);
        assert!(matmul(&[], &[1i8; 6], &mut [], 0, 2, 3).is_ok());
        assert!(matmul(&[1i8; 6], &[], &mut [], 2, 3, 0).is_ok());
    }

    #[test]
    fn shape_errors() {
        let mut out = [0i32; 4];
        assert!(matches!(dot(&[1, 2], &[1]), Err(Error::Shape { .. })));
        assert!(matches!(
            matmul(&[1i8; 5], &[1i8; 6], &mut out, 2, 3, 2),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            matmul(&[1i8; 6], &[1i8; 5], &mut out, 2, 3, 2),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            matmul(&[1i8; 6], &[1i8; 6], &mut [0i32; 3], 2, 3, 2),
            Err(Error::Shape { .. })
        ));
    }
}
