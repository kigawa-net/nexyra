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
