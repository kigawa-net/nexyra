//! 要素ごとの二項演算。x86_64 で AVX2 が使えれば SIMD、なければスカラー。

use crate::{check_len, PARALLEL_MIN_ELEMS};
use nexyra_core::Result;
use rayon::prelude::*;

/// スカラー参照実装（長さ検査済みの前提）。
pub(crate) fn binary(
    op: &str,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    f: impl Fn(f32, f32) -> f32,
) -> Result<()> {
    check_len(&format!("{op}: b"), b.len(), a.len())?;
    check_len(&format!("{op}: out"), out.len(), a.len())?;
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = f(x, y);
    }
    Ok(())
}

macro_rules! define_op {
    ($name:literal, $op:tt, $scalar:ident, $simd:ident, $dispatch:ident, $intrin:ident) => {
        /// スカラー実装。
        #[allow(dead_code)]
        pub(crate) fn $scalar(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
            binary($name, a, b, out, |x, y| x $op y)
        }

        /// AVX2 実装。非対応環境では `Ok(false)` を返し何も書かない。
        /// 長さ不一致は形状エラー。SIMD を実行したときだけ `Ok(true)`。
        #[allow(dead_code)]
        pub(crate) fn $simd(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<bool> {
            check_len(concat!($name, ": b"), b.len(), a.len())?;
            check_len(concat!($name, ": out"), out.len(), a.len())?;
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: 直前の実行時検出で AVX2 の対応を確認済み。長さも検査済み。
                unsafe { avx2::$intrin(a, b, out) };
                return Ok(true);
            }
            Ok(false)
        }

        /// 実行時検出で SIMD / スカラーを選ぶ。大きな入力は行方向に並列化する。
        pub(crate) fn $dispatch(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
            check_len(concat!($name, ": b"), b.len(), a.len())?;
            check_len(concat!($name, ": out"), out.len(), a.len())?;
            let run = |x: &[f32], y: &[f32], o: &mut [f32]| -> Result<()> {
                if $simd(x, y, o)? {
                    Ok(())
                } else {
                    $scalar(x, y, o)
                }
            };
            let threads = rayon::current_num_threads();
            if threads > 1 && a.len() >= PARALLEL_MIN_ELEMS {
                let chunk = (a.len().div_ceil(threads).max(1) + 7) & !7;
                out.par_chunks_mut(chunk)
                    .zip(a.par_chunks(chunk))
                    .zip(b.par_chunks(chunk))
                    .try_for_each(|((o, x), y)| run(x, y, o))?;
                Ok(())
            } else {
                run(a, b, out)
            }
        }
    };
}

define_op!("add", +, add_scalar, add_avx2, add, add);
define_op!("sub", -, sub_scalar, sub_avx2, sub, sub);
define_op!("mul", *, mul_scalar, mul_avx2, mul, mul);
define_op!("div", /, div_scalar, div_avx2, div, div);

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };

    macro_rules! kernel {
        ($name:ident, $intrin:ident, $op:tt) => {
            /// 8 要素ずつ処理し、端数はスカラーで処理する。
            ///
            /// # Safety
            /// 呼び出し側は CPU が AVX2 に対応していることと、
            /// `a.len() == b.len() == out.len()` を保証すること。
            #[target_feature(enable = "avx2")]
            pub(super) unsafe fn $name(a: &[f32], b: &[f32], out: &mut [f32]) {
                debug_assert!(a.len() == b.len() && a.len() == out.len());
                let mut ca = a.chunks_exact(8);
                let mut cb = b.chunks_exact(8);
                let mut co = out.chunks_exact_mut(8);
                for ((x, y), o) in (&mut ca).zip(&mut cb).zip(&mut co) {
                    // SAFETY: 各チャンクはちょうど 8 個の f32 を持つ有効なスライスで、
                    // loadu/storeu はアラインメント不要。AVX2 は呼び出し側が保証。
                    unsafe {
                        let vx: __m256 = _mm256_loadu_ps(x.as_ptr());
                        let vy: __m256 = _mm256_loadu_ps(y.as_ptr());
                        _mm256_storeu_ps(o.as_mut_ptr(), $intrin(vx, vy));
                    }
                }
                for ((o, &x), &y) in co
                    .into_remainder()
                    .iter_mut()
                    .zip(ca.remainder())
                    .zip(cb.remainder())
                {
                    *o = x $op y;
                }
            }
        };
    }

    kernel!(add, _mm256_add_ps, +);
    kernel!(sub, _mm256_sub_ps, -);
    kernel!(mul, _mm256_mul_ps, *);
    kernel!(div, _mm256_div_ps, /);
}

#[cfg(test)]
mod tests {
    use crate::CpuBackend;
    use nexyra_compute::Backend;
    use nexyra_core::Error;

    #[test]
    fn arithmetic() {
        let be = CpuBackend::new();
        let a = [1.0, 6.0, -3.0];
        let b = [2.0, 3.0, 4.0];
        let mut o = [0.0; 3];
        be.add(&a, &b, &mut o).unwrap();
        assert_eq!(o, [3.0, 9.0, 1.0]);
        be.sub(&a, &b, &mut o).unwrap();
        assert_eq!(o, [-1.0, 3.0, -7.0]);
        be.mul(&a, &b, &mut o).unwrap();
        assert_eq!(o, [2.0, 18.0, -12.0]);
        be.div(&a, &b, &mut o).unwrap();
        assert_eq!(o, [0.5, 2.0, -0.75]);
    }

    #[test]
    fn length_mismatch_is_shape_error() {
        let be = CpuBackend::new();
        let mut o = [0.0; 3];
        assert!(matches!(
            be.add(&[1.0; 3], &[1.0; 2], &mut o),
            Err(Error::Shape { .. })
        ));
        let mut short = [0.0; 2];
        assert!(matches!(
            be.mul(&[1.0; 3], &[1.0; 3], &mut short),
            Err(Error::Shape { .. })
        ));
    }

    #[test]
    fn empty_ok() {
        let be = CpuBackend::new();
        assert!(be.add(&[], &[], &mut []).is_ok());
    }

    fn same(x: &[f32], y: &[f32]) -> bool {
        x.len() == y.len()
            && x.iter()
                .zip(y)
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
    }

    #[test]
    fn simd_matches_scalar_with_tails_and_specials() {
        type Op = fn(&[f32], &[f32], &mut [f32]) -> nexyra_core::Result<bool>;
        type Sc = fn(&[f32], &[f32], &mut [f32]) -> nexyra_core::Result<()>;
        let ops: [(Op, Sc); 4] = [
            (super::add_avx2, super::add_scalar),
            (super::sub_avx2, super::sub_scalar),
            (super::mul_avx2, super::mul_scalar),
            (super::div_avx2, super::div_scalar),
        ];
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            1.5,
            -2.25,
            f32::MAX,
        ];
        for len in [0usize, 1, 7, 8, 9, 17, 33] {
            let a: Vec<f32> = (0..len).map(|i| specials[i % 8]).collect();
            let b: Vec<f32> = (0..len).map(|i| specials[(i * 3 + 1) % 8]).collect();
            for (simd, scalar) in ops {
                let mut s = vec![0.0; len];
                let mut v = vec![1.0; len];
                scalar(&a, &b, &mut s).unwrap();
                if simd(&a, &b, &mut v).unwrap() {
                    assert!(same(&s, &v), "len {len}: {s:?} vs {v:?}");
                } else {
                    // AVX2 非対応環境ではスキップ。
                    assert!(v.iter().all(|&x| x == 1.0));
                }
            }
        }
    }

    #[test]
    fn dispatch_matches_scalar() {
        let a: Vec<f32> = (0..17).map(|i| i as f32 * 0.5 - 3.0).collect();
        let b: Vec<f32> = (0..17).map(|i| 1.0 + i as f32).collect();
        let (mut s, mut d) = (vec![0.0; 17], vec![0.0; 17]);
        super::add_scalar(&a, &b, &mut s).unwrap();
        super::add(&a, &b, &mut d).unwrap();
        assert_eq!(s, d);
        super::mul_scalar(&a, &b, &mut s).unwrap();
        super::mul(&a, &b, &mut d).unwrap();
        assert_eq!(s, d);
    }

    #[test]
    fn simd_length_mismatch_is_shape_error() {
        let mut o = [0.0; 3];
        assert!(matches!(
            super::add_avx2(&[1.0; 3], &[1.0; 2], &mut o),
            Err(Error::Shape { .. })
        ));
    }
}
