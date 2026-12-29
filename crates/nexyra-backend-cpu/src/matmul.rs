//! 行列積と転置（行優先）。

use crate::{check_len, checked_mul};
use nexyra_core::Result;
use rayon::prelude::*;

/// 並列化する最小の積和回数（`m * k * n`）。これ未満はスレッド起動の
/// オーバーヘッドが計算を上回るので 1 スレッドで計算する。
const PARALLEL_MIN_MACS: u128 = 1 << 20;

/// 形状と長さを検査し、AVX2/FMA が使えれば SIMD、なければスカラーで計算する。
pub(crate) fn matmul(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    check_shapes(a, b, out, m, k, n)?;
    if !matmul_simd_unchecked(a, b, out, m, k, n) {
        matmul_scalar_unchecked(a, b, out, m, k, n);
    }
    Ok(())
}

fn check_shapes(a: &[f32], b: &[f32], out: &[f32], m: usize, k: usize, n: usize) -> Result<()> {
    check_len("matmul: a", a.len(), checked_mul(m, k)?)?;
    check_len("matmul: b", b.len(), checked_mul(k, n)?)?;
    check_len("matmul: out", out.len(), checked_mul(m, n)?)?;
    Ok(())
}

/// スカラー参照実装（検査付き）。
#[allow(dead_code)]
pub(crate) fn matmul_scalar(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    check_shapes(a, b, out, m, k, n)?;
    matmul_scalar_unchecked(a, b, out, m, k, n);
    Ok(())
}

/// AVX2/FMA 実装（検査付き）。SIMD を実行したときだけ `Ok(true)`、
/// 非対応環境では何も書かず `Ok(false)`。
#[allow(dead_code)]
pub(crate) fn matmul_simd(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    check_shapes(a, b, out, m, k, n)?;
    Ok(matmul_simd_unchecked(a, b, out, m, k, n))
}

fn matmul_scalar_unchecked(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            out[i * n + j] = acc;
        }
    }
}

/// 長さ検査済みの前提。SIMD を実行したら true。
fn matmul_simd_unchecked(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        let macs = (m as u128) * (k as u128) * (n as u128);
        let threads = rayon::current_num_threads();
        if threads > 1 && macs >= PARALLEL_MIN_MACS && m >= 8 && k > 0 && n > 0 {
            // 行方向に分割する。各出力要素の積和順序は 1 スレッド版と
            // 同じなので、結果はビット単位で一致する。
            let mut chunk = m.div_ceil(threads).max(1);
            // MR=4 のタイル境界に揃える。
            chunk = chunk.div_ceil(4) * 4;
            out.par_chunks_mut(chunk * n)
                .enumerate()
                .for_each(|(ci, os)| {
                    let rows = os.len() / n;
                    if rows == 0 {
                        return;
                    }
                    let i0 = ci * chunk;
                    let a_sub = &a[i0 * k..(i0 + rows) * k];
                    // SAFETY: 実行時検出で AVX2 と FMA の対応を確認済み。
                    // a_sub.len()==rows*k, b.len()==k*n, os.len()==rows*n。
                    unsafe { avx2::matmul(a_sub, b, os, rows, k, n) };
                });
        } else {
            // SAFETY: 実行時検出で AVX2 と FMA の対応を確認済み。
            // a.len()==m*k, b.len()==k*n, out.len()==m*n は呼び出し元で検査済み。
            unsafe { avx2::matmul(a, b, out, m, k, n) };
        }
        return true;
    }
    let _ = (a, b, out, m, k, n);
    false
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};

    /// レジスタブロックの行数。
    const MR: usize = 4;
    /// レジスタブロックの列数（ymm 2 本分）。
    const NR: usize = 16;

    /// 行優先 `out[m×n] = a[m×k] * b[k×n]`。
    ///
    /// `MR × NR`（4 行 × 16 列）のタイルを ymm 8 本に載せ、B の行を
    /// 1 回ロードして `MR` 行分の FMA に使い回す。素朴な 1 行ずつの実装より
    /// B の読み出しが 1/4 になり、batch のように `m` が増えるほど効く。
    /// タイルに満たない端の行・列は 1 行ずつの FMA で埋める。
    ///
    /// # Safety
    /// CPU が AVX2 と FMA に対応していること、かつ
    /// `a.len()==m*k`, `b.len()==k*n`, `out.len()==m*n` であること。
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn matmul(
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        debug_assert!(a.len() == m * k && b.len() == k * n && out.len() == m * n);
        if n == 0 {
            return;
        }
        if k == 0 {
            out.fill(0.0);
            return;
        }
        let m4 = m / MR * MR;
        let n16 = n / NR * NR;

        // 本体: 4 行 × 16 列のタイル。
        for i0 in (0..m4).step_by(MR) {
            for j0 in (0..n16).step_by(NR) {
                // 4 行 × 2 ベクトル分の累積。
                let mut acc = [[_mm256_set1_ps(0.0); 2]; MR];
                for p in 0..k {
                    let b_row = p * n + j0;
                    // SAFETY: j0 + 16 <= n16 <= n なので 16 要素を読める。
                    let b0 = unsafe { _mm256_loadu_ps(b.as_ptr().add(b_row)) };
                    let b1 = unsafe { _mm256_loadu_ps(b.as_ptr().add(b_row + 8)) };
                    for (r, row) in acc.iter_mut().enumerate() {
                        let av = unsafe { _mm256_set1_ps(*a.get_unchecked((i0 + r) * k + p)) };
                        row[0] = _mm256_fmadd_ps(av, b0, row[0]);
                        row[1] = _mm256_fmadd_ps(av, b1, row[1]);
                    }
                }
                for (r, row) in acc.iter().enumerate() {
                    let o = (i0 + r) * n + j0;
                    // SAFETY: j0 + 16 <= n なので書き込める。
                    unsafe {
                        _mm256_storeu_ps(out.as_mut_ptr().add(o), row[0]);
                        _mm256_storeu_ps(out.as_mut_ptr().add(o + 8), row[1]);
                    }
                }
            }
        }

        // 端の列（n16..n）は全行に対して 1 行ずつ。
        if n16 < n {
            for i in 0..m {
                // SAFETY: 呼び出し元の前提をそのまま満たす。
                unsafe { row_remainder(a, b, out, i, k, n, (n16, n)) };
            }
        }

        // 端の行（m4..m）は全列に対して 1 行ずつ。
        for i in m4..m {
            // SAFETY: 呼び出し元の前提をそのまま満たす。
            unsafe { row_remainder(a, b, out, i, k, n, (0, n)) };
        }
    }

    /// 1 行のうち `cols` の範囲（`j0..j1`）だけを FMA で計算する。
    ///
    /// # Safety
    /// 呼び出し元が AVX2/FMA 対応を確認し、`i < m`、`j1 <= n`、
    /// 各配列の長さが `m*k` / `k*n` / `m*n` であることを保証すること。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn row_remainder(
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        i: usize,
        k: usize,
        n: usize,
        cols: (usize, usize),
    ) {
        let (j0, j1) = cols;
        let a_row = &a[i * k..(i + 1) * k];
        let o_row = &mut out[i * n + j0..i * n + j1];
        o_row.fill(0.0);
        for (p, &av) in a_row.iter().enumerate() {
            let va = _mm256_set1_ps(av);
            let b_row = &b[p * n + j0..p * n + j1];
            let mut ob = o_row.chunks_exact_mut(8);
            let mut bb = b_row.chunks_exact(8);
            for (o, bv) in (&mut ob).zip(&mut bb) {
                // SAFETY: o・bv はともにちょうど 8 個の f32 を持つ有効なスライス。
                unsafe {
                    let acc = _mm256_fmadd_ps(
                        va,
                        _mm256_loadu_ps(bv.as_ptr()),
                        _mm256_loadu_ps(o.as_ptr()),
                    );
                    _mm256_storeu_ps(o.as_mut_ptr(), acc);
                }
            }
            for (o, &bv) in ob.into_remainder().iter_mut().zip(bb.remainder()) {
                *o += av * bv;
            }
        }
    }
}

pub(crate) fn transpose(a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    let total = checked_mul(rows, cols)?;
    check_len("transpose: a", a.len(), total)?;
    check_len("transpose: out", out.len(), total)?;
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = a[r * cols + c];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::CpuBackend;
    use nexyra_compute::Backend;
    use nexyra_core::Error;

    #[test]
    fn matmul_2x3_3x2() {
        // [[1,2,3],[4,5,6]] * [[7,8],[9,10],[11,12]] = [[58,64],[139,154]]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut o = [0.0; 4];
        CpuBackend::new().matmul(&a, &b, &mut o, 2, 3, 2).unwrap();
        assert_eq!(o, [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_zero_dims() {
        let be = CpuBackend::new();
        // m = 0: 出力は空。
        assert!(be.matmul(&[], &[1.0; 6], &mut [], 0, 2, 3).is_ok());
        // k = 0: 出力はすべて 0 で上書きされる。
        let mut o = [9.0; 6];
        be.matmul(&[], &[], &mut o, 2, 0, 3).unwrap();
        assert_eq!(o, [0.0; 6]);
        // n = 0
        assert!(be.matmul(&[1.0; 6], &[], &mut [], 2, 3, 0).is_ok());
    }

    #[test]
    fn matmul_shape_errors() {
        let be = CpuBackend::new();
        let mut o = [0.0; 4];
        assert!(matches!(
            be.matmul(&[1.0; 5], &[1.0; 6], &mut o, 2, 3, 2),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.matmul(&[1.0; 6], &[1.0; 5], &mut o, 2, 3, 2),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.matmul(&[1.0; 6], &[1.0; 6], &mut [0.0; 3], 2, 3, 2),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.matmul(&[], &[], &mut [], usize::MAX, 2, 0),
            Err(Error::Overflow)
        ));
    }

    #[test]
    fn transpose_2x3() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut o = [0.0; 6];
        CpuBackend::new().transpose(&a, &mut o, 2, 3).unwrap();
        assert_eq!(o, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn transpose_errors() {
        let be = CpuBackend::new();
        assert!(matches!(
            be.transpose(&[1.0; 5], &mut [0.0; 6], 2, 3),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.transpose(&[1.0; 6], &mut [0.0; 5], 2, 3),
            Err(Error::Shape { .. })
        ));
        assert!(be.transpose(&[], &mut [], 0, 3).is_ok());
    }

    /// 決定的な擬似乱数（xorshift）で [-1, 1) の値を作る。
    fn rand_vec(len: usize, seed: u32) -> Vec<f32> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// スカラーと SIMD を直接呼んで比較する。SIMD 非対応ならスキップ。
    fn check_simd(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) {
        let mut s = vec![0.0; m * n];
        let mut v = vec![f32::NAN; m * n];
        super::matmul_scalar(a, b, &mut s, m, k, n).unwrap();
        if !super::matmul_simd(a, b, &mut v, m, k, n).unwrap() {
            return;
        }
        for (i, (x, y)) in s.iter().zip(&v).enumerate() {
            let tol = 1e-4 * x.abs().max(1.0);
            assert!((x - y).abs() <= tol, "m{m} k{k} n{n} idx {i}: {x} vs {y}");
        }
    }

    #[test]
    fn simd_small_known() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut o = [0.0; 4];
        if super::matmul_simd(&a, &b, &mut o, 2, 3, 2).unwrap() {
            assert_eq!(o, [58.0, 64.0, 139.0, 154.0]);
        }
        let mut o = [0.0; 1];
        if super::matmul_simd(&[3.0], &[4.0], &mut o, 1, 1, 1).unwrap() {
            assert_eq!(o, [12.0]);
        }
    }

    #[test]
    fn simd_matches_scalar_shapes() {
        for &(m, k, n) in &[
            (1, 1, 1),
            (7, 9, 5),
            (64, 64, 64),
            (3, 5, 8),
            (3, 5, 16),
            (3, 5, 9),
            (4, 17, 23),
            (2, 3, 7),
        ] {
            let a = rand_vec(m * k, 12345 + m as u32);
            let b = rand_vec(k * n, 777 + n as u32);
            check_simd(&a, &b, m, k, n);
        }
    }

    #[test]
    fn simd_zero_dims() {
        // k = 0: SIMD 経路でも out を 0 で上書きする。
        let mut o = [9.0; 6];
        if super::matmul_simd(&[], &[], &mut o, 2, 0, 3).unwrap() {
            assert_eq!(o, [0.0; 6]);
        }
        // m = 0 / n = 0 は空出力で成功する。
        let mut e: [f32; 0] = [];
        assert!(super::matmul_simd(&[], &[1.0; 6], &mut e, 0, 2, 3).is_ok());
        assert!(super::matmul_simd(&[1.0; 6], &[], &mut e, 2, 3, 0).is_ok());
    }

    #[test]
    fn simd_shape_errors() {
        let mut o = [0.0; 4];
        assert!(super::matmul_simd(&[1.0; 5], &[1.0; 6], &mut o, 2, 3, 2).is_err());
    }

    /// 並列経路は 1 スレッドの AVX2 経路とビット単位で一致する。
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn parallel_matches_serial_exactly() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        for &(m, k, n) in &[(256, 64, 96), (37, 512, 64), (129, 128, 64)] {
            let a = rand_vec(m * k, 31 + m as u32);
            let b = rand_vec(k * n, 97 + n as u32);
            let mut par = vec![0.0; m * n];
            super::matmul(&a, &b, &mut par, m, k, n).unwrap();
            let mut ser = vec![0.0; m * n];
            // SAFETY: 実行時検出済み・長さは rand_vec で一致。
            unsafe { super::avx2::matmul(&a, &b, &mut ser, m, k, n) };
            assert_eq!(par, ser, "m{m} k{k} n{n}");
        }
    }

    #[test]
    fn dispatch_matches_scalar_64() {
        let a = rand_vec(64 * 64, 1);
        let b = rand_vec(64 * 64, 2);
        let (mut s, mut d) = (vec![0.0; 4096], vec![0.0; 4096]);
        super::matmul_scalar(&a, &b, &mut s, 64, 64, 64).unwrap();
        super::matmul(&a, &b, &mut d, 64, 64, 64).unwrap();
        for (x, y) in s.iter().zip(&d) {
            assert!((x - y).abs() <= 1e-4 * x.abs().max(1.0));
        }
    }
}
