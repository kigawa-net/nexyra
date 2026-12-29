//! 活性化関数と softmax。

use crate::{check_len, checked_mul, PARALLEL_MIN_ELEMS};
use nexyra_core::Result;
use rayon::prelude::*;

pub(crate) fn unary(
    op: &str,
    a: &[f32],
    out: &mut [f32],
    f: impl Fn(f32) -> f32 + Sync,
) -> Result<()> {
    check_len(&format!("{op}: out"), out.len(), a.len())?;
    if rayon::current_num_threads() > 1 && a.len() >= PARALLEL_MIN_ELEMS {
        out.par_iter_mut().zip(a.par_iter()).for_each(|(o, &x)| {
            *o = f(x);
        });
    } else {
        for (o, &x) in out.iter_mut().zip(a) {
            *o = f(x);
        }
    }
    Ok(())
}

/// GELU（tanh 近似）の 1 要素版。
pub(crate) fn gelu_scalar(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

pub(crate) fn softmax(a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    let total = checked_mul(rows, cols)?;
    check_len("softmax: a", a.len(), total)?;
    check_len("softmax: out", out.len(), total)?;
    if cols == 0 {
        return Ok(());
    }
    let run = |src: &[f32], dst: &mut [f32]| {
        for (src, dst) in src.chunks_exact(cols).zip(dst.chunks_exact_mut(cols)) {
            let max = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = (x - max).exp();
                sum += *d;
            }
            for d in dst.iter_mut() {
                *d /= sum;
            }
        }
    };
    let threads = rayon::current_num_threads();
    if threads > 1 && total >= PARALLEL_MIN_ELEMS && rows > 1 {
        let chunk_rows = rows.div_ceil(threads).max(1);
        let chunk = chunk_rows * cols;
        out.par_chunks_mut(chunk)
            .zip(a.par_chunks(chunk))
            .for_each(|(dst, src)| run(src, dst));
    } else {
        run(a, out);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::CpuBackend;
    use nexyra_compute::Backend;
    use nexyra_core::Error;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn relu_values() {
        let mut o = [0.0; 4];
        CpuBackend::new()
            .relu(&[-1.0, 0.0, 2.5, f32::NAN], &mut o)
            .unwrap();
        assert_eq!(o, [0.0, 0.0, 2.5, 0.0]);
    }

    #[test]
    fn silu_values() {
        let mut o = [0.0; 2];
        CpuBackend::new().silu(&[0.0, 1.0], &mut o).unwrap();
        assert_eq!(o[0], 0.0);
        // 1 * sigmoid(1) = 0.7310586
        assert!(close(o[1], 0.731_058_6, 1e-6));
    }

    #[test]
    fn gelu_values() {
        let mut o = [0.0; 3];
        CpuBackend::new().gelu(&[0.0, 1.0, -1.0], &mut o).unwrap();
        assert_eq!(o[0], 0.0);
        // tanh 近似の既知値: gelu(1) ≈ 0.8411920, gelu(-1) ≈ -0.1588080
        assert!(close(o[1], 0.841_192, 1e-5));
        assert!(close(o[2], -0.158_808, 1e-5));
    }

    #[test]
    fn activation_length_mismatch() {
        let be = CpuBackend::new();
        let mut o = [0.0; 2];
        assert!(matches!(
            be.relu(&[1.0; 3], &mut o),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.silu(&[1.0; 3], &mut o),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.gelu(&[1.0; 3], &mut o),
            Err(Error::Shape { .. })
        ));
    }

    #[test]
    fn softmax_rows_sum_to_one() {
        let a = [1.0, 2.0, 3.0, 1000.0, 1000.0, 1000.0];
        let mut o = [0.0; 6];
        CpuBackend::new().softmax(&a, &mut o, 2, 3).unwrap();
        for row in o.chunks(3) {
            assert!(close(row.iter().sum::<f32>(), 1.0, 1e-6));
        }
        // 大きな入力でも安定: 一様
        assert!(close(o[3], 1.0 / 3.0, 1e-6));
        // softmax([1,2,3]) = [0.0900306, 0.2447285, 0.6652410]
        assert!(close(o[0], 0.090_030_6, 1e-6));
        assert!(close(o[1], 0.244_728_5, 1e-6));
        assert!(close(o[2], 0.665_241, 1e-6));
    }

    #[test]
    fn softmax_errors_and_edges() {
        let be = CpuBackend::new();
        assert!(matches!(
            be.softmax(&[1.0; 5], &mut [0.0; 6], 2, 3),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.softmax(&[1.0; 6], &mut [0.0; 5], 2, 3),
            Err(Error::Shape { .. })
        ));
        assert!(be.softmax(&[], &mut [], 0, 3).is_ok());
        assert!(be.softmax(&[], &mut [], 3, 0).is_ok());
    }
}
