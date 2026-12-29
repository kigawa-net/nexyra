//! RMSNorm / LayerNorm。

use crate::{check_len, checked_mul, PARALLEL_MIN_ELEMS};
use nexyra_core::Result;
use rayon::prelude::*;

fn validate(
    x: &[f32],
    out: &[f32],
    params: &[(&str, &[f32])],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let total = checked_mul(rows, cols)?;
    check_len("norm: x", x.len(), total)?;
    check_len("norm: out", out.len(), total)?;
    for (name, p) in params {
        check_len(&format!("norm: {name}"), p.len(), cols)?;
    }
    Ok(())
}

pub(crate) fn rms_norm(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    validate(x, out, &[("weight", weight)], rows, cols)?;
    if cols == 0 {
        return Ok(());
    }
    let run = |src_rows: &[f32], dst_rows: &mut [f32]| {
        for (src, dst) in src_rows
            .chunks_exact(cols)
            .zip(dst_rows.chunks_exact_mut(cols))
        {
            let ms = src.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for ((d, &v), &w) in dst.iter_mut().zip(src).zip(weight) {
                *d = v * inv * w;
            }
        }
    };
    let threads = rayon::current_num_threads();
    if threads > 1 && rows.saturating_mul(cols) >= PARALLEL_MIN_ELEMS && rows > 1 {
        let chunk = rows.div_ceil(threads).max(1) * cols;
        out.par_chunks_mut(chunk)
            .zip(x.par_chunks(chunk))
            .for_each(|(dst, src)| run(src, dst));
    } else {
        run(x, out);
    }
    Ok(())
}

pub(crate) fn layer_norm(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    validate(x, out, &[("weight", weight), ("bias", bias)], rows, cols)?;
    if cols == 0 {
        return Ok(());
    }
    let run = |src_rows: &[f32], dst_rows: &mut [f32]| {
        for (src, dst) in src_rows
            .chunks_exact(cols)
            .zip(dst_rows.chunks_exact_mut(cols))
        {
            let mean = src.iter().sum::<f32>() / cols as f32;
            let var = src.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for (((d, &v), &w), &b) in dst.iter_mut().zip(src).zip(weight).zip(bias) {
                *d = (v - mean) * inv * w + b;
            }
        }
    };
    let threads = rayon::current_num_threads();
    if threads > 1 && rows.saturating_mul(cols) >= PARALLEL_MIN_ELEMS && rows > 1 {
        let chunk = rows.div_ceil(threads).max(1) * cols;
        out.par_chunks_mut(chunk)
            .zip(x.par_chunks(chunk))
            .for_each(|(dst, src)| run(src, dst));
    } else {
        run(x, out);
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
    fn rms_norm_known() {
        // x=[3,4]: mean(x^2)=12.5, rms=sqrt(12.5)=3.5355339
        // out = [3,4]/3.5355339 * [1,2] = [0.8485281, 2.2627417]
        let mut o = [0.0; 2];
        CpuBackend::new()
            .rms_norm(&[3.0, 4.0], &[1.0, 2.0], &mut o, 1, 2, 0.0)
            .unwrap();
        assert!(close(o[0], 0.848_528_1, 1e-6));
        assert!(close(o[1], 2.262_741_7, 1e-6));
    }

    #[test]
    fn rms_norm_rows_independent() {
        let mut o = [0.0; 4];
        CpuBackend::new()
            .rms_norm(&[3.0, 4.0, 6.0, 8.0], &[1.0, 1.0], &mut o, 2, 2, 0.0)
            .unwrap();
        // スケール不変なので両行は同じ結果
        assert!(close(o[0], o[2], 1e-6));
        assert!(close(o[1], o[3], 1e-6));
    }

    #[test]
    fn layer_norm_zero_mean() {
        // x=[1,2,3,4]: mean 2.5, var 1.25, 正規化後の平均は 0
        let mut o = [0.0; 4];
        CpuBackend::new()
            .layer_norm(
                &[1.0, 2.0, 3.0, 4.0],
                &[1.0; 4],
                &[0.0; 4],
                &mut o,
                1,
                4,
                0.0,
            )
            .unwrap();
        assert!(close(o.iter().sum::<f32>() / 4.0, 0.0, 1e-6));
        // (1-2.5)/sqrt(1.25) = -1.3416408
        assert!(close(o[0], -1.341_640_8, 1e-6));
        assert!(close(o[3], 1.341_640_8, 1e-6));
    }

    #[test]
    fn layer_norm_weight_bias() {
        // x=[1,3]: mean 2, var 1 -> [-1, 1] * [2,2] + [1,1] = [-1, 3]
        let mut o = [0.0; 2];
        CpuBackend::new()
            .layer_norm(&[1.0, 3.0], &[2.0, 2.0], &[1.0, 1.0], &mut o, 1, 2, 0.0)
            .unwrap();
        assert!(close(o[0], -1.0, 1e-6));
        assert!(close(o[1], 3.0, 1e-6));
    }

    #[test]
    fn errors_and_edges() {
        let be = CpuBackend::new();
        let mut o = [0.0; 4];
        assert!(matches!(
            be.rms_norm(&[1.0; 4], &[1.0; 3], &mut o, 2, 2, 1e-5),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.rms_norm(&[1.0; 3], &[1.0; 2], &mut o, 2, 2, 1e-5),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.layer_norm(&[1.0; 4], &[1.0; 2], &[1.0; 3], &mut o, 2, 2, 1e-5),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            be.layer_norm(&[1.0; 4], &[1.0; 2], &[1.0; 2], &mut [0.0; 3], 2, 2, 1e-5),
            Err(Error::Shape { .. })
        ));
        assert!(be.rms_norm(&[], &[], &mut [], 2, 0, 1e-5).is_ok());
        assert!(be
            .layer_norm(&[], &[1.0; 2], &[1.0; 2], &mut [], 0, 2, 1e-5)
            .is_ok());
    }
}
