//! 行列積と転置（行優先）。

use crate::{check_len, checked_mul};
use nexyra_core::Result;

pub(crate) fn matmul(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    check_len("matmul: a", a.len(), checked_mul(m, k)?)?;
    check_len("matmul: b", b.len(), checked_mul(k, n)?)?;
    check_len("matmul: out", out.len(), checked_mul(m, n)?)?;
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            out[i * n + j] = acc;
        }
    }
    Ok(())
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
}
