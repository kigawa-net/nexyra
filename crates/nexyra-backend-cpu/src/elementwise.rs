//! 要素ごとの二項演算。

use crate::check_len;
use nexyra_core::Result;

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
}
