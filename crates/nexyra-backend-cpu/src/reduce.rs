//! 全要素の縮約。

use nexyra_core::{Error, Result};

fn non_empty(op: &str, a: &[f32]) -> Result<()> {
    if a.is_empty() {
        Err(Error::shape(format!("{op}: empty input")))
    } else {
        Ok(())
    }
}

/// 全要素の和。空は形状エラー。NaN を含めば NaN。
pub(crate) fn sum(a: &[f32]) -> Result<f32> {
    non_empty("sum", a)?;
    Ok(a.iter().sum())
}

/// 平均。空は形状エラー。NaN を含めば NaN。
pub(crate) fn mean(a: &[f32]) -> Result<f32> {
    non_empty("mean", a)?;
    Ok(a.iter().sum::<f32>() / a.len() as f32)
}

/// 最大値。空は形状エラー。`f32::max` により NaN は無視される。
pub(crate) fn max(a: &[f32]) -> Result<f32> {
    non_empty("max", a)?;
    Ok(a.iter().copied().fold(a[0], f32::max))
}

#[cfg(test)]
mod tests {
    use crate::CpuBackend;
    use nexyra_compute::Backend;
    use nexyra_core::Error;

    #[test]
    fn values() {
        let be = CpuBackend::new();
        let a = [1.0, -2.0, 4.0, 5.0];
        assert_eq!(be.sum(&a).unwrap(), 8.0);
        assert_eq!(be.mean(&a).unwrap(), 2.0);
        assert_eq!(be.max(&a).unwrap(), 5.0);
        assert_eq!(be.max(&[-3.0, -1.0]).unwrap(), -1.0);
    }

    #[test]
    fn nan_semantics() {
        let be = CpuBackend::new();
        assert_eq!(be.max(&[1.0, f32::NAN, 3.0]).unwrap(), 3.0);
        assert!(be.max(&[f32::NAN]).unwrap().is_nan());
        assert!(be.sum(&[1.0, f32::NAN]).unwrap().is_nan());
    }

    #[test]
    fn empty_is_shape_error() {
        let be = CpuBackend::new();
        assert!(matches!(be.sum(&[]), Err(Error::Shape { .. })));
        assert!(matches!(be.mean(&[]), Err(Error::Shape { .. })));
        assert!(matches!(be.max(&[]), Err(Error::Shape { .. })));
    }
}
