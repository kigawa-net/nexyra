//! # nexyra-backend-cpu
//!
//! CPU（スカラー）バックエンド。`nexyra_compute::Backend` を安全な Rust だけで実装する。
//! Phase 1 では正しさを優先し、最適化や SIMD は行わない。
//!
//! ## NaN の扱い
//! - `max` は `f32::max` を畳み込むため、NaN は無視される（全要素が NaN の場合のみ NaN）。
//! - `sum` / `mean` は通常の加算なので NaN が一つでもあれば NaN になる。
//! - `relu` は `x > 0.0` の比較で判定するため NaN は `0.0` になる。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod activation;
mod elementwise;
mod matmul;
mod norm;
mod reduce;

use nexyra_compute::{Backend, Device};
use nexyra_core::{Error, Result};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-backend-cpu";

/// スカラー実装の CPU バックエンド。
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuBackend;

impl CpuBackend {
    /// バックエンドを生成する。
    pub fn new() -> Self {
        Self
    }
}

/// 長さが `expected` と一致しなければ形状エラーを返す。
pub(crate) fn check_len(what: &str, actual: usize, expected: usize) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::shape(format!(
            "{what}: expected length {expected}, got {actual}"
        )))
    }
}

/// `a * b` をオーバーフロー検査付きで計算する。
pub(crate) fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

impl Backend for CpuBackend {
    fn device(&self) -> Device {
        Device::CPU
    }

    fn name(&self) -> &'static str {
        "cpu-scalar"
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        elementwise::binary("add", a, b, out, |x, y| x + y)
    }

    fn sub(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        elementwise::binary("sub", a, b, out, |x, y| x - y)
    }

    fn mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        elementwise::binary("mul", a, b, out, |x, y| x * y)
    }

    fn div(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        elementwise::binary("div", a, b, out, |x, y| x / y)
    }

    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        matmul::matmul(a, b, out, m, k, n)
    }

    fn transpose(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        matmul::transpose(a, out, rows, cols)
    }

    fn sum(&self, a: &[f32]) -> Result<f32> {
        reduce::sum(a)
    }

    fn mean(&self, a: &[f32]) -> Result<f32> {
        reduce::mean(a)
    }

    fn max(&self, a: &[f32]) -> Result<f32> {
        reduce::max(a)
    }

    fn relu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        activation::unary("relu", a, out, |x| if x > 0.0 { x } else { 0.0 })
    }

    fn silu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        activation::unary("silu", a, out, |x| x / (1.0 + (-x).exp()))
    }

    fn gelu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        activation::unary("gelu", a, out, activation::gelu_scalar)
    }

    fn softmax(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        activation::softmax(a, out, rows, cols)
    }

    fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        norm::rms_norm(x, weight, out, rows, cols, eps)
    }

    fn layer_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        norm::layer_norm(x, weight, bias, out, rows, cols, eps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity() {
        let b = CpuBackend::new();
        assert_eq!(b.device(), Device::CPU);
        assert_eq!(b.name(), "cpu-scalar");
        assert!(b.synchronize().is_ok());
        let _ = CpuBackend;
    }
}
