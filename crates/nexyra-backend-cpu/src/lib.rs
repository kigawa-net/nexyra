//! # nexyra-backend-cpu
//!
//! CPU バックエンド。`nexyra_compute::Backend` を実装する。
//! 基本はスカラー実装で、x86_64 かつ実行時に AVX2/FMA が使える場合のみ
//! `matmul` と要素演算（add/sub/mul/div）が SIMD カーネルに切り替わる。
//! `unsafe` は `simd` 系カーネル内に閉じ込めている。
//!
//! 要素演算の SIMD 版は IEEE 演算のままなのでスカラー版と NaN/Inf の挙動も同じ。
//!
//! ## NaN の扱い
//! - `max` は `f32::max` を畳み込むため、NaN は無視される（全要素が NaN の場合のみ NaN）。
//! - `sum` / `mean` は通常の加算なので NaN が一つでもあれば NaN になる。
//! - `relu` は `x > 0.0` の比較で判定するため NaN は `0.0` になる。

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod activation;
mod elementwise;
pub mod int8;
mod matmul;
mod norm;
mod reduce;

use nexyra_compute::{Backend, Device, QuantizedMatmul};
use nexyra_core::{Error, Result};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-backend-cpu";

/// 並列化する最小の要素数（要素演算・softmax・正規化）。
/// これ未満はスレッド起動のオーバーヘッドが計算を上回る。
pub(crate) const PARALLEL_MIN_ELEMS: usize = 32_768;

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
        elementwise::add(a, b, out)
    }

    fn sub(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        elementwise::sub(a, b, out)
    }

    fn mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        elementwise::mul(a, b, out)
    }

    fn div(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        elementwise::div(a, b, out)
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

/// 量子化行列積の CPU 実装。AVX2 の `dot` を使う（[`nexyra_compute::CpuQuantizedMatmul`] は
/// ポータブルな参照実装）。
impl QuantizedMatmul for CpuBackend {
    fn matmul_i8(&self, x: &[i8], w: &[i8], m: usize, k: usize, n: usize) -> Result<Vec<i32>> {
        int8::matmul_nk(x, w, m, k, n)
    }

    fn matmul_i4_packed(
        &self,
        x: &[i8],
        w: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<i32>> {
        int8::matmul_i4_nk(x, w, m, k, n)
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
