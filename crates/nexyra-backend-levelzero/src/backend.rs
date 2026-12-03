//! Level Zero の [`Backend`] 実装。
//!
//! デバイスが無い環境や、ドライバが `Unsupported` を返した演算は CPU 実装で
//! 処理する。GPU で実行できた場合は [`DeviceKind::LevelZero`] を名乗る。

use nexyra_backend_cpu::CpuBackend;
use nexyra_compute::{Backend, Device, DeviceKind};
use nexyra_core::{Error, Result};

use crate::compute;

/// Level Zero バックエンド（CPU フォールバック付き）。
///
/// 生成時にローダとデバイスの有無を確認する。デバイスが無ければ
/// [`Backend::device`] は CPU を返し、すべての演算を CPU で実行する。
pub struct LevelZeroBackend {
    available: bool,
    cpu: CpuBackend,
    vram_bytes: Option<u64>,
}

impl LevelZeroBackend {
    /// ローダを開いてデバイス数を確認し、バックエンドを生成する。
    ///
    /// ドライバが無い場合もエラーにはせず、CPU フォールバックとして動く。
    /// 取得できた場合はデバイスローカルメモリの合計も保持する。
    pub fn new() -> Self {
        let (available, vram_bytes) = match crate::ffi::LevelZero::open() {
            Ok(lz) => {
                let count = lz.device_count().unwrap_or(0);
                let vram = if count > 0 {
                    lz.memory_info()
                        .ok()
                        .and_then(|devices| devices.into_iter().map(|d| d.memory_bytes).max())
                } else {
                    None
                };
                (count > 0, vram)
            }
            Err(_) => (false, None),
        };
        Self {
            available,
            cpu: CpuBackend::new(),
            vram_bytes,
        }
    }

    /// GPU が使えるか。`false` ならすべての演算が CPU で実行される。
    pub fn is_available(&self) -> bool {
        self.available
    }
}

impl Default for LevelZeroBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for LevelZeroBackend {
    fn device(&self) -> Device {
        if self.available {
            Device::new(DeviceKind::LevelZero, 0)
        } else {
            Device::CPU
        }
    }

    fn name(&self) -> &'static str {
        if self.available {
            "levelzero"
        } else {
            "cpu-fallback"
        }
    }

    fn vram_bytes(&self) -> Option<u64> {
        self.vram_bytes
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        if self.available {
            match compute::add(a, b, out) {
                Ok(()) => return Ok(()),
                Err(Error::Unsupported(_)) => {}
                Err(e) => return Err(e),
            }
        }
        self.cpu.add(a, b, out)
    }

    fn sub(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        self.cpu.sub(a, b, out)
    }

    fn mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        self.cpu.mul(a, b, out)
    }

    fn div(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        self.cpu.div(a, b, out)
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
        if self.available {
            match compute::matmul(a, b, m, k, n) {
                Ok(got) => {
                    if got.len() != out.len() {
                        return Err(Error::shape("levelzero matmul: output length mismatch"));
                    }
                    out.copy_from_slice(&got);
                    return Ok(());
                }
                Err(Error::Unsupported(_)) => {}
                Err(e) => return Err(e),
            }
        }
        self.cpu.matmul(a, b, out, m, k, n)
    }

    fn transpose(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        self.cpu.transpose(a, out, rows, cols)
    }

    fn sum(&self, a: &[f32]) -> Result<f32> {
        self.cpu.sum(a)
    }

    fn mean(&self, a: &[f32]) -> Result<f32> {
        self.cpu.mean(a)
    }

    fn max(&self, a: &[f32]) -> Result<f32> {
        self.cpu.max(a)
    }

    fn relu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        self.cpu.relu(a, out)
    }

    fn silu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        self.cpu.silu(a, out)
    }

    fn gelu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        self.cpu.gelu(a, out)
    }

    fn softmax(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        self.cpu.softmax(a, out, rows, cols)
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
        self.cpu.rms_norm(x, weight, out, rows, cols, eps)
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
        self.cpu.layer_norm(x, weight, bias, out, rows, cols, eps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let tol = 1e-4f32.max(1e-4 * w.abs());
            assert!((g - w).abs() <= tol, "{what}[{i}]: {g} vs {w}");
        }
    }

    #[test]
    fn add_and_matmul_match_cpu() {
        let be = LevelZeroBackend::new();
        let cpu = CpuBackend::new();

        let a = [1.0f32, -2.0, 3.5, 0.0, 7.0, -1.0];
        let b = [0.5f32, 2.0, -1.5, 4.0, 0.0, 3.0];
        let mut got = [0.0f32; 6];
        let mut want = [0.0f32; 6];
        be.add(&a, &b, &mut got).unwrap();
        cpu.add(&a, &b, &mut want).unwrap();
        assert_eq!(got, want);

        let (m, k, n) = (3, 2, 3);
        let lhs = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rhs = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut got = vec![0.0f32; m * n];
        let mut want = vec![0.0f32; m * n];
        be.matmul(&lhs, &rhs, &mut got, m, k, n).unwrap();
        cpu.matmul(&lhs, &rhs, &mut want, m, k, n).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn other_ops_use_cpu() {
        let be = LevelZeroBackend::new();
        let a = [-1.0f32, 0.0, 2.0];
        let mut out = [0.0f32; 3];
        be.relu(&a, &mut out).unwrap();
        assert_eq!(out, [0.0, 0.0, 2.0]);
        assert_eq!(be.sum(&a).unwrap(), 1.0);
    }

    #[test]
    fn reports_device_consistently() {
        let be = LevelZeroBackend::new();
        if be.is_available() {
            assert_eq!(be.device().kind(), DeviceKind::LevelZero);
            assert_eq!(be.name(), "levelzero");
        } else {
            assert_eq!(be.device(), Device::CPU);
            assert_eq!(be.name(), "cpu-fallback");
        }
    }

    #[test]
    fn matches_cpu_for_all_ops() {
        let lz = LevelZeroBackend::new();
        let cpu = CpuBackend::new();
        let a = [0.5f32, -1.0, 2.0, 3.5, -0.25, 0.0];
        let b = [1.5f32, 0.5, -0.5, 2.0, 4.0, -2.0];
        let mut got = [0.0f32; 6];
        let mut want = [0.0f32; 6];
        macro_rules! binary {
            ($name:literal, $method:ident) => {{
                lz.$method(&a, &b, &mut got).unwrap();
                cpu.$method(&a, &b, &mut want).unwrap();
                close(&got, &want, $name);
            }};
        }
        binary!("add", add);
        binary!("sub", sub);
        binary!("mul", mul);
        binary!("div", div);

        macro_rules! unary {
            ($name:literal, $method:ident) => {{
                lz.$method(&a, &mut got).unwrap();
                cpu.$method(&a, &mut want).unwrap();
                close(&got, &want, $name);
            }};
        }
        unary!("relu", relu);
        unary!("silu", silu);
        unary!("gelu", gelu);
        close(&[lz.sum(&a).unwrap()], &[cpu.sum(&a).unwrap()], "sum");
        close(&[lz.mean(&a).unwrap()], &[cpu.mean(&a).unwrap()], "mean");
        close(&[lz.max(&a).unwrap()], &[cpu.max(&a).unwrap()], "max");

        let x: Vec<f32> = (0..12).map(|i| (i as f32) * 0.2 - 1.0).collect();
        let mut got = vec![0.0f32; 12];
        let mut want = vec![0.0f32; 12];
        lz.softmax(&x, &mut got, 3, 4).unwrap();
        cpu.softmax(&x, &mut want, 3, 4).unwrap();
        close(&got, &want, "softmax");

        let weight = [1.0f32, 0.5, -1.0, 2.0];
        lz.rms_norm(&x, &weight, &mut got, 3, 4, 1e-5).unwrap();
        cpu.rms_norm(&x, &weight, &mut want, 3, 4, 1e-5).unwrap();
        close(&got, &want, "rms_norm");

        let bias = [0.1f32, -0.2, 0.3, 0.4];
        lz.layer_norm(&x, &weight, &bias, &mut got, 3, 4, 1e-5)
            .unwrap();
        cpu.layer_norm(&x, &weight, &bias, &mut want, 3, 4, 1e-5)
            .unwrap();
        close(&got, &want, "layer_norm");
    }

    #[test]
    fn vulkan_and_levelzero_agree() {
        let Ok(vk) = nexyra_backend_vulkan::VulkanBackend::new() else {
            return;
        };
        let lz = LevelZeroBackend::new();
        let (a, b): (Vec<f32>, Vec<f32>) = (
            (0..1031).map(|i| (i as f32) * 0.01 - 5.0).collect(),
            (0..1031).map(|i| 3.0 / (i as f32 + 1.0) - 0.5).collect(),
        );
        let vk_add = vk.add(&a, &b).unwrap();
        let mut lz_add = vec![0.0f32; a.len()];
        lz.add(&a, &b, &mut lz_add).unwrap();
        close(&lz_add, &vk_add, "add");

        let (m, k, n) = (33usize, 35, 37);
        let lhs: Vec<f32> = (0..m * k).map(|i| (i % 11) as f32 - 5.0).collect();
        let rhs: Vec<f32> = (0..k * n).map(|i| (i % 7) as f32 - 3.0).collect();
        let vk_mm = vk.matmul(&lhs, &rhs, m, k, n).unwrap();
        let mut lz_mm = vec![0.0f32; m * n];
        lz.matmul(&lhs, &rhs, &mut lz_mm, m, k, n).unwrap();
        close(&lz_mm, &vk_mm, "matmul");
    }
}
