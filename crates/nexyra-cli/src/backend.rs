//! 学習で使う計算バックエンドの選択。
//!
//! 既定は CPU。`NEXYRA_BACKEND=vulkan` で Vulkan（add / matmul のみ GPU、
//! それ以外は CPU）を試す。Vulkan が使えない環境では自動で CPU に戻る。

use nexyra_backend_cpu::CpuBackend;
use nexyra_backend_vulkan::VulkanBackend;
use nexyra_compute::{Backend, Device};
use nexyra_core::Result;

/// CPU と Vulkan を切り替えるバックエンド。
pub(crate) enum AnyBackend {
    /// CPU のみ。
    Cpu(CpuBackend),
    /// Vulkan（未対応演算は CPU）。
    Vulkan(Box<VulkanBackend>),
}

/// 環境変数 `NEXYRA_BACKEND` と明示指定からバックエンドを選ぶ。
///
/// - `explicit`: `--backend` フラグの値。`NEXYRA_BACKEND` より優先される
/// - `cpu`: CPU
/// - `vulkan`: Vulkan（使えなければ警告して CPU）
/// - 未設定 / その他: CPU
pub(crate) fn select_backend(explicit: Option<&str>) -> AnyBackend {
    let chosen = explicit
        .map(str::to_string)
        .or_else(|| std::env::var("NEXYRA_BACKEND").ok());
    match chosen.as_deref() {
        Some("vulkan") => match VulkanBackend::new() {
            Ok(be) => AnyBackend::Vulkan(Box::new(be)),
            Err(e) => {
                eprintln!("NEXYRA_BACKEND=vulkan を指定されましたが Vulkan を使えません: {e}");
                eprintln!("CPU にフォールバックします");
                AnyBackend::Cpu(CpuBackend::new())
            }
        },
        _ => AnyBackend::Cpu(CpuBackend::new()),
    }
}

impl Backend for AnyBackend {
    fn device(&self) -> Device {
        match self {
            Self::Cpu(be) => be.device(),
            Self::Vulkan(be) => be.device(),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Cpu(be) => be.name(),
            Self::Vulkan(be) => be.name(),
        }
    }

    fn synchronize(&self) -> Result<()> {
        match self {
            Self::Cpu(be) => be.synchronize(),
            Self::Vulkan(be) => be.synchronize(),
        }
    }

    fn add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        match self {
            Self::Cpu(be) => be.add(a, b, out),
            Self::Vulkan(be) => Backend::add(be.as_ref(), a, b, out),
        }
    }

    fn sub(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        match self {
            Self::Cpu(be) => be.sub(a, b, out),
            Self::Vulkan(be) => Backend::sub(be.as_ref(), a, b, out),
        }
    }

    fn mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        match self {
            Self::Cpu(be) => be.mul(a, b, out),
            Self::Vulkan(be) => Backend::mul(be.as_ref(), a, b, out),
        }
    }

    fn div(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        match self {
            Self::Cpu(be) => be.div(a, b, out),
            Self::Vulkan(be) => Backend::div(be.as_ref(), a, b, out),
        }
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
        match self {
            Self::Cpu(be) => be.matmul(a, b, out, m, k, n),
            Self::Vulkan(be) => Backend::matmul(be.as_ref(), a, b, out, m, k, n),
        }
    }

    fn transpose(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        match self {
            Self::Cpu(be) => be.transpose(a, out, rows, cols),
            Self::Vulkan(be) => Backend::transpose(be.as_ref(), a, out, rows, cols),
        }
    }

    fn sum(&self, a: &[f32]) -> Result<f32> {
        match self {
            Self::Cpu(be) => be.sum(a),
            Self::Vulkan(be) => Backend::sum(be.as_ref(), a),
        }
    }

    fn mean(&self, a: &[f32]) -> Result<f32> {
        match self {
            Self::Cpu(be) => be.mean(a),
            Self::Vulkan(be) => Backend::mean(be.as_ref(), a),
        }
    }

    fn max(&self, a: &[f32]) -> Result<f32> {
        match self {
            Self::Cpu(be) => be.max(a),
            Self::Vulkan(be) => Backend::max(be.as_ref(), a),
        }
    }

    fn relu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        match self {
            Self::Cpu(be) => be.relu(a, out),
            Self::Vulkan(be) => Backend::relu(be.as_ref(), a, out),
        }
    }

    fn silu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        match self {
            Self::Cpu(be) => be.silu(a, out),
            Self::Vulkan(be) => Backend::silu(be.as_ref(), a, out),
        }
    }

    fn gelu(&self, a: &[f32], out: &mut [f32]) -> Result<()> {
        match self {
            Self::Cpu(be) => be.gelu(a, out),
            Self::Vulkan(be) => Backend::gelu(be.as_ref(), a, out),
        }
    }

    fn softmax(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()> {
        match self {
            Self::Cpu(be) => be.softmax(a, out, rows, cols),
            Self::Vulkan(be) => Backend::softmax(be.as_ref(), a, out, rows, cols),
        }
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
        match self {
            Self::Cpu(be) => be.rms_norm(x, weight, out, rows, cols, eps),
            Self::Vulkan(be) => Backend::rms_norm(be.as_ref(), x, weight, out, rows, cols, eps),
        }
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
        match self {
            Self::Cpu(be) => be.layer_norm(x, weight, bias, out, rows, cols, eps),
            Self::Vulkan(be) => {
                Backend::layer_norm(be.as_ref(), x, weight, bias, out, rows, cols, eps)
            }
        }
    }
}
