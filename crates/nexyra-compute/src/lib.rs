//! # nexyra-compute
//!
//! 計算バックエンドの抽象を提供する。デバイスの識別と、Phase 1 で必要になる
//! FP32 演算のインターフェースだけを定義する。
//!
//! 具体的な実装は `nexyra-backend-cpu` などのバックエンドクレートが持つ。
//! 演算はすべて連続した `f32` スライスを受け取り、結果を呼び出し側の
//! 出力スライスへ書き込む。形状は引数で明示する。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;

use nexyra_core::{Error, Result};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-compute";

/// デバイスの種類。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// 汎用 CPU。
    Cpu,
    /// Vulkan Compute。
    Vulkan,
    /// NVIDIA CUDA。
    Cuda,
    /// Intel Level Zero。
    LevelZero,
    /// AMD HIP。
    Hip,
}

/// 演算を実行するデバイス。
///
/// `index` は同一種類のデバイス内での番号（GPU 0, GPU 1 など）。CPU は常に 0。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Device {
    kind: DeviceKind,
    index: u32,
}

impl Device {
    /// CPU デバイス。
    pub const CPU: Self = Self {
        kind: DeviceKind::Cpu,
        index: 0,
    };

    /// デバイスを生成する。CPU 以外は `index` で個体を指定する。
    pub const fn new(kind: DeviceKind, index: u32) -> Self {
        Self { kind, index }
    }

    /// デバイスの種類。
    pub const fn kind(self) -> DeviceKind {
        self.kind
    }

    /// 同一種類内での番号。
    pub const fn index(self) -> u32 {
        self.index
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            DeviceKind::Cpu => write!(f, "cpu"),
            other => write!(f, "{other:?}:{}", self.index),
        }
    }
}

/// 計算バックエンド。
///
/// すべての演算は FP32 の連続スライスを対象とする。入力長・出力長が
/// 引数の形状と一致しない場合は `nexyra_core::Error::Shape` を返す。
/// 実装はスレッド間で共有できること（`Send + Sync`）。
pub trait Backend: Send + Sync {
    /// このバックエンドが実行するデバイス。
    fn device(&self) -> Device;

    /// 実装名（例: "cpu-scalar"）。
    fn name(&self) -> &'static str;

    /// デバイスの VRAM 容量（バイト）。不明なら `None`。
    ///
    /// 統合 GPU では共有メモリのうち device-local とされた領域を返す。
    /// 検出できないバックエンドは既定の `None` のままでよい。
    fn vram_bytes(&self) -> Option<u64> {
        None
    }

    /// 未完了の非同期処理を完了させる。CPU 実装では何もしない。
    fn synchronize(&self) -> Result<()>;

    /// 要素ごとの加算。`a`、`b`、`out` は同じ長さでなければならない。
    fn add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()>;

    /// 要素ごとの減算。`a`、`b`、`out` は同じ長さでなければならない。
    fn sub(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()>;

    /// 要素ごとの乗算。`a`、`b`、`out` は同じ長さでなければならない。
    fn mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()>;

    /// 要素ごとの除算。`a`、`b`、`out` は同じ長さでなければならない。
    fn div(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()>;

    /// 行列積 `out[m, n] = a[m, k] * b[k, n]`。
    ///
    /// 入力は行優先で連続していること。
    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()>;

    /// 転置。`a[rows, cols]` から `out[cols, rows]` を作る。
    fn transpose(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()>;

    /// 全要素の和。
    fn sum(&self, a: &[f32]) -> Result<f32>;

    /// 全要素の平均。空スライスは形状エラー。
    fn mean(&self, a: &[f32]) -> Result<f32>;

    /// 全要素の最大値。空スライスは形状エラー。
    fn max(&self, a: &[f32]) -> Result<f32>;

    /// ReLU。
    fn relu(&self, a: &[f32], out: &mut [f32]) -> Result<()>;

    /// SiLU（`x * sigmoid(x)`）。
    fn silu(&self, a: &[f32], out: &mut [f32]) -> Result<()>;

    /// GELU（tanh 近似）。
    ///
    /// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
    fn gelu(&self, a: &[f32], out: &mut [f32]) -> Result<()>;

    /// 行ごとの softmax。`a[rows, cols]` を正規化して `out` に書く。
    ///
    /// 数値安定性のため、各行の最大値を引いてから指数を取る。
    fn softmax(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<()>;

    /// RMSNorm。`x[rows, cols]` を `weight[cols]` で正規化する。
    ///
    /// `out = x / sqrt(mean(x^2) + eps) * weight`
    fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()>;

    /// LayerNorm。`x[rows, cols]` を `weight[cols]`・`bias[cols]` で正規化する。
    #[allow(clippy::too_many_arguments)]
    fn layer_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()>;
}

/// 量子化行列積の実行先。
///
/// INT8 活性と INT8 / INT4 重みの積和を i32 で返す。スケールは掛けない。
/// CPU と GPU のバックエンドが同じ形で実装でき、量子化線形層から使う。
pub trait QuantizedMatmul: Send + Sync {
    /// `x[m, k]`（INT8）× `w[n, k]`（INT8）→ `[m, n]`（i32）。
    fn matmul_i8(&self, x: &[i8], w: &[i8], m: usize, k: usize, n: usize) -> Result<Vec<i32>>;

    /// `x[m, k]`（INT8）× `w[n, k]`（INT4、2 値パック）→ `[m, n]`（i32）。
    ///
    /// 重みは下位ニブルが先。`w.len()` は `n * k` の要素数に対するパック長
    /// `(n * k).div_ceil(2)` でなければならない。
    fn matmul_i4_packed(
        &self,
        x: &[i8],
        w: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<i32>>;
}

/// 量子化行列積の CPU 参照実装（ポータブルなスカラー実装）。
///
/// 正しさの比較基準に使う。速い経路は `nexyra-backend-cpu` の
/// [`QuantizedMatmul`] 実装（AVX2）を使う。
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuQuantizedMatmul;

impl QuantizedMatmul for CpuQuantizedMatmul {
    fn matmul_i8(&self, x: &[i8], w: &[i8], m: usize, k: usize, n: usize) -> Result<Vec<i32>> {
        let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
        let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
        if x.len() != mk || w.len() != kn {
            return Err(Error::shape(format!(
                "quant matmul: expected x.len()={mk}, w.len()={kn}, got {} and {}",
                x.len(),
                w.len()
            )));
        }
        let mut out = vec![0i32; m * n];
        for t in 0..m {
            for r in 0..n {
                let mut acc = 0i32;
                for c in 0..k {
                    acc += i32::from(x[t * k + c]) * i32::from(w[r * k + c]);
                }
                out[t * n + r] = acc;
            }
        }
        Ok(out)
    }

    fn matmul_i4_packed(
        &self,
        x: &[i8],
        w: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<i32>> {
        let mk = m.checked_mul(k).ok_or(Error::Overflow)?;
        let kn = k.checked_mul(n).ok_or(Error::Overflow)?;
        if x.len() != mk || w.len() != kn.div_ceil(2) {
            return Err(Error::shape(format!(
                "quant matmul: expected x.len()={mk}, w.len()={}, got {} and {}",
                kn.div_ceil(2),
                x.len(),
                w.len()
            )));
        }
        let mut out = vec![0i32; m * n];
        for t in 0..m {
            for r in 0..n {
                let mut acc = 0i32;
                for c in 0..k {
                    acc += i32::from(x[t * k + c]) * i32::from(unpack_i4(w, r * k + c));
                }
                out[t * n + r] = acc;
            }
        }
        Ok(out)
    }
}

fn unpack_i4(data: &[u8], index: usize) -> i8 {
    let nibble = (data[index / 2] >> ((index % 2) * 4)) & 0x0f;
    ((nibble << 4) as i8) >> 4
}
