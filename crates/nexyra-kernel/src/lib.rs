//! # nexyra-kernel
//!
//! カーネル記述と起動インターフェース、および SPIR-V カーネルの生成。
//!
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。
//!
//! ## SPIR-V 要素演算カーネルとバックエンドとの契約
//!
//! [`elementwise_add`] / [`elementwise_mul`] / [`relu`] / [`scale`] が返すモジュールは
//! 次の契約に従う（Vulkan バックエンドはこれに合わせてパイプラインを作る）。
//!
//! - 対象は FP32 の 1 次元配列。SPIR-V 1.3、`Shader` capability、Logical/GLSL450。
//!   storage buffer を `StorageBuffer` ストレージクラスで使うため Vulkan 1.1 以上が必要。
//! - EntryPoint は `"main"`（`GLCompute`）、`LocalSize = 64, 1, 1`
//!   （[`LOCAL_SIZE_X`]）。ディスパッチのグループ数は `ceil(count / 64)`。
//! - DescriptorSet 0 の storage buffer（std430、`struct { float data[]; }`、
//!   `Block`、`ArrayStride 4`）:
//!   - binding 0: 入力 `a`
//!   - binding 1: 入力 `b`（add / mul のみ。relu / scale では宣言されない）
//!   - binding 2: 出力 `out`
//! - Push constant（offset 0 から）:
//!   - add / mul / relu: `{ uint count; }`（size 4）
//!   - scale: `{ uint count; float factor; }`（`count` は offset 0、`factor` は offset 4、size 8）
//! - `GlobalInvocationId.x < count` のときだけ `out[gid]` を書く。
//!
//! ## SPIR-V matmul カーネル
//!
//! [`matmul_f32`] は行優先 f32 の `C[M,N] = A[M,K] * B[K,N]` を計算する。
//! binding 0/1/2 = A/B/C、push constant `{ uint m; uint k; uint n; }`（offset 0/4/8）、
//! `LocalSize = 16, 16, 1`（[`MATMUL_LOCAL_X`] / [`MATMUL_LOCAL_Y`]）、
//! x = 列・y = 行、ディスパッチは `(ceil(n/16), ceil(m/16), 1)`。
//!
//! ## Level Zero（Kernel 実行モデル）用カーネル
//!
//! [`elementwise_add_kernel`] / [`elementwise_mul_kernel`] / [`relu_kernel`] /
//! [`scale_kernel`] / [`matmul_f32_kernel`] は Level Zero 向けに
//! `Kernel` 実行モデル（`Addresses` + `Kernel` capability、Physical64 / OpenCL）で
//! 組み立てたモジュールを返す。Vulkan 版との違いは次のとおり。
//!
//! - モジュールは SPIR-V 1.0（Level Zero が必ず受け付ける版）。
//! - エントリポイントの実行モデルは `Kernel`。`LocalSize` は Vulkan 版と同じ。
//! - バッファは descriptor set ではなく `CrossWorkgroup` のポインタを
//!   `OpFunctionParameter` で受け取る（`zeKernelSetArgumentValue` の引数順）。
//! - 次元や件数は push constant ではなくスカラ引数で受け取る。
//!
//! | カーネル | 引数 |
//! | --- | --- |
//! | `elementwise_add_kernel` / `elementwise_mul_kernel` | `(A, B, Out, uint count)` |
//! | `relu_kernel` | `(A, Out, uint count)` |
//! | `scale_kernel` | `(A, Out, uint count, float factor)` |
//! | `matmul_f32_kernel` | `(A, B, C, uint m, uint k, uint n)` |
//!
//! ## glslc を使わない理由
//!
//! 開発環境にシェーダコンパイラ（glslc / glslangValidator）が無く、ビルド時の外部ツール依存も
//! 避けたいので、[`spirv::SpirvBuilder`] で SPIR-V を Rust のみで組み立てる。出力は決定的で、
//! 構造はユニットテストで検証する（GPU での受け入れ検証は Vulkan バックエンド側で行う）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod kernels;
pub mod spirv;

pub use kernels::{
    elementwise_add, elementwise_add_kernel, elementwise_add_relu, elementwise_add_vec4,
    elementwise_mul, elementwise_mul_kernel, matmul_f32, matmul_f32_kernel, relu, relu_kernel,
    scale, scale_kernel, LOCAL_SIZE_X, MATMUL_LOCAL_X, MATMUL_LOCAL_Y,
};

use nexyra_core::{Error, Result};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-kernel";

/// 3 次元のサイズ（グリッド数またはワークグループ内スレッド数）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dim3 {
    /// X 方向。
    pub x: u32,
    /// Y 方向。
    pub y: u32,
    /// Z 方向。
    pub z: u32,
}

impl Dim3 {
    /// 各次元を指定して生成する。
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// 1 次元サイズ（`y = z = 1`）。
    pub const fn linear(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    /// 総要素数。`u64` に収まらない場合は `u64::MAX` に飽和する（0 の判定は正確）。
    pub const fn volume(self) -> u64 {
        (self.x as u64 * self.y as u64).saturating_mul(self.z as u64)
    }
}

/// カーネルの静的な記述。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelDescriptor {
    name: String,
    workgroup_size: Dim3,
}

impl KernelDescriptor {
    /// 記述を生成する。名前が空、またはワークグループサイズに 0 が含まれる場合は形状エラー。
    pub fn new(name: impl Into<String>, workgroup_size: Dim3) -> Result<Self> {
        let name = name.into();
        if name.is_empty() {
            return Err(Error::invalid_argument("kernel name must not be empty"));
        }
        if workgroup_size.volume() == 0 {
            return Err(Error::invalid_argument("workgroup size must be non-zero"));
        }
        Ok(Self {
            name,
            workgroup_size,
        })
    }

    /// カーネル名。
    pub fn name(&self) -> &str {
        &self.name
    }

    /// ワークグループ内のスレッド数。
    pub fn workgroup_size(&self) -> Dim3 {
        self.workgroup_size
    }
}

/// カーネル起動時の構成。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LaunchConfig {
    /// ワークグループ数（グリッドサイズ）。
    pub grid: Dim3,
    /// ワークグループ内のスレッド数。
    pub workgroup: Dim3,
}

impl LaunchConfig {
    /// 構成を生成する。どの次元も 0 であってはならない。
    pub fn new(grid: Dim3, workgroup: Dim3) -> Result<Self> {
        if grid.volume() == 0 || workgroup.volume() == 0 {
            return Err(Error::invalid_argument(
                "grid and workgroup must be non-zero",
            ));
        }
        Ok(Self { grid, workgroup })
    }

    /// 1 次元で `elements` 個を処理するための構成。切り上げでグリッド数を決める。
    ///
    /// `elements == 0`、`workgroup_size == 0`、またはグリッド数が `u32` に収まらない場合はエラー。
    pub fn for_elements(elements: usize, workgroup_size: u32) -> Result<Self> {
        if elements == 0 || workgroup_size == 0 {
            return Err(Error::invalid_argument(
                "elements and workgroup size must be non-zero",
            ));
        }
        let groups = elements.div_ceil(workgroup_size as usize);
        let groups = u32::try_from(groups).map_err(|_| Error::Overflow)?;
        Self::new(Dim3::linear(groups), Dim3::linear(workgroup_size))
    }

    /// 起動されるスレッドの総数。`u64` を超える場合は飽和する。
    pub const fn total_threads(&self) -> u64 {
        self.grid.volume().saturating_mul(self.workgroup.volume())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dim3_volume() {
        assert_eq!(Dim3::new(2, 3, 4).volume(), 24);
        assert_eq!(Dim3::linear(7).volume(), 7);
        assert_eq!(Dim3::new(u32::MAX, u32::MAX, u32::MAX).volume(), u64::MAX);
    }

    #[test]
    fn descriptor_validation() {
        let d = KernelDescriptor::new("add", Dim3::linear(64)).unwrap();
        assert_eq!(d.name(), "add");
        assert_eq!(d.workgroup_size(), Dim3::linear(64));
        assert!(KernelDescriptor::new("", Dim3::linear(64)).is_err());
        assert!(KernelDescriptor::new("x", Dim3::new(8, 0, 1)).is_err());
    }

    #[test]
    fn launch_config_for_elements() {
        let c = LaunchConfig::for_elements(1000, 256).unwrap();
        assert_eq!(c.grid, Dim3::linear(4));
        assert_eq!(c.workgroup, Dim3::linear(256));
        assert_eq!(c.total_threads(), 1024);
        assert_eq!(LaunchConfig::for_elements(256, 256).unwrap().grid.x, 1);
        assert!(LaunchConfig::for_elements(0, 256).is_err());
        assert!(LaunchConfig::for_elements(10, 0).is_err());
    }

    #[test]
    fn launch_config_rejects_zero() {
        assert!(LaunchConfig::new(Dim3::new(0, 1, 1), Dim3::linear(1)).is_err());
        assert!(LaunchConfig::new(Dim3::linear(1), Dim3::new(1, 0, 1)).is_err());
        assert!(LaunchConfig::new(Dim3::linear(2), Dim3::linear(3)).is_ok());
    }
}
