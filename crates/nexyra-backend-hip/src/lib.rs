//! # nexyra-backend-hip
//!
//! HIP バックエンド（AMD）。
//!
//! `libamdhip64.so` を `dlopen` し、デバイス列挙・メモリ転送・
//! 外部 HSACO の読み込みとカーネル起動を提供する。カーネルのコンパイルは
//! 行わない（`hipcc --genco` などで作ったコードオブジェクトを
//! [`Hip::load_module`](ffi::Hip::load_module) に渡す）。
//! [`Hip::matmul_hsaco`] は契約に沿った行列積カーネルを起動する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![deny(unsafe_op_in_unsafe_fn)]

pub mod ffi;
pub mod matmul;

pub use ffi::{Hip, Kernel, Module};
pub use matmul::{matmul_launch, MATMUL_BLOCK, MATMUL_CONTRACT};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-backend-hip";

/// HIP のローダを開き、デバイス数を返す。無い環境では `Error::Unsupported`。
pub fn probe() -> nexyra_core::Result<usize> {
    Hip::open()?.device_count()
}
