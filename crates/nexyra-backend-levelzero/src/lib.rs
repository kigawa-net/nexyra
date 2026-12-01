//! # nexyra-backend-levelzero
//!
//! Level Zero バックエンド（Intel）。
//!
//! `libze_loader.so.1` を `dlopen` し、`nexyra-kernel` が組み立てた SPIR-V を
//! Level Zero のカーネルとして実行する。要素加算 [`add`] と行列積
//! [`compute::matmul`] を実装し、[`LevelZeroBackend`] として
//! `nexyra_compute::Backend` に接続する。デバイスが無い環境では CPU に
//! フォールバックする。
//!
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![deny(unsafe_op_in_unsafe_fn)]

pub mod backend;
pub mod compute;
pub mod ffi;

pub use backend::LevelZeroBackend;
pub use compute::{add, matmul};
pub use ffi::LevelZero;

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-backend-levelzero";

/// Level Zero のローダを開き、ドライバ数を返す。無い環境では `Error::Unsupported`。
pub fn probe() -> nexyra_core::Result<u32> {
    LevelZero::open()?.driver_count()
}
