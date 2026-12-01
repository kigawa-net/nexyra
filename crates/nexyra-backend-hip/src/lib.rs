//! # nexyra-backend-hip
//!
//! HIP バックエンド（AMD）。
//!
//! 現時点では骨格のみで、公開 API は実装フェーズで追加する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![deny(unsafe_op_in_unsafe_fn)]

pub mod ffi;

pub use ffi::Hip;

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-backend-hip";

/// HIP のローダを開き、デバイス数を返す。無い環境では `Error::Unsupported`。
pub fn probe() -> nexyra_core::Result<usize> {
    Hip::open()?.device_count()
}
