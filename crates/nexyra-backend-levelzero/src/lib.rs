//! # nexyra-backend-levelzero
//!
//! Level Zero バックエンド（Intel）。
//!
//! 現時点では骨格のみで、公開 API は実装フェーズで追加する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![deny(unsafe_op_in_unsafe_fn)]

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-backend-levelzero";
