//! # nexyra-tensor
//!
//! テンソルの論理表現（shape・stride・dtype）と基本演算。
//!
//! 現時点では骨格のみで、公開 API は実装フェーズで追加する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-tensor";
