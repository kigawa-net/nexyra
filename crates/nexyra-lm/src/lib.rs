//! # nexyra-lm
//!
//! 言語モデル本体（backbone・LM head）。
//!
//! 現時点では骨格のみで、公開 API は実装フェーズで追加する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-lm";
