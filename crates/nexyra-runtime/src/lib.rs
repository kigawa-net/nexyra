//! # nexyra-runtime
//!
//! 分散ランタイム（配置・障害検出・再スケジューリング）。
//!
//! 現時点では骨格のみで、公開 API は実装フェーズで追加する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-runtime";
