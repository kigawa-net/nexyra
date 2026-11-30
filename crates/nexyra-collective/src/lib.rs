//! # nexyra-collective
//!
//! AllReduce・AllGather・Broadcast などの集合通信。
//!
//! 現時点では骨格のみで、公開 API は実装フェーズで追加する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-collective";
