//! # nexyra-infer
//!
//! 推論エンジン（KV cache・batching・投機的デコード）。
//!
//! 現時点では骨格のみで、公開 API は実装フェーズで追加する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-infer";

mod sampler;

pub use sampler::{greedy, Sampler, SamplingConfig};

mod generate;

pub use generate::{
    BatchEvent, BatchRequest, BatchRunner, CachedBatchGenerator, CachedGenerator, GenerateConfig,
    Generator,
};
