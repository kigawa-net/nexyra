//! # nexyra-train
//!
//! 学習ループと分散学習。
//!
//! - [`TokenDataset`]: token 列を次トークン予測用の窓へ切り出し、決定的にシャッフルして
//!   バッチ化する。
//! - [`Trainer`]: AdamW による学習ループ。batch 次元は持たず、バッチ内の各サンプルを
//!   1 系列ずつ forward して損失を平均する。
//! - チェックポイント連携: [`Trainer::save`] / [`Trainer::load`]。
//!
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod dataset;
mod distributed;
mod trainer;

pub use dataset::{Batch, Sample, TokenDataset};
pub use distributed::{all_reduce_gradients, broadcast_checkpoint_bytes};
pub use nexyra_core::{Error, Result};
pub use nexyra_optimizer::LrSchedule;
pub use trainer::{EvalReport, TrainConfig, TrainReport, Trainer, ValidationConfig};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-train";

#[cfg(test)]
mod tests;
