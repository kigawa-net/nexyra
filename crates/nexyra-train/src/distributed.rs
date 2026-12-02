//! データ並列学習の勾配同期。
//!
//! 各ランクがローカルバッチで計算した勾配を 1 本のフラットなベクタに詰め、
//! [`all_reduce_sum`] で全ランクの和を取り、ランク数で割って平均にする。
//! パラメータの総要素数がワールドサイズで割り切れない場合は 0 でパディングする。

use nexyra_autograd::{Graph, NodeId};
use nexyra_collective::{all_reduce_sum, broadcast, RingLink};
use nexyra_core::{Error, Result};
use nexyra_tensor::Tensor;

/// チェックポイントのバイト列として許す上限（64 MiB）。
pub const MAX_CHECKPOINT_BYTES: usize = 64 * 1024 * 1024;

fn bytes_to_words(bytes: &[u8]) -> Vec<f32> {
    let mut padded = bytes.to_vec();
    while padded.len() % 4 != 0 {
        padded.push(0);
    }
    padded
        .chunks_exact(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect()
}

fn words_to_bytes(words: &[f32], len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for word in words {
        out.extend_from_slice(&word.to_bits().to_le_bytes());
    }
    out.truncate(len);
    out
}

/// rank 0 が持つチェックポイントのバイト列を、全ランクへブロードキャストする。
///
/// 共有ストレージが無い構成で、各ランクが自分のストアへ同じチェックポイントを
/// 書けるようにする。rank 0 以外は `bytes` に `None` を渡す。rank 0 が `None` を
/// 渡した場合は 0 バイトとして扱う（呼び出し側が失敗を別途処理する）。
/// `world == 0` / `rank >= world` / 64 MiB 超はエラー。
pub fn broadcast_checkpoint_bytes(
    link: &mut impl RingLink,
    rank: usize,
    world: usize,
    bytes: Option<Vec<u8>>,
) -> Result<Vec<u8>> {
    if world == 0 {
        return Err(Error::invalid_argument(
            "broadcast_checkpoint_bytes: world must be > 0",
        ));
    }
    if rank >= world {
        return Err(Error::invalid_argument(format!(
            "broadcast_checkpoint_bytes: rank {rank} is outside world {world}"
        )));
    }
    let payload = if rank == 0 {
        bytes.unwrap_or_default()
    } else {
        Vec::new()
    };
    if payload.len() > MAX_CHECKPOINT_BYTES {
        return Err(Error::invalid_argument(
            "broadcast_checkpoint_bytes: checkpoint is too large",
        ));
    }

    // 1 回目: バイト長（f32 で正確に表せる範囲に限る）。
    let mut meta = [payload.len() as f32];
    broadcast(link, rank, world, 0, &mut meta)?;
    let len_f = meta[0];
    if !len_f.is_finite() || len_f < 0.0 || len_f.fract() != 0.0 {
        return Err(Error::invalid_argument(
            "broadcast_checkpoint_bytes: invalid length",
        ));
    }
    let len = len_f as usize;
    if len > MAX_CHECKPOINT_BYTES {
        return Err(Error::invalid_argument(
            "broadcast_checkpoint_bytes: checkpoint is too large",
        ));
    }
    if len == 0 {
        return Ok(Vec::new());
    }

    // 2 回目: 4 バイトを f32 のビット列として運ぶ。
    let words_len = len.div_ceil(4);
    let mut words = vec![0.0f32; words_len];
    if rank == 0 {
        words = bytes_to_words(&payload);
    }
    broadcast(link, rank, world, 0, &mut words)?;
    Ok(words_to_bytes(&words, len))
}

/// `params` の勾配を全ランクで平均し、各ランクの `graph` に書き戻す。
///
/// - 勾配が無いパラメータは 0 として扱う。
/// - 勾配の要素数がパラメータと一致しない場合は `Error::Shape`。
/// - `world == 1` は平均（そのまま）で、`link` は使わない。
/// - `world == 0` / `rank >= world` は `Error::InvalidArgument`。
///
/// 呼び出し側は全ランクで同じ `params` と同じ順序を渡すこと。
pub fn all_reduce_gradients(
    graph: &mut Graph,
    params: &[NodeId],
    link: &mut impl RingLink,
    rank: usize,
    world: usize,
) -> Result<()> {
    if world == 0 {
        return Err(Error::invalid_argument(
            "all_reduce_gradients: world must be greater than 0",
        ));
    }
    if rank >= world {
        return Err(Error::invalid_argument(format!(
            "all_reduce_gradients: rank {rank} is outside world {world}"
        )));
    }

    let mut flat = Vec::new();
    for &param in params {
        let len = graph.value(param)?.numel();
        match graph.grad(param) {
            Some(grad) => {
                if grad.numel() != len {
                    return Err(Error::shape(format!(
                        "all_reduce_gradients: grad has {} elements, param has {len}",
                        grad.numel()
                    )));
                }
                flat.extend_from_slice(&grad.to_vec());
            }
            None => flat.extend(std::iter::repeat(0.0).take(len)),
        }
    }
    let original_len = flat.len();
    let padding = (world - original_len % world) % world;
    flat.extend(std::iter::repeat(0.0).take(padding));

    all_reduce_sum(link, rank, world, &mut flat)?;
    flat.truncate(original_len);

    let scale = 1.0 / world as f32;
    let mut offset = 0;
    for &param in params {
        let value = graph.value(param)?;
        let len = value.numel();
        let shape = value.shape().clone();
        let data: Vec<f32> = flat[offset..offset + len]
            .iter()
            .map(|v| v * scale)
            .collect();
        graph.set_grad(param, Some(Tensor::from_vec(shape, data)?))?;
        offset += len;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexyra_backend_cpu::CpuBackend;
    use nexyra_collective::FrameLink;
    use nexyra_protocol::Connection;
    use nexyra_tensor::Shape;
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    use crate::{LrSchedule, TokenDataset, TrainConfig, Trainer};
    use nexyra_lm::{LmConfig, TransformerLm};
    use nexyra_storage::{LocalStore, Store};
    use std::path::PathBuf;

    struct NoopLink;

    impl RingLink for NoopLink {
        fn send_next(&mut self, _chunk: &[f32]) -> Result<()> {
            Err(Error::Unsupported("noop link"))
        }

        fn recv_prev(&mut self) -> Result<Vec<f32>> {
            Err(Error::Unsupported("noop link"))
        }
    }

    fn pair() -> (Connection, Connection) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = thread::spawn(move || {
            Connection::connect(&addr.to_string(), Duration::from_secs(5)).unwrap()
        });
        let (stream, _) = listener.accept().unwrap();
        (client.join().unwrap(), Connection::new(stream).unwrap())
    }

    fn tensor(dims: &[usize], data: Vec<f32>) -> Tensor {
        Tensor::from_vec(Shape::new(dims.to_vec()).unwrap(), data).unwrap()
    }

    #[test]
    fn single_rank_averages_in_place_and_zeroes_missing_grads() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let x = graph.leaf(tensor(&[2], vec![1.0, 2.0]), true);
        let sq = graph.mul(&be, x, x).unwrap();
        let loss = graph.sum_all(&be, sq).unwrap();
        graph.backward(&be, loss).unwrap();
        all_reduce_gradients(&mut graph, &[x], &mut NoopLink, 0, 1).unwrap();
        assert_eq!(graph.grad(x).unwrap().to_vec(), vec![2.0, 4.0]);

        let y = graph.leaf(tensor(&[2], vec![5.0, 6.0]), true);
        all_reduce_gradients(&mut graph, &[y], &mut NoopLink, 0, 1).unwrap();
        assert_eq!(graph.grad(y).unwrap().to_vec(), vec![0.0, 0.0]);
    }

    #[test]
    fn two_ranks_average_gradients_over_tcp() {
        // rank0 の送信 → rank1 の受信 / rank1 の送信 → rank0 の受信
        let (out0, in1) = pair();
        let (out1, in0) = pair();

        let run = |rank: usize, out: Connection, inc: Connection, data: [f32; 2]| {
            thread::spawn(move || {
                let be = CpuBackend::new();
                let mut graph = Graph::new();
                let x = graph.leaf(tensor(&[2], data.to_vec()), true);
                let sq = graph.mul(&be, x, x).unwrap();
                let loss = graph.sum_all(&be, sq).unwrap();
                graph.backward(&be, loss).unwrap();
                let mut link = FrameLink::new(out, inc);
                all_reduce_gradients(&mut graph, &[x], &mut link, rank, 2).unwrap();
                graph.grad(x).unwrap().to_vec()
            })
        };
        let r0 = run(0, out0, in0, [1.0, 2.0]);
        let r1 = run(1, out1, in1, [3.0, 4.0]);
        let g0 = r0.join().unwrap();
        let g1 = r1.join().unwrap();
        // rank0 の勾配 [2,4] と rank1 の [6,8] の平均。
        assert_eq!(g0, vec![4.0, 6.0]);
        assert_eq!(g1, vec![4.0, 6.0]);
    }

    #[test]
    fn validation_errors() {
        let mut graph = Graph::new();
        let x = graph.leaf(tensor(&[1], vec![1.0]), true);
        assert!(all_reduce_gradients(&mut graph, &[x], &mut NoopLink, 0, 0).is_err());
        assert!(all_reduce_gradients(&mut graph, &[x], &mut NoopLink, 1, 1).is_err());
    }

    #[test]
    fn two_ranks_train_identical_models_over_tcp() {
        let (out0, in1) = pair();
        let (out1, in0) = pair();

        let run = |rank: usize, out: Connection, inc: Connection| {
            thread::spawn(move || {
                let be = CpuBackend::new();
                let mut graph = Graph::new();
                let cfg = LmConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    num_layers: 1,
                    num_heads: 2,
                    max_seq_len: 16,
                    rms_eps: 1e-5,
                    tie_embeddings: false,
                };
                let lm = TransformerLm::init(&mut graph, cfg, 7).unwrap();
                let fixed = graph.len();
                let tokens: Vec<u32> = (0..64).map(|i| ((i * 7 + rank) % 30) as u32).collect();
                let dataset = TokenDataset::from_tokens(tokens);
                let config = TrainConfig {
                    seq_len: 8,
                    batch_size: 2,
                    steps: 2,
                    learning_rate: 0.01,
                    seed: 1,
                    checkpoint_every: None,
                    schedule: LrSchedule::Constant,
                    max_grad_norm: None,
                };
                let mut trainer = Trainer::new(config).unwrap();
                let mut link = FrameLink::new(out, inc);
                let report = trainer
                    .run_distributed(&mut graph, &be, &lm, &dataset, fixed, &mut link, rank, 2)
                    .unwrap();
                let params: Vec<Vec<f32>> = lm
                    .params()
                    .iter()
                    .map(|&p| graph.value(p).unwrap().to_vec())
                    .collect();
                (report, params)
            })
        };
        let h0 = run(0, out0, in0);
        let h1 = run(1, out1, in1);
        let (r0, p0) = h0.join().unwrap();
        let (r1, p1) = h1.join().unwrap();
        assert_eq!(r0.steps, 2);
        assert_eq!(r1.steps, 2);
        assert!(r0.final_loss.is_finite());
        assert_eq!(p0.len(), p1.len());
        for (a, b) in p0.iter().zip(&p1) {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-6, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn distributed_evaluation_weights_by_tokens() {
        let (out0, in1) = pair();
        let (out1, in0) = pair();

        let run = |rank: usize, out: Connection, inc: Connection| {
            thread::spawn(move || {
                let be = CpuBackend::new();
                let mut graph = Graph::new();
                let cfg = LmConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    num_layers: 1,
                    num_heads: 2,
                    max_seq_len: 16,
                    rms_eps: 1e-5,
                    tie_embeddings: false,
                };
                let lm = TransformerLm::init(&mut graph, cfg, 7).unwrap();
                let fixed = graph.len();
                let tokens: Vec<u32> = (0..40).map(|i| ((i * 5 + rank) % 30) as u32).collect();
                let dataset = TokenDataset::from_tokens(tokens);
                let config = TrainConfig {
                    seq_len: 8,
                    batch_size: 2,
                    steps: 1,
                    learning_rate: 0.01,
                    seed: 1,
                    checkpoint_every: None,
                    schedule: LrSchedule::Constant,
                    max_grad_norm: None,
                };
                let mut trainer = Trainer::new(config).unwrap();
                let local = trainer
                    .evaluate_report(&mut graph, &be, &lm, &dataset, fixed)
                    .unwrap();
                let mut link = FrameLink::new(out, inc);
                let avg = trainer
                    .evaluate_distributed(&mut graph, &be, &lm, &dataset, fixed, &mut link, rank, 2)
                    .unwrap();
                (local, avg)
            })
        };
        let h0 = run(0, out0, in0);
        let h1 = run(1, out1, in1);
        let (l0, a0) = h0.join().unwrap();
        let (l1, a1) = h1.join().unwrap();
        let expected = (l0.loss * l0.tokens as f32 + l1.loss * l1.tokens as f32)
            / ((l0.tokens + l1.tokens) as f32);
        assert!((a0 - expected).abs() < 1e-5, "{a0} vs {expected}");
        assert!((a1 - expected).abs() < 1e-5, "{a1} vs {expected}");
    }

    #[test]
    fn distributed_checkpoint_is_written_by_all_ranks() {
        let (out0, in1) = pair();
        let (out1, in0) = pair();
        let base = std::env::temp_dir().join(format!("nexyra-dist-ckpt-{}", std::process::id()));
        let d0 = base.join("r0");
        let d1 = base.join("r1");
        std::fs::create_dir_all(&d0).unwrap();
        std::fs::create_dir_all(&d1).unwrap();

        let run = |rank: usize, out: Connection, inc: Connection, dir: PathBuf| {
            thread::spawn(move || {
                let be = CpuBackend::new();
                let mut graph = Graph::new();
                let cfg = LmConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    num_layers: 1,
                    num_heads: 2,
                    max_seq_len: 16,
                    rms_eps: 1e-5,
                    tie_embeddings: false,
                };
                let lm = TransformerLm::init(&mut graph, cfg, 7).unwrap();
                let fixed = graph.len();
                let tokens: Vec<u32> = (0..64).map(|i| ((i * 5 + rank) % 30) as u32).collect();
                let dataset = TokenDataset::from_tokens(tokens);
                let config = TrainConfig {
                    seq_len: 8,
                    batch_size: 2,
                    steps: 2,
                    learning_rate: 0.01,
                    seed: 1,
                    checkpoint_every: None,
                    schedule: LrSchedule::Constant,
                    max_grad_norm: None,
                };
                let mut trainer = Trainer::new(config).unwrap();
                let store = LocalStore::new(dir);
                let mut link = FrameLink::new(out, inc);
                let report = trainer
                    .run_distributed_with_checkpoint(
                        &mut graph,
                        &be,
                        &lm,
                        &dataset,
                        fixed,
                        &mut link,
                        rank,
                        2,
                        (&store, "dist.ckpt"),
                    )
                    .unwrap();
                let trained: Vec<Vec<f32>> = lm
                    .params()
                    .iter()
                    .map(|&p| graph.value(p).unwrap().to_vec())
                    .collect();
                let saved = store.get("dist.ckpt").unwrap().is_some();
                let reloaded: Vec<Vec<f32>> = {
                    let mut g2 = Graph::new();
                    let cfg2 = LmConfig {
                        vocab_size: 32,
                        hidden_size: 16,
                        num_layers: 1,
                        num_heads: 2,
                        max_seq_len: 16,
                        rms_eps: 1e-5,
                        tie_embeddings: false,
                    };
                    let lm2 = TransformerLm::init(&mut g2, cfg2, 7).unwrap();
                    Trainer::load(&mut g2, &lm2, &store, "dist.ckpt", true).unwrap();
                    lm2.params()
                        .iter()
                        .map(|&p| g2.value(p).unwrap().to_vec())
                        .collect()
                };
                (report, trained, saved, reloaded)
            })
        };
        let h0 = run(0, out0, in0, d0);
        let h1 = run(1, out1, in1, d1);
        let (r0, t0, s0, re0) = h0.join().unwrap();
        let (r1, t1, s1, re1) = h1.join().unwrap();
        assert_eq!(r0.steps, 2);
        assert_eq!(r1.steps, 2);
        assert!(s0, "rank 0 must write");
        assert!(s1, "rank 1 must write the broadcast checkpoint");
        assert_eq!(t0, re0, "checkpoint must round-trip rank 0 params");
        assert_eq!(t1, re1, "checkpoint must round-trip rank 1 params");
        assert_eq!(t0.len(), t1.len());
        for (a, b) in t0.iter().zip(&t1) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-6, "{x} vs {y}");
            }
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn three_ranks_train_identical_models_over_tcp() {
        let (out0, in1) = pair();
        let (out1, in2) = pair();
        let (out2, in0) = pair();

        let run = |rank: usize, out: Connection, inc: Connection| {
            thread::spawn(move || {
                let be = CpuBackend::new();
                let mut graph = Graph::new();
                let cfg = LmConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    num_layers: 1,
                    num_heads: 2,
                    max_seq_len: 16,
                    rms_eps: 1e-5,
                    tie_embeddings: false,
                };
                let lm = TransformerLm::init(&mut graph, cfg, 7).unwrap();
                let fixed = graph.len();
                let tokens: Vec<u32> = (0..64).map(|i| ((i * 7 + rank) % 30) as u32).collect();
                let dataset = TokenDataset::from_tokens(tokens);
                let config = TrainConfig {
                    seq_len: 8,
                    batch_size: 2,
                    steps: 2,
                    learning_rate: 0.01,
                    seed: 1,
                    checkpoint_every: None,
                    schedule: LrSchedule::Constant,
                    max_grad_norm: None,
                };
                let mut trainer = Trainer::new(config).unwrap();
                let mut link = FrameLink::new(out, inc);
                let report = trainer
                    .run_distributed(&mut graph, &be, &lm, &dataset, fixed, &mut link, rank, 3)
                    .unwrap();
                let params: Vec<Vec<f32>> = lm
                    .params()
                    .iter()
                    .map(|&p| graph.value(p).unwrap().to_vec())
                    .collect();
                (report, params)
            })
        };
        let h0 = run(0, out0, in0);
        let h1 = run(1, out1, in1);
        let h2 = run(2, out2, in2);
        let results = [h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap()];
        for (report, params) in &results {
            assert_eq!(report.steps, 2);
            assert!(report.final_loss.is_finite());
            assert_eq!(params.len(), results[0].1.len());
            for (a, b) in params.iter().zip(&results[0].1) {
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() < 1e-6, "{x} vs {y}");
                }
            }
        }
    }

    #[test]
    fn four_ranks_train_identical_models_over_tcp() {
        let (out0, in1) = pair();
        let (out1, in2) = pair();
        let (out2, in3) = pair();
        let (out3, in0) = pair();

        let run = |rank: usize, out: Connection, inc: Connection| {
            thread::spawn(move || {
                let be = CpuBackend::new();
                let mut graph = Graph::new();
                let cfg = LmConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    num_layers: 1,
                    num_heads: 2,
                    max_seq_len: 16,
                    rms_eps: 1e-5,
                    tie_embeddings: false,
                };
                let lm = TransformerLm::init(&mut graph, cfg, 7).unwrap();
                let fixed = graph.len();
                let tokens: Vec<u32> = (0..64).map(|i| ((i * 7 + rank) % 30) as u32).collect();
                let dataset = TokenDataset::from_tokens(tokens);
                let config = TrainConfig {
                    seq_len: 8,
                    batch_size: 2,
                    steps: 2,
                    learning_rate: 0.01,
                    seed: 1,
                    checkpoint_every: None,
                    schedule: LrSchedule::Constant,
                    max_grad_norm: None,
                };
                let mut trainer = Trainer::new(config).unwrap();
                let mut link = FrameLink::new(out, inc);
                let report = trainer
                    .run_distributed(&mut graph, &be, &lm, &dataset, fixed, &mut link, rank, 4)
                    .unwrap();
                let params: Vec<Vec<f32>> = lm
                    .params()
                    .iter()
                    .map(|&p| graph.value(p).unwrap().to_vec())
                    .collect();
                (report, params)
            })
        };
        let handles = [
            run(0, out0, in0),
            run(1, out1, in1),
            run(2, out2, in2),
            run(3, out3, in3),
        ];
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (report, params) in &results {
            assert_eq!(report.steps, 2);
            assert!(report.final_loss.is_finite());
            for (a, b) in params.iter().zip(&results[0].1) {
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() < 1e-6, "{x} vs {y}");
                }
            }
        }
    }

    #[test]
    fn distributed_resume_continues_from_rank_zero_checkpoint() {
        let (out0, in1) = pair();
        let (out1, in0) = pair();
        let base = std::env::temp_dir().join(format!("nexyra-dist-resume-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();

        let run = |rank: usize, out: Connection, inc: Connection, dir: PathBuf| {
            thread::spawn(move || {
                let be = CpuBackend::new();
                let cfg = LmConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    num_layers: 1,
                    num_heads: 2,
                    max_seq_len: 16,
                    rms_eps: 1e-5,
                    tie_embeddings: false,
                };
                let tokens: Vec<u32> = (0..64).map(|i| ((i * 5 + rank) % 30) as u32).collect();
                let dataset = TokenDataset::from_tokens(tokens);
                let store = LocalStore::new(dir);
                let mut link = FrameLink::new(out, inc);

                // 1 ステップ学習して rank 0 が保存する。
                let mut graph = Graph::new();
                let lm = TransformerLm::init(&mut graph, cfg.clone(), 7).unwrap();
                let fixed = graph.len();
                let config = TrainConfig {
                    seq_len: 8,
                    batch_size: 2,
                    steps: 1,
                    learning_rate: 0.02,
                    seed: 1,
                    checkpoint_every: None,
                    schedule: LrSchedule::Constant,
                    max_grad_norm: None,
                };
                let mut trainer = Trainer::new(config).unwrap();
                trainer
                    .run_distributed_with_checkpoint(
                        &mut graph,
                        &be,
                        &lm,
                        &dataset,
                        fixed,
                        &mut link,
                        rank,
                        2,
                        (&store, "resume.ckpt"),
                    )
                    .unwrap();

                // run_distributed_with_checkpoint が保存完了を全ランクで同期済み。
                let mut graph2 = Graph::new();
                let lm2 = TransformerLm::init(&mut graph2, cfg, 7).unwrap();
                let fixed2 = graph2.len();
                assert!(Trainer::load(&mut graph2, &lm2, &store, "resume.ckpt", true).unwrap());

                let config2 = TrainConfig {
                    seq_len: 8,
                    batch_size: 2,
                    steps: 1,
                    learning_rate: 0.02,
                    seed: 2,
                    checkpoint_every: None,
                    schedule: LrSchedule::Constant,
                    max_grad_norm: None,
                };
                let mut trainer2 = Trainer::new(config2).unwrap();
                let report = trainer2
                    .run_distributed(&mut graph2, &be, &lm2, &dataset, fixed2, &mut link, rank, 2)
                    .unwrap();
                let params: Vec<Vec<f32>> = lm2
                    .params()
                    .iter()
                    .map(|&p| graph2.value(p).unwrap().to_vec())
                    .collect();
                (report, params)
            })
        };
        let h0 = run(0, out0, in0, base.join("r0"));
        let h1 = run(1, out1, in1, base.join("r1"));
        let (r0, p0) = h0.join().unwrap();
        let (r1, p1) = h1.join().unwrap();
        assert_eq!(r0.steps, 1);
        assert_eq!(r1.steps, 1);
        assert!(r0.final_loss.is_finite());
        assert_eq!(p0.len(), p1.len());
        for (a, b) in p0.iter().zip(&p1) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-6, "{x} vs {y}");
            }
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn checkpoint_bytes_are_broadcast_over_tcp() {
        let (out0, in1) = pair();
        let (out1, in0) = pair();
        let payload: Vec<u8> = (0..1000).map(|i| (i * 37 % 251) as u8).collect();

        let run = |rank: usize, out: Connection, inc: Connection, bytes: Option<Vec<u8>>| {
            thread::spawn(move || {
                let mut link = FrameLink::new(out, inc);
                broadcast_checkpoint_bytes(&mut link, rank, 2, bytes).unwrap()
            })
        };
        let h0 = run(0, out0, in0, Some(payload.clone()));
        let h1 = run(1, out1, in1, None);
        assert_eq!(h0.join().unwrap(), payload);
        assert_eq!(h1.join().unwrap(), payload);
    }
}
