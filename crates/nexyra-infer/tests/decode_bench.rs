//! デコード 1 ステップの時間を測る（手動実行）。
//!
//! 系列長 `len` まで埋めた状態の 1 ステップを繰り返し計り、最小値を採る。
//! 最小値は他のプロセスの負荷に強く、実装の比較に使える。cache の clone
//! （系列長に比例するコピー）はしない。
//!
//! ```text
//! cargo test --release -p nexyra-infer --test decode_bench -- --ignored --nocapture
//! ```

use std::time::Instant;

use nexyra_autograd::Graph;
use nexyra_backend_cpu::CpuBackend;
use nexyra_lm::{LmConfig, TransformerLm};

/// 系列長。長いほど Attention の割合が増える。
const LEN: usize = 100;

fn configs() -> Vec<(&'static str, LmConfig)> {
    vec![
        (
            "small",
            LmConfig {
                vocab_size: 1024,
                hidden_size: 128,
                num_layers: 4,
                num_heads: 8,
                max_seq_len: 256,
                rms_eps: 1e-5,
                tie_embeddings: false,
            },
        ),
        (
            "medium",
            LmConfig {
                vocab_size: 2048,
                hidden_size: 256,
                num_layers: 6,
                num_heads: 8,
                max_seq_len: 256,
                rms_eps: 1e-5,
                tie_embeddings: false,
            },
        ),
    ]
}

/// 系列長 `len` まで埋めた状態の 1 ステップの最小時間（µs）。
fn decode_us(
    g: &mut Graph,
    lm: &TransformerLm,
    be: &CpuBackend,
    vocab: usize,
    batch: usize,
    len: usize,
) -> f64 {
    let fixed = g.len();
    let mut cache = lm.new_batch_cache(batch);
    for pos in 0..len {
        let tokens: Vec<u32> = (0..batch)
            .map(|i| ((i * 31 + pos * 7 + 1) % vocab) as u32)
            .collect();
        lm.forward_step_batch(g, be, &tokens, &mut cache).unwrap();
        g.truncate(fixed);
    }
    let tokens: Vec<u32> = (0..batch).map(|i| ((i * 13 + 5) % vocab) as u32).collect();
    let mut best = f64::MAX;
    for _ in 0..64 {
        let start = Instant::now();
        lm.forward_step_batch(g, be, &tokens, &mut cache).unwrap();
        best = best.min(start.elapsed().as_secs_f64() * 1e6);
        g.truncate(fixed);
    }
    best
}

#[test]
#[ignore = "manual decode step benchmark"]
fn decode_step() {
    println!("model\tbatch\tus\ttokens_per_sec\tratio_vs_batch1");
    for (name, cfg) in configs() {
        let vocab = cfg.vocab_size;
        let mut g = Graph::new();
        let lm = TransformerLm::init(&mut g, cfg, 7).unwrap();
        let be = CpuBackend::new();
        let mut base = 0.0;
        for batch in [1usize, 8] {
            let us = decode_us(&mut g, &lm, &be, vocab, batch, LEN);
            if batch == 1 {
                base = us;
            }
            println!(
                "{name}\t{batch}\t{us:.1}\t{:.0}\t{:.2}x",
                batch as f64 * 1e6 / us,
                batch as f64 * base / us
            );
        }
    }
}
