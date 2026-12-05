//! モデル規模のバッチ推論スループットを測る（手動実行）。
//!
//! 小さなランダム重みの Transformer を使い、`BatchRunner` のバッチサイズごとに
//! 生成トークン数と所要時間を測る。数値は環境依存なので通常のテストでは実行しない。
//!
//! ```text
//! cargo test --release -p nexyra-infer --test batch_bench -- --ignored --nocapture
//! ```

use std::time::{Duration, Instant};

use nexyra_autograd::Graph;
use nexyra_backend_cpu::CpuBackend;
use nexyra_infer::{BatchEvent, BatchRequest, BatchRunner, Sampler, SamplingConfig};
use nexyra_lm::{LmConfig, TransformerLm};

const VOCAB: usize = 1024;
const PROMPT_LEN: usize = 8;
const MAX_NEW: usize = 32;
const MEDIUM_MAX_NEW: usize = 16;
const REPEATS: usize = 3;

fn config() -> LmConfig {
    LmConfig {
        vocab_size: VOCAB,
        hidden_size: 128,
        num_layers: 4,
        num_heads: 8,
        max_seq_len: 128,
        rms_eps: 1e-5,
        tie_embeddings: false,
    }
}

fn medium_config() -> LmConfig {
    LmConfig {
        vocab_size: 2048,
        hidden_size: 256,
        num_layers: 6,
        num_heads: 8,
        max_seq_len: 128,
        rms_eps: 1e-5,
        tie_embeddings: false,
    }
}

fn greedy() -> Sampler {
    Sampler::new(SamplingConfig {
        temperature: 0.0,
        top_k: None,
        top_p: 1.0,
        seed: 0,
        repetition_penalty: 1.0,
    })
    .unwrap()
}

/// `batch` 本を 1 回走らせ、生成トークン数と所要時間を返す。
fn run_once(
    graph: &mut Graph,
    lm: &TransformerLm,
    be: &CpuBackend,
    batch: usize,
    max_new: usize,
) -> (usize, Duration) {
    let mut runner = BatchRunner::new(graph, lm, batch).unwrap();
    for i in 0..batch {
        let prompt: Vec<u32> = (0..PROMPT_LEN)
            .map(|j| ((i * 131 + j * 7 + 1) % VOCAB) as u32)
            .collect();
        runner
            .submit(BatchRequest::new(i as u64, prompt, greedy(), max_new))
            .unwrap();
    }

    let mut generated = 0;
    let start = Instant::now();
    while !runner.is_idle() {
        for event in runner.step(graph, be, lm).unwrap() {
            if matches!(event, BatchEvent::Token { .. }) {
                generated += 1;
            }
        }
    }
    (generated, start.elapsed())
}

fn bench(name: &str, graph: &mut Graph, lm: &TransformerLm, be: &CpuBackend, max_new: usize) {
    // 最初の 1 回はキャッシュやアロケータを温めるため捨てる。
    let _ = run_once(graph, lm, be, 1, max_new);

    println!("# {name}");
    println!("batch\ttokens\ttime_ms\ttokens_per_sec");
    for batch in [1, 2, 4, 8] {
        let mut best = Duration::MAX;
        let mut tokens = 0;
        for _ in 0..REPEATS {
            let (n, elapsed) = run_once(graph, lm, be, batch, max_new);
            tokens = n;
            if elapsed < best {
                best = elapsed;
            }
        }
        let secs = best.as_secs_f64();
        println!(
            "{batch}\t{tokens}\t{:.1}\t{:.1}",
            secs * 1000.0,
            tokens as f64 / secs
        );
        assert_eq!(tokens, batch * max_new);
    }
}

#[test]
#[ignore = "manual throughput benchmark"]
fn batch_throughput() {
    let mut graph = Graph::new();
    let lm = TransformerLm::init(&mut graph, config(), 7).unwrap();
    let be = CpuBackend::new();
    bench(
        "small (hidden 128, 4 layers)",
        &mut graph,
        &lm,
        &be,
        MAX_NEW,
    );

    let mut graph = Graph::new();
    let lm = TransformerLm::init(&mut graph, medium_config(), 7).unwrap();
    bench(
        "medium (hidden 256, 6 layers)",
        &mut graph,
        &lm,
        &be,
        MEDIUM_MAX_NEW,
    );
}
