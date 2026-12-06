//! 量子化（INT8 / INT4）のデコード 1 ステップを測る（手動）。
//!
//! `CpuBackend`（AVX2 の `dot`）で `forward_step_with` を回し、系列長 `LEN` まで
//! 埋めた状態の 1 ステップを繰り返して最小値を採る。
//!
//! ```text
//! cargo test --release -p nexyra-infer --test quant_decode_bench -- --ignored --nocapture
//! ```

use std::time::Instant;

use nexyra_autograd::Graph;
use nexyra_backend_cpu::CpuBackend;
use nexyra_lm::{LmConfig, TransformerLm};

/// 系列長。
const LEN: usize = 100;
/// 計測のリピート数（最小値を採る）。
const REPS: usize = 64;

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

#[test]
#[ignore = "manual decode step benchmark of the quantized path"]
fn quant_decode_step() {
    println!("model\tmode\tus\ttokens_per_sec");
    for (name, cfg) in configs() {
        let vocab = cfg.vocab_size;
        for i4 in [false, true] {
            let mut g = Graph::new();
            let lm = TransformerLm::init(&mut g, cfg.clone(), 7).expect("init");
            let model = if i4 {
                lm.quantize_i4(&g).expect("quantize i4")
            } else {
                lm.quantize(&g).expect("quantize i8")
            };
            let be = CpuBackend::new();
            let mut cache = model.new_cache();
            for pos in 0..LEN {
                let tok = ((pos * 7 + 1) % vocab) as u32;
                model
                    .forward_step_with(&[tok], &mut cache, &be)
                    .expect("fill");
            }
            let mut best = f64::MAX;
            for i in 0..REPS {
                let tok = ((i * 13 + 5) % vocab) as u32;
                let start = Instant::now();
                let logits = model
                    .forward_step_with(&[tok], &mut cache, &be)
                    .expect("step");
                best = best.min(start.elapsed().as_secs_f64() * 1e6);
                std::hint::black_box(logits);
            }
            let mode = if i4 { "i4" } else { "i8" };
            println!("{name}\t{mode}\t{best:.1}\t{:.0}", 1e6 / best);
        }
    }
}
