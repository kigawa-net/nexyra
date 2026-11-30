//! 小さなコーパスで BPE を学習し、Transformer LM を学習してテキストを生成する例。
//!
//! 実行: `cargo run -p nexyra-cli --example tiny_lm`
//!
//! 学習時間を抑えるため、モデルは hidden 32・2 層・4 ヘッドの tiny 構成。
//! 生成品質ではなく、Tokenizer → LM → 学習 → チェックポイント → 生成の
//! 一連の流れが動くことを確認する。

use nexyra_autograd::Graph;
use nexyra_backend_cpu::CpuBackend;
use nexyra_infer::{GenerateConfig, Generator, Sampler, SamplingConfig};
use nexyra_lm::{LmConfig, TransformerLm};
use nexyra_storage::LocalStore;
use nexyra_tokenizer::BpeTokenizer;
use nexyra_train::{TokenDataset, TrainConfig, Trainer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let corpus = "nexyra learns to predict the next token. ".repeat(200);

    let tokenizer = BpeTokenizer::train(&corpus, 320)?;
    println!(
        "tokenizer: vocab={} merges={}",
        tokenizer.vocab_size(),
        tokenizer.num_merges()
    );

    let backend = CpuBackend::new();
    let mut graph = Graph::new();
    let config = LmConfig {
        vocab_size: tokenizer.vocab_size(),
        hidden_size: 32,
        num_layers: 2,
        num_heads: 4,
        max_seq_len: 32,
        rms_eps: 1e-5,
        tie_embeddings: false,
    };
    let lm = TransformerLm::init(&mut graph, config, 7)?;
    // モデル初期化直後のノード数がパラメータ葉の数。学習のたびにここまで巻き戻す。
    let fixed_len = graph.len();
    println!("model: {} parameters", lm.params().len());

    let dataset = TokenDataset::from_text(&tokenizer, &corpus)?;
    let train_config = TrainConfig {
        seq_len: 16,
        batch_size: 2,
        steps: 150,
        learning_rate: 0.02,
        seed: 42,
        checkpoint_every: None,
    };
    let mut trainer = Trainer::new(train_config)?;
    let report = trainer.run(&mut graph, &backend, &lm, &dataset, fixed_len)?;
    println!(
        "loss: {:.4} -> {:.4} ({} steps)",
        report.initial_loss, report.final_loss, report.steps
    );

    let store = LocalStore::new(std::env::temp_dir().join("nexyra-tiny-lm"));
    trainer.save(&graph, &lm, &store, "tiny-lm.ckpt")?;
    println!("checkpoint saved");

    let mut generator = Generator::new(&graph);
    let mut sampler = Sampler::new(SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    })?;
    let prompt: Vec<usize> = tokenizer
        .encode("nexyra ")?
        .into_iter()
        .map(|id| id as usize)
        .collect();
    let generated = generator.generate(
        &mut graph,
        &backend,
        &lm,
        &prompt,
        &mut sampler,
        &GenerateConfig::new(16),
    )?;
    let ids: Vec<u32> = generated.iter().map(|&id| id as u32).collect();
    println!("generated: {}", tokenizer.decode(&ids)?);

    Ok(())
}
