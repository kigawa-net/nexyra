//! # nexyra-cli
//!
//! `nexyra` コマンドの実装。`main` は [`run`] を呼ぶだけの薄い入口で、
//! 学習は [`run_train`]、生成は [`run_generate`]、GPU 検出は [`run_gpus`]、
//! API 配信は [`run_serve`] / [`start_server`] としてライブラリから直接呼べる。
//!
//! ## モデルディレクトリ
//!
//! `train` は出力先に次の 3 ファイルを書く。
//!
//! | ファイル | 内容 |
//! |---|---|
//! | `config` | [`LmConfig`](nexyra_lm::LmConfig)。形式は [`config`] モジュール参照 |
//! | `tokenizer.bpe` | `BpeTokenizer::save` の出力 |
//! | `model.ckpt` | `Trainer::save`（`LocalStore` 経由）の全パラメータ |
//! | `model.best.ckpt` | `--save-best` 時のみ。検証損失が最良だった時点の重み |
//!
//! `generate` は同じ 3 ファイルを読む。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod args;
pub mod config;
pub mod error;
pub mod serve;

mod backend;

use std::io::Write;
use std::path::{Path, PathBuf};

use nexyra_autograd::Graph;
use nexyra_backend_cpu::CpuBackend;
use nexyra_backend_vulkan::VulkanBackend;
use nexyra_compute::{Backend, Device, QuantizedMatmul};
use nexyra_core::Error;
use nexyra_infer::{CachedGenerator, GenerateConfig, Sampler, SamplingConfig};
use nexyra_lm::{LmConfig, TransformerLm};
use nexyra_storage::LocalStore;
use nexyra_tokenizer::BpeTokenizer;
use nexyra_train::{LrSchedule, TokenDataset, TrainConfig, Trainer, ValidationConfig};

pub use args::{
    parse_args, Command, GenerateArgs, InferenceBackend, QuantizedMode, ScheduleKind, ServeArgs,
    TrainArgs, USAGE,
};
pub use error::{CliError, EXIT_RUNTIME, EXIT_USAGE};
pub use serve::{run_serve, start_server, start_server_with, InferenceOptions, ServeDefaults};
/// クレート名。
pub const CRATE_NAME: &str = "nexyra-cli";
/// モデルディレクトリ内の設定ファイル名。
pub const CONFIG_FILE: &str = "config";
/// モデルディレクトリ内のトークナイザファイル名。
pub const TOKENIZER_FILE: &str = "tokenizer.bpe";
/// モデルディレクトリ内の重みファイル名。
pub const CHECKPOINT_FILE: &str = "model.ckpt";
/// `--save-best` が書くベスト重みのファイル名。
pub const BEST_CHECKPOINT_FILE: &str = "model.best.ckpt";

/// [`run_train`] の結果。
#[derive(Debug, Clone, PartialEq)]
pub struct TrainSummary {
    /// 実際の語彙サイズ（目標より小さくなることがある）。
    pub vocab_size: usize,
    /// パラメータの総要素数。
    pub num_parameters: usize,
    /// 最初のステップの loss。
    pub initial_loss: f32,
    /// 最後のステップの loss。
    pub final_loss: f32,
    /// 保存先ディレクトリ。
    pub out_dir: PathBuf,
    /// 全ステップの loss。
    pub losses: Vec<f32>,
    /// 既存の checkpoint から再開したか。
    pub resumed: bool,
    /// `(ステップ, 検証損失)`。`--val-corpus` が無ければ空。
    pub val_losses: Vec<(usize, f32)>,
    /// 検証損失が最小だった `(ステップ, 値)`（同値なら最初）。検証なしは `None`。
    pub best_val: Option<(usize, f32)>,
    /// `model.best.ckpt` を書いたか。
    pub saved_best: bool,
}

/// [`run_generate`] の結果。
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateOutput {
    /// プロンプトを含む全トークン列。
    pub tokens: Vec<u32>,
    /// プロンプト部分のトークン数。
    pub prompt_len: usize,
    /// `tokens` をデコードしたテキスト。
    pub text: String,
}

/// 検出した GPU 1 台。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedGpu {
    /// 検出したバックエンド（`vulkan` / `levelzero` / `hip`）。
    pub backend: &'static str,
    /// デバイス名。
    pub name: String,
    /// VRAM（バイト）。取得できなければ 0。
    pub vram_bytes: u64,
}

fn io_err(what: &str, path: &Path, e: &std::io::Error) -> Error {
    Error::io(format!("failed to {what} {}: {e}", path.display()))
}

/// コーパスから BPE とモデルを学習し、`args.out` に保存する。
///
/// 進捗表示は行わない（表示付きは [`run_train_logged`]）。
///
/// # Errors
///
/// [`run_train_logged`] と同じ。
pub fn run_train(args: &TrainArgs) -> Result<TrainSummary, CliError> {
    run_train_logged(args, &mut std::io::sink(), &mut std::io::sink())
}

fn lr_schedule(args: &TrainArgs) -> LrSchedule {
    match args.schedule {
        ScheduleKind::Constant => LrSchedule::Constant,
        ScheduleKind::Cosine => LrSchedule::Cosine {
            warmup_steps: args.warmup,
            min_lr: args.min_lr,
        },
    }
}

/// [`run_train`] に加え、開始時の設定 1 行を `out` に、`--resume` で checkpoint が
/// 無かった旨を `err` に書く。
///
/// `args.resume` かつ `<out>/model.ckpt` があるときは、`<out>/config` と
/// `<out>/tokenizer.bpe` を読んでモデルを作り、`Trainer::load` で重みを読み込んでから
/// 続きを学習する（AdamW の状態とスケジュールは 0 ステップ目から。`--hidden` などの
/// モデル形状の引数は無視され、保存済み config が優先される）。config と tokenizer の
/// 語彙サイズの不一致、checkpoint のパラメータ名・形状の不一致、`seq_len` が
/// `max_seq_len` を超える場合は、学習を始めずにエラーにする。checkpoint が無ければ
/// 新規学習として続行する。
///
/// # Errors
///
/// コーパスの読み込み・保存の I/O 失敗は `Error::Io`、再開時の不一致は
/// `Error::InvalidArgument`、学習の失敗は各クレートのエラー（いずれも
/// [`CliError::Runtime`]）。
pub fn run_train_logged(
    args: &TrainArgs,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<TrainSummary, CliError> {
    let log_err = |e: std::io::Error| CliError::Runtime(Error::io(format!("log: {e}")));
    let corpus = std::fs::read_to_string(&args.corpus)
        .map_err(|e| io_err("read corpus", &args.corpus, &e))?;

    let val_text = match &args.val_corpus {
        Some(p) => Some(std::fs::read_to_string(p).map_err(|e| io_err("read val corpus", p, &e))?),
        None => None,
    };

    let resuming = args.resume && args.out.join(CHECKPOINT_FILE).is_file();
    if args.resume && !resuming {
        writeln!(
            err,
            "nexyra: --resume: no {CHECKPOINT_FILE} in {}; starting fresh training",
            args.out.display()
        )
        .map_err(log_err)?;
    }

    let (tokenizer, config) = if resuming {
        let config_path = args.out.join(CONFIG_FILE);
        let text =
            std::fs::read_to_string(&config_path).map_err(|e| io_err("read", &config_path, &e))?;
        let config = config::config_from_text(&text)?;
        let tokenizer = BpeTokenizer::load(args.out.join(TOKENIZER_FILE))?;
        if tokenizer.vocab_size() != config.vocab_size {
            return Err(Error::invalid_argument(format!(
                "cannot resume: tokenizer vocab {} does not match config vocab_size {}",
                tokenizer.vocab_size(),
                config.vocab_size
            ))
            .into());
        }
        if args.seq_len > config.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "cannot resume: --seq-len {} exceeds saved max_seq_len {}",
                args.seq_len, config.max_seq_len
            ))
            .into());
        }
        (tokenizer, config)
    } else {
        let tokenizer = BpeTokenizer::train(&corpus, args.vocab)?;
        let config = LmConfig {
            vocab_size: tokenizer.vocab_size(),
            hidden_size: args.hidden,
            num_layers: args.layers,
            num_heads: args.heads,
            max_seq_len: args.seq_len,
            rms_eps: 1e-5,
            tie_embeddings: false,
        };
        (tokenizer, config)
    };

    let mut graph = Graph::new();
    let lm = TransformerLm::init(&mut graph, config.clone(), args.seed)?;
    let fixed_len = graph.len();
    if resuming {
        Trainer::load(
            &mut graph,
            &lm,
            &LocalStore::new(&args.out),
            CHECKPOINT_FILE,
            true,
        )
        .map_err(|e| {
            Error::invalid_argument(format!(
                "cannot resume from {}: checkpoint does not match config/tokenizer: {e}",
                args.out.join(CHECKPOINT_FILE).display()
            ))
        })?;
    }
    let mut num_parameters = 0;
    for (_, id) in lm.named_params(&graph) {
        num_parameters += graph.value(id)?.numel();
    }

    writeln!(
        out,
        "train: schedule={} lr={} warmup={} min_lr={} max_grad_norm={} dropout={} resume={}",
        args.schedule.name(),
        args.lr,
        args.warmup,
        args.min_lr,
        args.max_grad_norm
            .map_or_else(|| "off".to_string(), |g| g.to_string()),
        args.dropout,
        if resuming { "yes" } else { "no" }
    )
    .map_err(log_err)?;

    let dataset = TokenDataset::from_text(&tokenizer, &corpus)?;
    let mut trainer = Trainer::new(TrainConfig {
        seq_len: args.seq_len,
        batch_size: args.batch,
        steps: args.steps,
        learning_rate: args.lr,
        seed: args.seed,
        checkpoint_every: None,
        schedule: lr_schedule(args),
        max_grad_norm: args.max_grad_norm,
    })?
    .with_dropout(args.dropout)?;
    let val_dataset = match &val_text {
        Some(t) => Some(TokenDataset::from_text(&tokenizer, t)?),
        None => None,
    };
    let validation = (args.val_every > 0).then_some(ValidationConfig {
        every: args.val_every,
    });
    // on_eval から保存するため、trainer 本体とは別に保存用のコピーを持つ。
    let saver = trainer.clone();
    let mut best_val: Option<(usize, f32)> = None;
    let mut saved_best = false;
    let backend = backend::select_backend(args.backend.as_deref());
    writeln!(out, "backend: {}", backend.name()).map_err(log_err)?;
    let report = trainer.run_with_validation(
        &mut graph,
        &backend,
        &lm,
        &dataset,
        val_dataset.as_ref(),
        fixed_len,
        validation.as_ref(),
        |step, g, loss| {
            // strictly less のときだけ更新する（初回は常に更新）。
            if best_val.map_or(true, |(_, b)| loss < b) {
                best_val = Some((step, loss));
                if args.save_best {
                    std::fs::create_dir_all(&args.out)
                        .map_err(|e| io_err("create", &args.out, &e))?;
                    saver.save(g, &lm, &LocalStore::new(&args.out), BEST_CHECKPOINT_FILE)?;
                    saved_best = true;
                }
            }
            Ok(())
        },
    )?;

    std::fs::create_dir_all(&args.out).map_err(|e| io_err("create", &args.out, &e))?;
    let config_path = args.out.join(CONFIG_FILE);
    std::fs::write(&config_path, config::config_to_text(&config))
        .map_err(|e| io_err("write", &config_path, &e))?;
    tokenizer.save(args.out.join(TOKENIZER_FILE))?;
    trainer.save(&graph, &lm, &LocalStore::new(&args.out), CHECKPOINT_FILE)?;

    Ok(TrainSummary {
        vocab_size: tokenizer.vocab_size(),
        num_parameters,
        initial_loss: report.initial_loss,
        final_loss: report.final_loss,
        out_dir: args.out.clone(),
        losses: report.losses,
        resumed: resuming,
        val_losses: report.val_losses,
        best_val,
        saved_best,
    })
}

/// [`load_model`] が返すモデル一式。
pub(crate) struct LoadedModel {
    pub(crate) graph: Graph,
    pub(crate) lm: TransformerLm,
    pub(crate) tokenizer: BpeTokenizer,
    pub(crate) num_parameters: usize,
}

/// モデルディレクトリの config / tokenizer / checkpoint を読み込む。
pub(crate) fn load_model(dir: &Path) -> Result<LoadedModel, Error> {
    let config_path = dir.join(CONFIG_FILE);
    let config_text =
        std::fs::read_to_string(&config_path).map_err(|e| io_err("read", &config_path, &e))?;
    let config = config::config_from_text(&config_text)?;
    let tokenizer = BpeTokenizer::load(dir.join(TOKENIZER_FILE))?;
    if tokenizer.vocab_size() != config.vocab_size {
        return Err(Error::invalid_argument(format!(
            "tokenizer vocab {} does not match config vocab_size {}",
            tokenizer.vocab_size(),
            config.vocab_size
        )));
    }

    let mut graph = Graph::new();
    // 初期値は直後の load で全パラメータが置き換わるので seed は何でもよい。
    let lm = TransformerLm::init(&mut graph, config, 0)?;
    Trainer::load(
        &mut graph,
        &lm,
        &LocalStore::new(dir),
        CHECKPOINT_FILE,
        true,
    )?;
    let mut num_parameters = 0;
    for (_, id) in lm.named_params(&graph) {
        num_parameters += graph.value(id)?.numel();
    }
    Ok(LoadedModel {
        graph,
        lm,
        tokenizer,
        num_parameters,
    })
}

/// `InferenceBackend` から作る実行先。
///
/// `f32` の [`Backend`] と量子化の [`QuantizedMatmul`] の両方を同じ実体で満たす。
/// Vulkan は未対応演算を CPU にフォールバックする。
pub(crate) enum SelectedBackend {
    Cpu(CpuBackend),
    Vulkan(Box<VulkanBackend>),
}

impl SelectedBackend {
    pub(crate) fn new(kind: InferenceBackend) -> Result<Self, Error> {
        Ok(match kind {
            InferenceBackend::Cpu => Self::Cpu(CpuBackend::new()),
            InferenceBackend::Vulkan => Self::Vulkan(Box::new(VulkanBackend::new()?)),
        })
    }
}

impl Backend for SelectedBackend {
    fn device(&self) -> Device {
        match self {
            Self::Cpu(be) => be.device(),
            Self::Vulkan(be) => be.device(),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Cpu(be) => be.name(),
            Self::Vulkan(be) => be.name(),
        }
    }

    fn vram_bytes(&self) -> Option<u64> {
        match self {
            Self::Cpu(be) => be.vram_bytes(),
            Self::Vulkan(be) => <VulkanBackend as Backend>::vram_bytes(be.as_ref()),
        }
    }

    fn synchronize(&self) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.synchronize(),
            Self::Vulkan(be) => be.synchronize(),
        }
    }

    fn add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.add(a, b, out),
            Self::Vulkan(be) => <VulkanBackend as Backend>::add(be.as_ref(), a, b, out),
        }
    }

    fn sub(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.sub(a, b, out),
            Self::Vulkan(be) => be.sub(a, b, out),
        }
    }

    fn mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.mul(a, b, out),
            Self::Vulkan(be) => be.mul(a, b, out),
        }
    }

    fn div(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.div(a, b, out),
            Self::Vulkan(be) => be.div(a, b, out),
        }
    }

    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.matmul(a, b, out, m, k, n),
            Self::Vulkan(be) => <VulkanBackend as Backend>::matmul(be.as_ref(), a, b, out, m, k, n),
        }
    }

    fn transpose(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.transpose(a, out, rows, cols),
            Self::Vulkan(be) => be.transpose(a, out, rows, cols),
        }
    }

    fn sum(&self, a: &[f32]) -> Result<f32, Error> {
        match self {
            Self::Cpu(be) => be.sum(a),
            Self::Vulkan(be) => be.sum(a),
        }
    }

    fn mean(&self, a: &[f32]) -> Result<f32, Error> {
        match self {
            Self::Cpu(be) => be.mean(a),
            Self::Vulkan(be) => be.mean(a),
        }
    }

    fn max(&self, a: &[f32]) -> Result<f32, Error> {
        match self {
            Self::Cpu(be) => be.max(a),
            Self::Vulkan(be) => be.max(a),
        }
    }

    fn relu(&self, a: &[f32], out: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.relu(a, out),
            Self::Vulkan(be) => be.relu(a, out),
        }
    }

    fn silu(&self, a: &[f32], out: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.silu(a, out),
            Self::Vulkan(be) => be.silu(a, out),
        }
    }

    fn gelu(&self, a: &[f32], out: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.gelu(a, out),
            Self::Vulkan(be) => be.gelu(a, out),
        }
    }

    fn softmax(&self, a: &[f32], out: &mut [f32], rows: usize, cols: usize) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.softmax(a, out, rows, cols),
            Self::Vulkan(be) => {
                <VulkanBackend as Backend>::softmax(be.as_ref(), a, out, rows, cols)
            }
        }
    }

    fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.rms_norm(x, weight, out, rows, cols, eps),
            Self::Vulkan(be) => {
                <VulkanBackend as Backend>::rms_norm(be.as_ref(), x, weight, out, rows, cols, eps)
            }
        }
    }

    fn layer_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), Error> {
        match self {
            Self::Cpu(be) => be.layer_norm(x, weight, bias, out, rows, cols, eps),
            Self::Vulkan(be) => be.layer_norm(x, weight, bias, out, rows, cols, eps),
        }
    }
}

impl QuantizedMatmul for SelectedBackend {
    fn matmul_i8(
        &self,
        x: &[i8],
        w: &[i8],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<i32>, Error> {
        match self {
            Self::Cpu(be) => be.matmul_i8(x, w, m, k, n),
            Self::Vulkan(be) => {
                <VulkanBackend as QuantizedMatmul>::matmul_i8(be.as_ref(), x, w, m, k, n)
            }
        }
    }

    fn matmul_i4_packed(
        &self,
        x: &[i8],
        w: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<i32>, Error> {
        match self {
            Self::Cpu(be) => be.matmul_i4_packed(x, w, m, k, n),
            Self::Vulkan(be) => {
                <VulkanBackend as QuantizedMatmul>::matmul_i4_packed(be.as_ref(), x, w, m, k, n)
            }
        }
    }
}

/// `args.model` のモデルを読み込み、プロンプトの続きを生成する。
///
/// `temperature == 0` のときは greedy。
///
/// # Errors
///
/// ファイルの欠落・破損、config とトークナイザの語彙サイズ不一致、
/// 空プロンプトや `max_seq_len` 超過などは [`CliError::Runtime`]。
pub fn run_generate(args: &GenerateArgs) -> Result<GenerateOutput, CliError> {
    let LoadedModel {
        mut graph,
        lm,
        tokenizer,
        ..
    } = load_model(&args.model)?;

    let mut sampler = Sampler::new(SamplingConfig {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        seed: args.seed,
        repetition_penalty: 1.0,
    })?;
    let prompt = tokenizer.encode(&args.prompt)?;
    let backend = SelectedBackend::new(args.backend)?;
    let tokens = match args.quantized {
        Some(mode) => generate_quantized(
            &graph,
            &lm,
            &prompt,
            &mut sampler,
            args.max_new,
            mode,
            &backend,
        )?,
        None => generate_f32(
            &mut graph,
            &lm,
            &prompt,
            &mut sampler,
            args.max_new,
            &backend,
        )?,
    };
    let text = tokenizer.decode(&tokens)?;
    Ok(GenerateOutput {
        tokens,
        prompt_len: prompt.len(),
        text,
    })
}

/// 通常の `f32` 推論で自己回帰生成する。
fn generate_f32<B: Backend>(
    graph: &mut Graph,
    lm: &TransformerLm,
    prompt: &[u32],
    sampler: &mut Sampler,
    max_new: usize,
    be: &B,
) -> Result<Vec<u32>, Error> {
    let mut generator = CachedGenerator::new(graph, lm);
    generator.generate(
        graph,
        be,
        lm,
        prompt,
        sampler,
        &GenerateConfig::new(max_new),
    )
}

/// 量子化した重みで自己回帰生成する。
///
/// 最初のプロンプトだけまとめて計算し、以降は KV cache に 1 トークンずつ追記する。
/// `max_seq_len` に達したら打ち切る。系列長・語彙の検査は通常の生成と同じ。
fn generate_quantized(
    graph: &Graph,
    lm: &TransformerLm,
    prompt: &[u32],
    sampler: &mut Sampler,
    max_new: usize,
    mode: QuantizedMode,
    backend: &dyn QuantizedMatmul,
) -> Result<Vec<u32>, Error> {
    let model = match mode {
        QuantizedMode::I8 => lm.quantize(graph)?,
        QuantizedMode::I4 => lm.quantize_i4(graph)?,
    };
    generate_quantized_tokens(&model, backend, prompt, sampler, max_new, |_| Ok(()))
}

/// 量子化モデルで自己回帰生成し、生成のたびに `on_token` を呼ぶ。
///
/// 最初のプロンプトだけまとめて計算し、以降は KV cache に 1 トークンずつ追記する。
/// `max_seq_len` に達したら打ち切る。系列長・語彙の検査は通常の生成と同じ。
/// `on_token` がエラーを返した時点で生成を止め、そのエラーを返す。
pub(crate) fn generate_quantized_tokens(
    model: &nexyra_lm::QuantizedTransformerLm,
    exec: &dyn QuantizedMatmul,
    prompt: &[u32],
    sampler: &mut Sampler,
    max_new: usize,
    mut on_token: impl FnMut(u32) -> Result<(), Error>,
) -> Result<Vec<u32>, Error> {
    if max_new == 0 {
        return Err(Error::invalid_argument(
            "generate: max_new must be non-zero",
        ));
    }
    let cfg = model.config();
    if prompt.is_empty() || prompt.len() > cfg.max_seq_len {
        return Err(Error::invalid_argument(format!(
            "generate: prompt length {} must be in 1..={}",
            prompt.len(),
            cfg.max_seq_len
        )));
    }
    if let Some(&t) = prompt.iter().find(|&&t| t as usize >= cfg.vocab_size) {
        return Err(Error::invalid_argument(format!(
            "generate: prompt token {t} >= vocab_size {}",
            cfg.vocab_size
        )));
    }
    let vocab = cfg.vocab_size;
    let mut cache = model.new_cache();
    let mut logits = model.forward_step_with(prompt, &mut cache, exec)?;
    let mut tokens = prompt.to_vec();
    sampler.observe(&tokens);
    for step in 0..max_new {
        if tokens.len() >= cfg.max_seq_len {
            break;
        }
        let rows = logits.len() / vocab;
        if rows == 0 || logits.len() % vocab != 0 {
            return Err(Error::invalid_argument(
                "logits shape does not match [seq, vocab]",
            ));
        }
        let start = (rows - 1) * vocab;
        let last = logits
            .get(start..start + vocab)
            .ok_or_else(|| Error::invalid_argument("logits shape does not match [seq, vocab]"))?;
        let next = sampler.sample(last)?;
        tokens.push(next);
        on_token(next)?;
        if step + 1 == max_new || tokens.len() >= cfg.max_seq_len {
            break;
        }
        logits = model.forward_step_with(&[next], &mut cache, exec)?;
    }
    Ok(tokens)
}

/// Vulkan / Level Zero / HIP から GPU と VRAM を検出する。
///
/// ドライバが無いバックエンドは黙って飛ばす。それ以外のエラーは返す。
pub fn detect_gpus() -> Result<Vec<DetectedGpu>, CliError> {
    let mut gpus = Vec::new();

    match nexyra_backend_vulkan::detect_devices() {
        Ok(devices) => {
            for device in devices {
                gpus.push(DetectedGpu {
                    backend: "vulkan",
                    name: device.name,
                    vram_bytes: device.vram_bytes,
                });
            }
        }
        Err(Error::Unsupported(_)) => {}
        Err(e) => return Err(e.into()),
    }

    match nexyra_backend_levelzero::LevelZero::open() {
        Ok(levelzero) => match levelzero.memory_info() {
            Ok(devices) => {
                for device in devices {
                    let name = if device.name.is_empty() {
                        "levelzero".to_string()
                    } else {
                        device.name
                    };
                    gpus.push(DetectedGpu {
                        backend: "levelzero",
                        name,
                        vram_bytes: device.memory_bytes,
                    });
                }
            }
            Err(Error::Unsupported(_)) => {}
            Err(e) => return Err(e.into()),
        },
        Err(Error::Unsupported(_)) => {}
        Err(e) => return Err(e.into()),
    }

    match nexyra_backend_hip::Hip::open() {
        Ok(hip) => match hip.memory_info() {
            Ok((_free, total)) => gpus.push(DetectedGpu {
                backend: "hip",
                name: "hip".to_string(),
                vram_bytes: total,
            }),
            Err(Error::Unsupported(_)) => {}
            Err(e) => return Err(e.into()),
        },
        Err(Error::Unsupported(_)) => {}
        Err(e) => return Err(e.into()),
    }

    Ok(gpus)
}

fn format_vram(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * MIB;
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.1} GiB", value / GIB)
    } else {
        format!("{:.1} MiB", value / MIB)
    }
}

/// 検出した GPU を TSV（backend, name, VRAM）で書く。
pub fn run_gpus(out: &mut dyn Write) -> Result<(), CliError> {
    let write_err = |e: std::io::Error| CliError::Runtime(Error::io(format!("stdout: {e}")));
    let gpus = detect_gpus()?;
    if gpus.is_empty() {
        return writeln!(out, "no GPU detected").map_err(write_err);
    }
    for gpu in gpus {
        writeln!(
            out,
            "{}\t{}\t{} ({} bytes)",
            gpu.backend,
            gpu.name,
            format_vram(gpu.vram_bytes),
            gpu.vram_bytes
        )
        .map_err(write_err)?;
    }
    Ok(())
}

fn execute(args: &[String], out: &mut dyn Write) -> Result<(), CliError> {
    let write_err = |e: std::io::Error| CliError::Runtime(Error::io(format!("stdout: {e}")));
    match parse_args(args)? {
        Command::Help => write!(out, "{USAGE}").map_err(write_err),
        Command::Version => {
            writeln!(out, "nexyra {}", env!("CARGO_PKG_VERSION")).map_err(write_err)
        }
        Command::Gpus => run_gpus(out),
        Command::Train(a) => {
            let s = run_train_logged(&a, out, &mut std::io::stderr())?;
            writeln!(out, "vocab: {}", s.vocab_size).map_err(write_err)?;
            writeln!(out, "parameters: {}", s.num_parameters).map_err(write_err)?;
            writeln!(out, "initial loss: {:.4}", s.initial_loss).map_err(write_err)?;
            writeln!(out, "final loss: {:.4}", s.final_loss).map_err(write_err)?;
            // steps/4 ごとの途中 loss（最初と最後を除く）。
            let n = s.losses.len();
            let every = (n / 4).max(1);
            for i in (every..n.saturating_sub(1)).step_by(every) {
                writeln!(out, "loss @ step {}: {:.4}", i + 1, s.losses[i]).map_err(write_err)?;
            }
            for (step, v) in &s.val_losses {
                writeln!(out, "val loss @ step {step}: {v:.4}").map_err(write_err)?;
            }
            if let Some((step, v)) = s.best_val {
                writeln!(out, "best val loss: {v:.4} (step {step})").map_err(write_err)?;
                if s.saved_best {
                    writeln!(out, "best checkpoint: {BEST_CHECKPOINT_FILE}").map_err(write_err)?;
                }
            }
            writeln!(out, "saved: {}", s.out_dir.display()).map_err(write_err)
        }
        Command::Generate(a) => {
            let g = run_generate(&a)?;
            writeln!(out, "{}", g.text).map_err(write_err)
        }
        Command::Serve(a) => serve::run_serve(&a, out),
    }
}

/// `argv`（プログラム名を除く）を実行し、終了コードを返す。
///
/// 結果は `out`、エラーメッセージは `err` に書く。
/// 成功 0、実行時エラー [`EXIT_RUNTIME`]、使い方の誤り [`EXIT_USAGE`]。
pub fn run(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    match execute(args, out) {
        Ok(()) => 0,
        Err(e) => {
            // stderr が書けない場合にできることはない。
            let _ = writeln!(err, "{e}");
            e.exit_code()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_is_formatted_in_gib_or_mib() {
        assert_eq!(format_vram(8 << 30), "8.0 GiB");
        assert_eq!(format_vram(512 << 20), "512.0 MiB");
    }

    #[test]
    fn gpus_output_is_tsv_or_a_message() {
        let mut out = Vec::new();
        run_gpus(&mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        if text != "no GPU detected\n" {
            for line in text.lines() {
                assert_eq!(line.split('\t').count(), 3, "{line:?}");
            }
        }
    }
}
