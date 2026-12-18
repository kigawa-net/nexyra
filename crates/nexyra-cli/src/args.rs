//! 自前のコマンドライン引数解析。
//!
//! `--key value` と `--key=value` の両方を受け付ける。値は次のトークンを
//! そのまま取るため、`--prompt "--x"` のように `--` で始まる値も渡せる。

use std::collections::HashMap;
use std::path::PathBuf;
use std::str::FromStr;

use crate::error::{usage, CliError};

/// `nexyra --help` の本文。
pub const USAGE: &str = "\
nexyra - Nexyra command line interface

USAGE:
    nexyra --help | --version
    nexyra gpus
    nexyra train --corpus <path> --out <dir> [OPTIONS]
    nexyra generate --model <dir> --prompt <text> [OPTIONS]
    nexyra serve --model <dir> [OPTIONS]

GPUS:
    Prints detected GPUs as TSV: backend, name, VRAM.
    Vulkan, Level Zero and HIP are probed; missing drivers are skipped.

TRAIN OPTIONS:
    --corpus <path>     UTF-8 text corpus (required)    --out <dir>         output model directory (required)
    --steps <N>         training steps            [default: 200]
    --seq-len <N>       sequence length           [default: 32]
    --batch <N>         batch size                [default: 2]
    --hidden <N>        hidden size               [default: 64]
    --layers <N>        transformer layers        [default: 2]
    --heads <N>         attention heads           [default: 4]
    --vocab <N>         target BPE vocab (>=256)  [default: 512]
    --lr <F>            learning rate             [default: 0.02]
    --seed <N>          training seed             [default: 1]
    --schedule <S>      LR schedule: constant|cosine [default: constant]
    --warmup <N>        linear warmup steps (cosine only; must be < steps)
                                                  [default: 0]
    --min-lr <F>        final LR of cosine decay, 0 <= F <= lr (cosine only)
                                                  [default: 0.0]
    --max-grad-norm <F> clip gradients to this global L2 norm (> 0)
                                                  [default: off]
    --dropout <F>       dropout rate for training [0, 1) [default: 0.0]
    --backend <S>       execution backend: cpu|vulkan [default: $NEXYRA_BACKEND
                        or cpu]. Vulkan accelerates add / matmul and runs the
                        other ops on CPU.
    --resume            if <out>/model.ckpt exists, load it (using the existing
                        <out>/config and tokenizer.bpe) and keep training;
                        otherwise start fresh (noted on stderr)
    --val-corpus <path> UTF-8 validation corpus, encoded with the tokenizer
                        learned from --corpus; reports validation loss
    --val-every <N>     validate every N steps (0 = final step only; the
                        final step is always validated) [default: 0]
    --save-best         save <out>/model.best.ckpt whenever validation loss
                        strictly improves (first validation always saves)

    --warmup / --min-lr with --schedule constant is a usage error.
    --val-every / --save-best require --val-corpus (else usage error).
    --resume restores weights only: AdamW state and the LR schedule restart
    from step 0, and --hidden/--layers/--heads/--vocab are ignored in favour of
    the saved config (--seq-len must be <= its max_seq_len).

GENERATE OPTIONS:
    --model <dir>       model directory written by `train` (required)
    --prompt <text>     prompt text (required)
    --max-new <N>       tokens to generate        [default: 32]
    --temperature <F>   0 = greedy                [default: 0.0]
    --top-k <N>         top-k filter              [default: off]
    --top-p <F>         nucleus threshold (0,1]   [default: 1.0]
    --seed <N>          sampling seed             [default: 0]
    --quantized <S>     quantize weights for inference: i8|i4 [default: off]
    --backend <S>       execution backend: cpu|vulkan [default: cpu]

SERVE OPTIONS:
    --model <dir>       model directory written by `train` (required)
    --addr <host:port>  listen address            [default: 127.0.0.1:8080]
    --max-tokens <N>    max tokens per request    [default: 16]
    --temperature <F>   default temperature       [default: 0.0]
    --seed <N>          base sampling seed        [default: 0]
    --quantized <S>     quantize weights for inference: i8|i4 [default: off]
    --backend <S>       execution backend: cpu|vulkan [default: cpu]

EXIT CODES:
    0 success, 1 runtime error, 2 usage error
";

/// 学習率スケジュールの種類。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleKind {
    /// 一定。
    Constant,
    /// ウォームアップ後にコサイン減衰。
    Cosine,
}

impl ScheduleKind {
    /// コマンドライン上の名前。
    pub fn name(self) -> &'static str {
        match self {
            ScheduleKind::Constant => "constant",
            ScheduleKind::Cosine => "cosine",
        }
    }
}

/// `train` の引数。
#[derive(Debug, Clone, PartialEq)]
pub struct TrainArgs {
    /// コーパス（UTF-8 テキスト）のパス。
    pub corpus: PathBuf,
    /// 出力ディレクトリ。
    pub out: PathBuf,
    /// 学習ステップ数。
    pub steps: usize,
    /// 系列長。モデルの `max_seq_len` にもなる。
    pub seq_len: usize,
    /// バッチサイズ。
    pub batch: usize,
    /// 隠れ次元。
    pub hidden: usize,
    /// 層数。
    pub layers: usize,
    /// ヘッド数。
    pub heads: usize,
    /// BPE の目標語彙サイズ。
    pub vocab: usize,
    /// 学習率。
    pub lr: f32,
    /// シード（初期化とシャッフル）。
    pub seed: u64,
    /// 学習率スケジュール。
    pub schedule: ScheduleKind,
    /// ウォームアップのステップ数（`Cosine` のみ。`Constant` では 0 のみ許す）。
    pub warmup: usize,
    /// コサイン減衰の最終学習率（`Cosine` のみ。`Constant` では 0.0 のみ許す）。
    pub min_lr: f32,
    /// 勾配のグローバル L2 ノルムの上限。`None` でクリップなし。
    pub max_grad_norm: Option<f32>,
    /// 学習時の dropout 率。`[0, 1)`。
    pub dropout: f32,
    /// 実行バックエンド。`None` は `NEXYRA_BACKEND` 環境変数（既定 CPU）。
    pub backend: Option<String>,
    /// 出力先に `model.ckpt` があればそこから学習を続ける。
    pub resume: bool,
    /// 検証コーパスのパス。`None` で検証なし。
    pub val_corpus: Option<PathBuf>,
    /// 検証の間隔（ステップ）。0 は最終ステップのみ。
    pub val_every: usize,
    /// 検証損失が改善したときに `model.best.ckpt` を保存する。
    pub save_best: bool,
}

impl TrainArgs {
    /// 必須引数を与え、残りを既定値にする。
    pub fn new(corpus: impl Into<PathBuf>, out: impl Into<PathBuf>) -> Self {
        Self {
            corpus: corpus.into(),
            out: out.into(),
            steps: 200,
            seq_len: 32,
            batch: 2,
            hidden: 64,
            layers: 2,
            heads: 4,
            vocab: 512,
            lr: 0.02,
            seed: 1,
            schedule: ScheduleKind::Constant,
            warmup: 0,
            min_lr: 0.0,
            max_grad_norm: None,
            dropout: 0.0,
            backend: None,
            resume: false,
            val_corpus: None,
            val_every: 0,
            save_best: false,
        }
    }
}

/// 量子化推論の精度。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizedMode {
    /// INT8。
    I8,
    /// INT4。
    I4,
}

impl QuantizedMode {
    /// コマンドライン上の名前。
    pub fn name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I4 => "i4",
        }
    }
}

impl FromStr for QuantizedMode {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "i8" => Ok(Self::I8),
            "i4" => Ok(Self::I4),
            _ => Err(()),
        }
    }
}

/// 量子化推論を実行するバックエンド。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InferenceBackend {
    /// CPU（既定）。
    #[default]
    Cpu,
    /// Vulkan。
    Vulkan,
}

impl InferenceBackend {
    /// コマンドライン上の名前。
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
        }
    }
}

impl FromStr for InferenceBackend {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "cpu" => Ok(Self::Cpu),
            "vulkan" => Ok(Self::Vulkan),
            _ => Err(()),
        }
    }
}

/// `generate` の引数。
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateArgs {
    /// `train` が書いたモデルディレクトリ。
    pub model: PathBuf,
    /// プロンプト。
    pub prompt: String,
    /// 生成する最大トークン数。
    pub max_new: usize,
    /// 温度。0 で greedy。
    pub temperature: f32,
    /// top-k。`None` で無制限。
    pub top_k: Option<usize>,
    /// nucleus 閾値。
    pub top_p: f32,
    /// サンプリングのシード。
    pub seed: u64,
    /// 量子化推論の精度。`None` で通常の `f32` 推論。
    pub quantized: Option<QuantizedMode>,
    /// 量子化推論の実行先。`quantized` が `None` のときは無視される。
    pub backend: InferenceBackend,
}

impl GenerateArgs {
    /// 必須引数を与え、残りを既定値にする。
    pub fn new(model: impl Into<PathBuf>, prompt: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            prompt: prompt.into(),
            max_new: 32,
            temperature: 0.0,
            top_k: None,
            top_p: 1.0,
            seed: 0,
            quantized: None,
            backend: InferenceBackend::Cpu,
        }
    }
}

/// `serve` の引数。
#[derive(Debug, Clone, PartialEq)]
pub struct ServeArgs {
    /// `train` が書いたモデルディレクトリ。
    pub model: PathBuf,
    /// 待ち受けアドレス（`host:port`）。
    pub addr: String,
    /// 1 リクエストで生成するトークン数の上限（リクエスト値との小さい方を採用）。
    pub max_tokens: usize,
    /// 温度の既定値（サーバー側の設定。リクエストの `temperature` が優先される）。
    pub temperature: f32,
    /// サンプリングの基準シード（リクエストごとに連番を加える）。
    pub seed: u64,
    /// 量子化推論の精度。`None` で通常の `f32` 推論。
    pub quantized: Option<QuantizedMode>,
    /// 量子化推論の実行先。`quantized` が `None` のときは無視される。
    pub backend: InferenceBackend,
}

impl ServeArgs {
    /// 必須引数を与え、残りを既定値にする。
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            addr: "127.0.0.1:8080".to_string(),
            max_tokens: 16,
            temperature: 0.0,
            seed: 0,
            quantized: None,
            backend: InferenceBackend::Cpu,
        }
    }
}

/// 解析済みのコマンド。
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// 使い方を表示する。
    Help,
    /// バージョンを表示する。
    Version,
    /// 検出した GPU と VRAM を表示する。
    Gpus,
    /// 学習。
    Train(TrainArgs),
    /// 生成。
    Generate(GenerateArgs),
    /// OpenAI 互換 API の配信。
    Serve(ServeArgs),
}

/// `--key value` / `--key=value` の組を集めたもの。
struct Opts {
    map: HashMap<String, String>,
}

/// 値を取らないフラグ（`--resume`）。`--resume=x` は usage エラー。
const FLAG_PRESENT: &str = "";

impl Opts {
    fn parse(args: &[String], allowed: &[&str], flags: &[&str]) -> Result<Self, CliError> {
        let mut map = HashMap::new();
        let mut it = args.iter();
        while let Some(tok) = it.next() {
            let body = tok
                .strip_prefix("--")
                .ok_or_else(|| usage(format!("unexpected argument {tok:?}")))?;
            let (key, value) = match body.split_once('=') {
                Some((k, _)) if flags.contains(&k) => {
                    return Err(usage(format!("option --{k} takes no value")))
                }
                Some((k, v)) => (k, v.to_string()),
                None if flags.contains(&body) => (body, FLAG_PRESENT.to_string()),
                None => {
                    let v = it
                        .next()
                        .ok_or_else(|| usage(format!("option --{body} requires a value")))?;
                    (body, v.clone())
                }
            };
            if !allowed.contains(&key) && !flags.contains(&key) {
                return Err(usage(format!("unknown option --{key}")));
            }
            if map.insert(key.to_string(), value).is_some() {
                return Err(usage(format!("option --{key} given more than once")));
            }
        }
        Ok(Self { map })
    }

    fn required(&mut self, key: &str) -> Result<String, CliError> {
        self.map
            .remove(key)
            .ok_or_else(|| usage(format!("missing required option --{key}")))
    }

    fn value<T: FromStr>(&mut self, key: &str, default: T) -> Result<T, CliError> {
        match self.map.remove(key) {
            None => Ok(default),
            Some(raw) => raw
                .parse()
                .map_err(|_| usage(format!("invalid value {raw:?} for --{key}"))),
        }
    }

    fn flag(&mut self, key: &str) -> bool {
        self.map.remove(key).is_some()
    }

    fn positive(&mut self, key: &str, default: usize) -> Result<usize, CliError> {
        let v = self.value(key, default)?;
        if v == 0 {
            return Err(usage(format!("--{key} must be > 0")));
        }
        Ok(v)
    }
}

fn parse_train(args: &[String]) -> Result<TrainArgs, CliError> {
    const KEYS: [&str; 19] = [
        "corpus",
        "val-corpus",
        "val-every",
        "out",
        "steps",
        "seq-len",
        "batch",
        "hidden",
        "layers",
        "heads",
        "vocab",
        "lr",
        "seed",
        "schedule",
        "warmup",
        "min-lr",
        "max-grad-norm",
        "dropout",
        "backend",
    ];
    let mut o = Opts::parse(args, &KEYS, &["resume", "save-best"])?;
    let d = TrainArgs::new("", "");
    let corpus = o.required("corpus")?;
    let out = o.required("out")?;
    let val_corpus = o.map.remove("val-corpus").map(PathBuf::from);
    let val_every_given = o.map.contains_key("val-every");
    let schedule = match o.map.remove("schedule").as_deref() {
        None | Some("constant") => ScheduleKind::Constant,
        Some("cosine") => ScheduleKind::Cosine,
        Some(other) => {
            return Err(usage(format!(
                "invalid value {other:?} for --schedule (expected constant|cosine)"
            )))
        }
    };
    if schedule == ScheduleKind::Constant
        && (o.map.contains_key("warmup") || o.map.contains_key("min-lr"))
    {
        return Err(usage("--warmup and --min-lr require --schedule cosine"));
    }
    let max_grad_norm = match o.map.contains_key("max-grad-norm") {
        true => Some(o.value("max-grad-norm", 0.0f32)?),
        false => None,
    };
    let a = TrainArgs {
        corpus: corpus.into(),
        out: out.into(),
        steps: o.positive("steps", d.steps)?,
        seq_len: o.positive("seq-len", d.seq_len)?,
        batch: o.positive("batch", d.batch)?,
        hidden: o.positive("hidden", d.hidden)?,
        layers: o.positive("layers", d.layers)?,
        heads: o.positive("heads", d.heads)?,
        vocab: o.positive("vocab", d.vocab)?,
        lr: o.value("lr", d.lr)?,
        seed: o.value("seed", d.seed)?,
        schedule,
        warmup: o.value("warmup", d.warmup)?,
        min_lr: o.value("min-lr", d.min_lr)?,
        max_grad_norm,
        dropout: o.value("dropout", d.dropout)?,
        backend: match o.map.remove("backend") {
            None => None,
            Some(kind) if kind == "cpu" || kind == "vulkan" => Some(kind),
            Some(other) => {
                return Err(usage(format!(
                    "invalid value {other:?} for --backend (expected cpu|vulkan)"
                )))
            }
        },
        resume: o.flag("resume"),
        val_corpus,
        val_every: o.value("val-every", d.val_every)?,
        save_best: o.flag("save-best"),
    };
    if a.val_corpus.is_none() && (val_every_given || a.save_best) {
        return Err(usage("--val-every and --save-best require --val-corpus"));
    }
    if let Some(g) = a.max_grad_norm {
        if !g.is_finite() || g <= 0.0 {
            return Err(usage("--max-grad-norm must be finite and > 0"));
        }
    }
    if a.warmup >= a.steps {
        return Err(usage("--warmup must be < --steps"));
    }
    if !a.min_lr.is_finite() || a.min_lr < 0.0 {
        return Err(usage("--min-lr must be finite and >= 0"));
    }
    if a.min_lr > a.lr {
        return Err(usage("--min-lr must be <= --lr"));
    }
    if !a.lr.is_finite() || a.lr <= 0.0 {
        return Err(usage("--lr must be finite and > 0"));
    }
    if !a.dropout.is_finite() || !(0.0..1.0).contains(&a.dropout) {
        return Err(usage("--dropout must be in [0, 1)"));
    }
    if a.vocab < 256 {
        return Err(usage("--vocab must be >= 256 (byte-level base vocabulary)"));
    }
    if a.hidden % a.heads != 0 {
        return Err(usage("--hidden must be divisible by --heads"));
    }
    Ok(a)
}

fn parse_generate(args: &[String]) -> Result<GenerateArgs, CliError> {
    const KEYS: [&str; 9] = [
        "model",
        "prompt",
        "max-new",
        "temperature",
        "top-k",
        "top-p",
        "seed",
        "quantized",
        "backend",
    ];
    let mut o = Opts::parse(args, &KEYS, &[])?;
    let d = GenerateArgs::new("", "");
    let model = o.required("model")?;
    let prompt = o.required("prompt")?;
    let top_k = match o.map.contains_key("top-k") {
        true => Some(o.positive("top-k", 1)?),
        false => None,
    };
    let quantized = match o.map.contains_key("quantized") {
        true => Some(o.value("quantized", QuantizedMode::I8)?),
        false => None,
    };
    let backend = o.value("backend", d.backend)?;
    let a = GenerateArgs {
        model: model.into(),
        prompt,
        max_new: o.positive("max-new", d.max_new)?,
        temperature: o.value("temperature", d.temperature)?,
        top_k,
        top_p: o.value("top-p", d.top_p)?,
        seed: o.value("seed", d.seed)?,
        quantized,
        backend,
    };
    if !a.temperature.is_finite() || a.temperature < 0.0 {
        return Err(usage("--temperature must be finite and >= 0"));
    }
    if !(a.top_p > 0.0 && a.top_p <= 1.0) {
        return Err(usage("--top-p must be in (0, 1]"));
    }
    Ok(a)
}

fn parse_serve(args: &[String]) -> Result<ServeArgs, CliError> {
    const KEYS: [&str; 7] = [
        "model",
        "addr",
        "max-tokens",
        "temperature",
        "seed",
        "quantized",
        "backend",
    ];
    let mut o = Opts::parse(args, &KEYS, &[])?;
    let d = ServeArgs::new("");
    let model = o.required("model")?;
    let quantized = match o.map.contains_key("quantized") {
        true => Some(o.value("quantized", QuantizedMode::I8)?),
        false => None,
    };
    let a = ServeArgs {
        model: model.into(),
        addr: o.value("addr", d.addr)?,
        max_tokens: o.positive("max-tokens", d.max_tokens)?,
        temperature: o.value("temperature", d.temperature)?,
        seed: o.value("seed", d.seed)?,
        quantized,
        backend: o.value("backend", d.backend)?,
    };
    if a.addr.parse::<std::net::SocketAddr>().is_err() {
        return Err(usage(format!(
            "invalid --addr {:?} (expected <ip>:<port>)",
            a.addr
        )));
    }
    if !a.temperature.is_finite() || a.temperature < 0.0 {
        return Err(usage("--temperature must be finite and >= 0"));
    }
    Ok(a)
}

/// `argv`（プログラム名を除く）を解析する。
///
/// # Errors
///
/// 不明なコマンド・不明なオプション・必須引数の欠落・不正値は
/// [`CliError::Usage`]。
pub fn parse_args(args: &[String]) -> Result<Command, CliError> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err(usage("no command given (try --help)"));
    };
    match cmd.as_str() {
        "--help" | "-h" | "help" => Ok(Command::Help),
        "--version" | "-V" => Ok(Command::Version),
        "train" | "generate" | "serve" if rest.iter().any(|a| a == "--help" || a == "-h") => {
            Ok(Command::Help)
        }
        "gpus" if rest.iter().any(|a| a == "--help" || a == "-h") => Ok(Command::Help),
        "gpus" if rest.is_empty() => Ok(Command::Gpus),
        "gpus" => Err(usage("gpus takes no options")),
        "train" => parse_train(rest).map(Command::Train),
        "generate" => parse_generate(rest).map(Command::Generate),
        "serve" => parse_serve(rest).map(Command::Serve),
        other => Err(usage(format!("unknown command {other:?} (try --help)"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &[&str]) -> Vec<String> {
        s.iter().map(|s| s.to_string()).collect()
    }

    fn is_usage<T: std::fmt::Debug>(r: Result<T, CliError>) -> bool {
        matches!(r, Err(CliError::Usage(_)))
    }

    #[test]
    fn help_and_version() {
        assert_eq!(parse_args(&v(&["--help"])).unwrap(), Command::Help);
        assert_eq!(parse_args(&v(&["--version"])).unwrap(), Command::Version);
        assert_eq!(parse_args(&v(&["train", "-h"])).unwrap(), Command::Help);
        assert!(is_usage(parse_args(&[])));
        assert!(is_usage(parse_args(&v(&["bogus"]))));
    }

    #[test]
    fn train_defaults() {
        let c = parse_args(&v(&["train", "--corpus", "c.txt", "--out", "o"])).unwrap();
        assert_eq!(c, Command::Train(TrainArgs::new("c.txt", "o")));
        let Command::Train(a) = c else { panic!() };
        assert_eq!(
            (a.steps, a.seq_len, a.batch, a.hidden, a.layers, a.heads, a.vocab, a.seed),
            (200, 32, 2, 64, 2, 4, 512, 1)
        );
        assert_eq!(a.lr, 0.02);
    }

    #[test]
    fn train_overrides() {
        let c = parse_args(&v(&[
            "train",
            "--corpus=c",
            "--out",
            "o",
            "--steps",
            "5",
            "--seq-len",
            "8",
            "--batch",
            "1",
            "--hidden",
            "16",
            "--layers",
            "1",
            "--heads",
            "2",
            "--vocab",
            "300",
            "--lr",
            "0.1",
            "--seed",
            "9",
        ]))
        .unwrap();
        let Command::Train(a) = c else { panic!() };
        assert_eq!(
            (a.steps, a.seq_len, a.batch, a.hidden, a.layers, a.heads, a.vocab, a.seed),
            (5, 8, 1, 16, 1, 2, 300, 9)
        );
        assert_eq!(a.lr, 0.1);
    }

    #[test]
    fn train_errors() {
        let base = ["train", "--corpus", "c", "--out", "o"];
        let with = |extra: &[&str]| v(&[&base[..], extra].concat());
        assert!(is_usage(parse_args(&v(&["train", "--out", "o"]))));
        assert!(is_usage(parse_args(&v(&["train", "--corpus", "c"]))));
        assert!(is_usage(parse_args(&with(&["--bogus", "1"]))));
        assert!(is_usage(parse_args(&with(&["stray"]))));
        assert!(is_usage(parse_args(&with(&["--steps"]))));
        assert!(is_usage(parse_args(&with(&["--steps", "x"]))));
        assert!(is_usage(parse_args(&with(&["--steps", "0"]))));
        assert!(is_usage(parse_args(&with(&["--steps", "-1"]))));
        assert!(is_usage(parse_args(&with(&[
            "--steps", "1", "--steps", "2"
        ]))));
        assert!(is_usage(parse_args(&with(&["--vocab", "200"]))));
        assert!(is_usage(parse_args(&with(&["--lr", "0"]))));
        assert!(is_usage(parse_args(&with(&["--lr", "NaN"]))));
        assert!(is_usage(parse_args(&with(&[
            "--hidden", "10", "--heads", "4"
        ]))));
    }

    #[test]
    fn train_schedule_defaults_and_overrides() {
        let Command::Train(a) = parse_args(&v(&["train", "--corpus", "c", "--out", "o"])).unwrap()
        else {
            panic!()
        };
        assert_eq!(a.schedule, ScheduleKind::Constant);
        assert_eq!(
            (a.warmup, a.min_lr, a.max_grad_norm, a.resume),
            (0, 0.0, None, false)
        );
        let Command::Train(a) = parse_args(&v(&[
            "train",
            "--corpus",
            "c",
            "--out",
            "o",
            "--schedule=cosine",
            "--warmup",
            "10",
            "--min-lr",
            "0.001",
            "--max-grad-norm=1.5",
            "--resume",
        ]))
        .unwrap() else {
            panic!()
        };
        assert_eq!(a.schedule, ScheduleKind::Cosine);
        assert_eq!(
            (a.warmup, a.min_lr, a.max_grad_norm, a.resume),
            (10, 0.001, Some(1.5), true)
        );
        // --resume は位置に依らず、値を取らない。
        let Command::Train(a) =
            parse_args(&v(&["train", "--resume", "--corpus", "c", "--out", "o"])).unwrap()
        else {
            panic!()
        };
        assert!(a.resume);
        let Command::Train(a) = parse_args(&v(&[
            "train",
            "--corpus",
            "c",
            "--out",
            "o",
            "--schedule",
            "constant",
        ]))
        .unwrap() else {
            panic!()
        };
        assert_eq!(a.schedule, ScheduleKind::Constant);
    }

    #[test]
    fn train_schedule_errors() {
        let base = ["train", "--corpus", "c", "--out", "o"];
        let with = |extra: &[&str]| v(&[&base[..], extra].concat());
        let cos = ["--schedule", "cosine"];
        let cw = |extra: &[&str]| with(&[&cos[..], extra].concat());
        assert!(is_usage(parse_args(&with(&["--schedule", "linear"]))));
        // constant では warmup / min-lr を指定できない。
        assert!(is_usage(parse_args(&with(&["--warmup", "1"]))));
        assert!(is_usage(parse_args(&with(&["--min-lr", "0.001"]))));
        // warmup >= steps（既定 steps は 200）。
        assert!(is_usage(parse_args(&cw(&["--warmup", "200"]))));
        assert!(is_usage(parse_args(&cw(&[
            "--steps", "5", "--warmup", "5"
        ]))));
        assert!(parse_args(&cw(&["--steps", "5", "--warmup", "4"])).is_ok());
        assert!(is_usage(parse_args(&cw(&["--warmup", "-1"]))));
        // min_lr の範囲。
        assert!(is_usage(parse_args(&cw(&[
            "--lr", "0.1", "--min-lr", "0.2"
        ]))));
        assert!(is_usage(parse_args(&cw(&["--min-lr", "-0.1"]))));
        assert!(parse_args(&cw(&["--lr", "0.1", "--min-lr", "0.1"])).is_ok());
        // max-grad-norm。
        assert!(is_usage(parse_args(&with(&["--max-grad-norm", "0"]))));
        assert!(is_usage(parse_args(&with(&["--max-grad-norm", "-1"]))));
        assert!(is_usage(parse_args(&with(&["--max-grad-norm", "inf"]))));
        assert!(is_usage(parse_args(&with(&["--max-grad-norm", "x"]))));
        // フラグは値を取らない・重複不可。
        assert!(is_usage(parse_args(&with(&["--resume=1"]))));
        assert!(is_usage(parse_args(&with(&["--resume", "--resume"]))));
    }

    #[test]
    fn generate_defaults_and_overrides() {
        let c = parse_args(&v(&["generate", "--model", "m", "--prompt", "hi"])).unwrap();
        assert_eq!(c, Command::Generate(GenerateArgs::new("m", "hi")));
        let Command::Generate(a) = parse_args(&v(&[
            "generate",
            "--model",
            "m",
            "--prompt",
            "--x",
            "--max-new",
            "4",
            "--temperature",
            "0.7",
            "--top-k",
            "5",
            "--top-p=0.9",
            "--seed",
            "3",
        ]))
        .unwrap() else {
            panic!()
        };
        assert_eq!(a.prompt, "--x");
        assert_eq!((a.max_new, a.top_k, a.seed), (4, Some(5), 3));
        assert_eq!((a.temperature, a.top_p), (0.7, 0.9));
    }

    #[test]
    fn generate_quantized_options() {
        let Command::Generate(a) =
            parse_args(&v(&["generate", "--model", "m", "--prompt", "p"])).unwrap()
        else {
            panic!()
        };
        assert_eq!((a.quantized, a.backend), (None, InferenceBackend::Cpu));

        let Command::Generate(a) = parse_args(&v(&[
            "generate",
            "--model",
            "m",
            "--prompt",
            "p",
            "--quantized",
            "i8",
        ]))
        .unwrap() else {
            panic!()
        };
        assert_eq!(a.quantized, Some(QuantizedMode::I8));
        assert_eq!(a.backend, InferenceBackend::Cpu);

        let Command::Generate(a) = parse_args(&v(&[
            "generate",
            "--model",
            "m",
            "--prompt",
            "p",
            "--quantized=i4",
            "--backend",
            "vulkan",
        ]))
        .unwrap() else {
            panic!()
        };
        assert_eq!(a.quantized, Some(QuantizedMode::I4));
        assert_eq!(a.backend, InferenceBackend::Vulkan);
    }

    #[test]
    fn generate_errors() {
        let base = ["generate", "--model", "m", "--prompt", "p"];
        let with = |extra: &[&str]| v(&[&base[..], extra].concat());
        assert!(is_usage(parse_args(&v(&["generate", "--model", "m"]))));
        assert!(is_usage(parse_args(&v(&["generate", "--prompt", "p"]))));
        assert!(is_usage(parse_args(&with(&["--nope", "1"]))));
        assert!(is_usage(parse_args(&with(&["--max-new", "0"]))));
        assert!(is_usage(parse_args(&with(&["--temperature", "-1"]))));
        assert!(is_usage(parse_args(&with(&["--temperature", "inf"]))));
        assert!(is_usage(parse_args(&with(&["--top-k", "0"]))));
        assert!(is_usage(parse_args(&with(&["--top-p", "0"]))));
        assert!(is_usage(parse_args(&with(&["--top-p", "1.5"]))));
        assert!(is_usage(parse_args(&with(&["--seed", "abc"]))));
        assert!(is_usage(parse_args(&with(&["--quantized", "i16"]))));
        assert!(is_usage(parse_args(&with(&["--quantized", "I8"]))));
        // --backend は量子化なしでも使える（f32 推論の実行先）。
        let Command::Generate(a) = parse_args(&with(&["--backend", "vulkan"])).unwrap() else {
            panic!()
        };
        assert_eq!((a.quantized, a.backend), (None, InferenceBackend::Vulkan));
        assert!(is_usage(parse_args(&with(&["--backend", "cuda"]))));
        assert!(is_usage(parse_args(&with(&[
            "--quantized",
            "i8",
            "--backend",
            "cuda"
        ]))));
    }

    #[test]
    fn serve_defaults_and_overrides() {
        let c = parse_args(&v(&["serve", "--model", "m"])).unwrap();
        assert_eq!(c, Command::Serve(ServeArgs::new("m")));
        let Command::Serve(a) = c else { panic!() };
        assert_eq!(
            (a.addr.as_str(), a.max_tokens, a.temperature, a.seed),
            ("127.0.0.1:8080", 16, 0.0, 0)
        );
        assert_eq!((a.quantized, a.backend), (None, InferenceBackend::Cpu));
        let Command::Serve(a) = parse_args(&v(&[
            "serve",
            "--model=m",
            "--addr",
            "0.0.0.0:9000",
            "--max-tokens=4",
            "--temperature",
            "0.5",
            "--seed",
            "7",
        ]))
        .unwrap() else {
            panic!()
        };
        assert_eq!(
            (a.addr.as_str(), a.max_tokens, a.temperature, a.seed),
            ("0.0.0.0:9000", 4, 0.5, 7)
        );
        let Command::Serve(a) = parse_args(&v(&[
            "serve",
            "--model",
            "m",
            "--quantized",
            "i4",
            "--backend",
            "vulkan",
        ]))
        .unwrap() else {
            panic!()
        };
        assert_eq!(a.quantized, Some(QuantizedMode::I4));
        assert_eq!(a.backend, InferenceBackend::Vulkan);
        assert_eq!(parse_args(&v(&["serve", "-h"])).unwrap(), Command::Help);
    }

    #[test]
    fn serve_errors() {
        let with = |extra: &[&str]| v(&[&["serve", "--model", "m"][..], extra].concat());
        assert!(is_usage(parse_args(&v(&["serve"]))));
        assert!(is_usage(parse_args(&with(&["--addr", "nonsense"]))));
        assert!(is_usage(parse_args(&with(&["--addr", "127.0.0.1"]))));
        assert!(is_usage(parse_args(&with(&["--addr", "127.0.0.1:99999"]))));
        assert!(is_usage(parse_args(&with(&["--max-tokens", "0"]))));
        assert!(is_usage(parse_args(&with(&["--max-tokens", "x"]))));
        assert!(is_usage(parse_args(&with(&["--temperature", "-1"]))));
        assert!(is_usage(parse_args(&with(&["--temperature", "NaN"]))));
        assert!(is_usage(parse_args(&with(&["--bogus", "1"]))));
        assert!(is_usage(parse_args(&with(&["--seed", "abc"]))));
        assert!(is_usage(parse_args(&with(&["--quantized", "i16"]))));
        let Command::Serve(a) = parse_args(&with(&["--backend", "vulkan"])).unwrap() else {
            panic!()
        };
        assert_eq!((a.quantized, a.backend), (None, InferenceBackend::Vulkan));
        assert!(is_usage(parse_args(&with(&["--backend", "cuda"]))));
        assert!(is_usage(parse_args(&with(&[
            "--quantized",
            "i8",
            "--backend",
            "cuda"
        ]))));
    }

    #[test]
    fn val_options() {
        let base = ["train", "--corpus", "c", "--out", "o"];
        let with = |extra: &[&str]| v(&[&base[..], extra].concat());
        let Command::Train(a) = parse_args(&with(&[])).unwrap() else {
            panic!()
        };
        assert_eq!((a.val_corpus, a.val_every, a.save_best), (None, 0, false));
        let Command::Train(a) = parse_args(&with(&[
            "--val-corpus",
            "v.txt",
            "--val-every=3",
            "--save-best",
        ]))
        .unwrap() else {
            panic!()
        };
        assert_eq!(a.val_corpus, Some(PathBuf::from("v.txt")));
        assert_eq!((a.val_every, a.save_best), (3, true));
        let Command::Train(a) =
            parse_args(&with(&["--val-corpus", "v", "--val-every", "0"])).unwrap()
        else {
            panic!()
        };
        assert_eq!(a.val_every, 0);
        // val-corpus 無しの --val-every / --save-best は usage エラー。
        assert!(is_usage(parse_args(&with(&["--val-every", "2"]))));
        assert!(is_usage(parse_args(&with(&["--val-every", "0"]))));
        assert!(is_usage(parse_args(&with(&["--save-best"]))));
        // 不正値。
        assert!(is_usage(parse_args(&with(&[
            "--val-corpus",
            "v",
            "--val-every",
            "x"
        ]))));
        assert!(is_usage(parse_args(&with(&[
            "--val-corpus",
            "v",
            "--val-every",
            "-1"
        ]))));
        assert!(is_usage(parse_args(&with(&[
            "--val-corpus",
            "v",
            "--save-best=1"
        ]))));
        assert!(is_usage(parse_args(&with(&["--val-corpus"]))));
    }

    #[test]
    fn gpus_command_takes_no_options() {
        assert_eq!(parse_args(&v(&["gpus"])).unwrap(), Command::Gpus);
        assert_eq!(parse_args(&v(&["gpus", "-h"])).unwrap(), Command::Help);
        assert!(is_usage(parse_args(&v(&["gpus", "--json"]))));
    }
}
