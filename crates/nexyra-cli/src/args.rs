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
    nexyra train --corpus <path> --out <dir> [OPTIONS]
    nexyra generate --model <dir> --prompt <text> [OPTIONS]

TRAIN OPTIONS:
    --corpus <path>     UTF-8 text corpus (required)
    --out <dir>         output model directory (required)
    --steps <N>         training steps            [default: 200]
    --seq-len <N>       sequence length           [default: 32]
    --batch <N>         batch size                [default: 2]
    --hidden <N>        hidden size               [default: 64]
    --layers <N>        transformer layers        [default: 2]
    --heads <N>         attention heads           [default: 4]
    --vocab <N>         target BPE vocab (>=256)  [default: 512]
    --lr <F>            learning rate             [default: 0.02]
    --seed <N>          training seed             [default: 1]

GENERATE OPTIONS:
    --model <dir>       model directory written by `train` (required)
    --prompt <text>     prompt text (required)
    --max-new <N>       tokens to generate        [default: 32]
    --temperature <F>   0 = greedy                [default: 0.0]
    --top-k <N>         top-k filter              [default: off]
    --top-p <F>         nucleus threshold (0,1]   [default: 1.0]
    --seed <N>          sampling seed             [default: 0]

EXIT CODES:
    0 success, 1 runtime error, 2 usage error
";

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
    /// 学習。
    Train(TrainArgs),
    /// 生成。
    Generate(GenerateArgs),
}

/// `--key value` / `--key=value` の組を集めたもの。
struct Opts {
    map: HashMap<String, String>,
}

impl Opts {
    fn parse(args: &[String], allowed: &[&str]) -> Result<Self, CliError> {
        let mut map = HashMap::new();
        let mut it = args.iter();
        while let Some(tok) = it.next() {
            let body = tok
                .strip_prefix("--")
                .ok_or_else(|| usage(format!("unexpected argument {tok:?}")))?;
            let (key, value) = match body.split_once('=') {
                Some((k, v)) => (k, v.to_string()),
                None => {
                    let v = it
                        .next()
                        .ok_or_else(|| usage(format!("option --{body} requires a value")))?;
                    (body, v.clone())
                }
            };
            if !allowed.contains(&key) {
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

    fn positive(&mut self, key: &str, default: usize) -> Result<usize, CliError> {
        let v = self.value(key, default)?;
        if v == 0 {
            return Err(usage(format!("--{key} must be > 0")));
        }
        Ok(v)
    }
}

fn parse_train(args: &[String]) -> Result<TrainArgs, CliError> {
    const KEYS: [&str; 11] = [
        "corpus", "out", "steps", "seq-len", "batch", "hidden", "layers", "heads", "vocab", "lr",
        "seed",
    ];
    let mut o = Opts::parse(args, &KEYS)?;
    let d = TrainArgs::new("", "");
    let corpus = o.required("corpus")?;
    let out = o.required("out")?;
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
    };
    if !a.lr.is_finite() || a.lr <= 0.0 {
        return Err(usage("--lr must be finite and > 0"));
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
    const KEYS: [&str; 7] = [
        "model",
        "prompt",
        "max-new",
        "temperature",
        "top-k",
        "top-p",
        "seed",
    ];
    let mut o = Opts::parse(args, &KEYS)?;
    let d = GenerateArgs::new("", "");
    let model = o.required("model")?;
    let prompt = o.required("prompt")?;
    let top_k = match o.map.contains_key("top-k") {
        true => Some(o.positive("top-k", 1)?),
        false => None,
    };
    let a = GenerateArgs {
        model: model.into(),
        prompt,
        max_new: o.positive("max-new", d.max_new)?,
        temperature: o.value("temperature", d.temperature)?,
        top_k,
        top_p: o.value("top-p", d.top_p)?,
        seed: o.value("seed", d.seed)?,
    };
    if !a.temperature.is_finite() || a.temperature < 0.0 {
        return Err(usage("--temperature must be finite and >= 0"));
    }
    if !(a.top_p > 0.0 && a.top_p <= 1.0) {
        return Err(usage("--top-p must be in (0, 1]"));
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
        "train" | "generate" if rest.iter().any(|a| a == "--help" || a == "-h") => {
            Ok(Command::Help)
        }
        "train" => parse_train(rest).map(Command::Train),
        "generate" => parse_generate(rest).map(Command::Generate),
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
    }
}
