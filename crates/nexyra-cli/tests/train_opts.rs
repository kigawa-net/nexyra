//! `train` の学習率スケジュール・勾配クリップ・`--resume` の統合テスト。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use nexyra_cli::{
    run, run_train, run_train_logged, CliError, ScheduleKind, TrainArgs, CHECKPOINT_FILE,
    CONFIG_FILE,
};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!("nexyra-cli-opts-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn small_args(tmp: &TempDir) -> TrainArgs {
    let corpus = tmp.path().join("corpus.txt");
    std::fs::write(
        &corpus,
        "nexyra learns to predict the next token. ".repeat(50),
    )
    .unwrap();
    let mut a = TrainArgs::new(&corpus, tmp.path().join("model"));
    a.vocab = 256;
    a.hidden = 16;
    a.layers = 1;
    a.heads = 2;
    a.seq_len = 8;
    a.batch = 1;
    a.steps = 5;
    a
}

#[test]
fn cosine_with_grad_clip_trains() {
    let tmp = TempDir::new();
    let mut a = small_args(&tmp);
    a.schedule = ScheduleKind::Cosine;
    a.warmup = 2;
    a.min_lr = 0.001;
    a.max_grad_norm = Some(1.0);
    let mut out = Vec::new();
    let s = run_train_logged(&a, &mut out, &mut std::io::sink()).unwrap();
    assert!(!s.resumed);
    assert_eq!(s.losses.len(), 5);
    assert!(s.losses.iter().all(|l| l.is_finite()));
    let line = String::from_utf8(out).unwrap();
    assert!(line.contains("schedule=cosine"), "{line}");
    assert!(line.contains("max_grad_norm=1"), "{line}");
    assert!(line.contains("resume=no"), "{line}");
    assert!(a.out.join(CHECKPOINT_FILE).is_file());
}

#[test]
fn resume_continues_training() {
    let tmp = TempDir::new();
    let mut a = small_args(&tmp);
    let first = run_train(&a).unwrap();
    assert!(!first.resumed);

    a.resume = true;
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let second = run_train_logged(&a, &mut out, &mut err).unwrap();
    assert!(second.resumed);
    assert_eq!(second.losses.len(), 5);
    assert!(err.is_empty());
    assert!(String::from_utf8(out).unwrap().contains("resume=yes"));
    // 学習済みの重みから始まるので、新規の初期 loss より低い。
    assert!(
        second.initial_loss < first.initial_loss,
        "{} !< {}",
        second.initial_loss,
        first.initial_loss
    );
}

#[test]
fn resume_without_checkpoint_starts_fresh() {
    let tmp = TempDir::new();
    let mut a = small_args(&tmp);
    a.resume = true;
    let mut err = Vec::new();
    let s = run_train_logged(&a, &mut Vec::new(), &mut err).unwrap();
    assert!(!s.resumed);
    assert!(String::from_utf8(err).unwrap().contains("starting fresh"));
}

#[test]
fn resume_rejects_mismatched_config() {
    let tmp = TempDir::new();
    let mut a = small_args(&tmp);
    run_train(&a).unwrap();
    let cfg = a.out.join(CONFIG_FILE);
    let before = std::fs::read(a.out.join(CHECKPOINT_FILE)).unwrap();

    // 語彙サイズを変える（tokenizer と食い違う）。
    let text = std::fs::read_to_string(&cfg).unwrap();
    let changed: String = text
        .lines()
        .map(|l| {
            if l.trim_start().starts_with("vocab_size") {
                "vocab_size=300".to_string()
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_ne!(changed.trim(), text.trim(), "config format changed: {text}");
    std::fs::write(&cfg, changed).unwrap();

    a.resume = true;
    let err = run_train(&a).unwrap_err();
    assert!(matches!(err, CliError::Runtime(_)));
    assert!(err.to_string().contains("cannot resume"), "{err}");
    // 学習は始まらず、checkpoint は変わらない。
    assert_eq!(std::fs::read(a.out.join(CHECKPOINT_FILE)).unwrap(), before);
}

#[test]
fn resume_rejects_shape_mismatch_and_long_seq() {
    let tmp = TempDir::new();
    let mut a = small_args(&tmp);
    run_train(&a).unwrap();
    a.resume = true;

    // seq_len が保存済み max_seq_len を超える。
    let mut long = a.clone();
    long.seq_len = 16;
    let err = run_train(&long).unwrap_err();
    assert!(err.to_string().contains("max_seq_len"), "{err}");

    // hidden を書き換えると checkpoint の形状と合わない。
    let cfg = a.out.join(CONFIG_FILE);
    let text = std::fs::read_to_string(&cfg).unwrap();
    let changed: String = text
        .lines()
        .map(|l| {
            if l.trim_start().starts_with("hidden_size") {
                "hidden_size=32".to_string()
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_ne!(changed.trim(), text.trim(), "config format changed: {text}");
    std::fs::write(&cfg, changed).unwrap();
    let err = run_train(&a).unwrap_err();
    assert!(err.to_string().contains("does not match"), "{err}");
}

#[test]
fn cli_run_prints_summary_and_exit_codes() {
    let tmp = TempDir::new();
    let a = small_args(&tmp);
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let corpus = a.corpus.to_str().unwrap();
    let model = a.out.to_str().unwrap();
    let argv = s(&[
        "train",
        "--corpus",
        corpus,
        "--out",
        model,
        "--vocab",
        "256",
        "--hidden",
        "16",
        "--layers",
        "1",
        "--heads",
        "2",
        "--seq-len",
        "8",
        "--batch",
        "1",
        "--steps",
        "8",
        "--schedule",
        "cosine",
        "--warmup",
        "1",
        "--max-grad-norm",
        "1.0",
        "--resume",
    ]);
    let (mut o, mut e) = (Vec::new(), Vec::new());
    assert_eq!(
        run(&argv, &mut o, &mut e),
        0,
        "{}",
        String::from_utf8_lossy(&e)
    );
    let o = String::from_utf8(o).unwrap();
    assert!(
        o.contains("initial loss") && o.contains("final loss"),
        "{o}"
    );
    assert!(o.contains("loss @ step"), "{o}");

    let bad = s(&[
        "train",
        "--corpus",
        corpus,
        "--out",
        model,
        "--max-grad-norm",
        "0",
    ]);
    let (mut o, mut e) = (Vec::new(), Vec::new());
    assert_eq!(run(&bad, &mut o, &mut e), 2);
}
