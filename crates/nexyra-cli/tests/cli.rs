//! train → generate の統合テスト（ライブラリ関数を直接呼ぶ）。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use nexyra_backend_vulkan::VulkanBackend;
use nexyra_cli::{
    parse_args, run, run_generate, run_train, Command, GenerateArgs, InferenceBackend,
    QuantizedMode, TrainArgs, CHECKPOINT_FILE, CONFIG_FILE, TOKENIZER_FILE,
};
use nexyra_tokenizer::BpeTokenizer;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// プロセス ID と連番で名前が衝突しない一時ディレクトリ。Drop で削除する。
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!("nexyra-cli-test-{}-{n}", std::process::id()));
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

fn train_small(tmp: &TempDir) -> PathBuf {
    let corpus = tmp.path().join("corpus.txt");
    std::fs::write(
        &corpus,
        "nexyra learns to predict the next token. ".repeat(50),
    )
    .unwrap();
    let out = tmp.path().join("model");
    let mut a = TrainArgs::new(&corpus, &out);
    a.vocab = 256; // tokenizer の下限（byte 256 個）
    a.hidden = 16;
    a.layers = 1;
    a.heads = 2;
    a.seq_len = 8;
    a.batch = 1;
    a.steps = 5;
    let s = run_train(&a).unwrap();
    assert!(s.num_parameters > 0);
    assert!(s.initial_loss.is_finite() && s.final_loss.is_finite());
    assert_eq!(s.out_dir, out);
    out
}

#[test]
fn train_then_generate() {
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    for f in [CONFIG_FILE, TOKENIZER_FILE, CHECKPOINT_FILE] {
        assert!(model.join(f).is_file(), "{f} missing");
    }

    let mut g = GenerateArgs::new(&model, "ne");
    g.max_new = 4;
    let out = run_generate(&g).unwrap();
    let tok = BpeTokenizer::load(model.join(TOKENIZER_FILE)).unwrap();
    let prompt = tok.encode("ne").unwrap();
    assert_eq!(out.prompt_len, prompt.len());
    assert_eq!(&out.tokens[..prompt.len()], &prompt[..]);
    assert_eq!(out.tokens.len(), prompt.len() + 4);
    assert_eq!(out.text, tok.decode(&out.tokens).unwrap());

    // 系列長は max_seq_len（= 学習時の seq_len = 8）で打ち切られる。
    let mut long = GenerateArgs::new(&model, "nexyra ");
    long.max_new = 32;
    assert_eq!(run_generate(&long).unwrap().tokens.len(), 8);

    // greedy は決定的。
    assert_eq!(run_generate(&g).unwrap(), out);
}

#[test]
fn train_then_generate_quantized() {
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let tok = BpeTokenizer::load(model.join(TOKENIZER_FILE)).unwrap();
    let prompt = tok.encode("ne").unwrap();

    for mode in [QuantizedMode::I8, QuantizedMode::I4] {
        let mut g = GenerateArgs::new(&model, "ne");
        g.max_new = 4;
        g.quantized = Some(mode);
        g.backend = InferenceBackend::Cpu;
        let out = run_generate(&g).unwrap();
        assert_eq!(out.prompt_len, prompt.len());
        assert_eq!(&out.tokens[..prompt.len()], &prompt[..]);
        assert_eq!(out.tokens.len(), prompt.len() + 4);
        assert_eq!(out.text, tok.decode(&out.tokens).unwrap());
        // 量子化 greedy も決定的。
        assert_eq!(run_generate(&g).unwrap(), out);

        // max_seq_len（= 8）で打ち切られる。
        let mut long = GenerateArgs::new(&model, "nexyra ");
        long.max_new = 32;
        long.quantized = Some(mode);
        assert_eq!(run_generate(&long).unwrap().tokens.len(), 8);
    }

    // CLI の引数からも量子化を選べる。
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let (mut o, mut e) = (Vec::new(), Vec::new());
    let m = model.to_str().unwrap();
    let code = run(
        &s(&[
            "generate",
            "--model",
            m,
            "--prompt",
            "ne",
            "--max-new",
            "2",
            "--quantized",
            "i4",
            "--backend",
            "cpu",
        ]),
        &mut o,
        &mut e,
    );
    assert_eq!(code, 0);
    assert!(e.is_empty());
}

#[test]
fn generate_f32_with_vulkan_backend() {
    if !VulkanBackend::is_available() {
        return;
    }
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let tok = BpeTokenizer::load(model.join(TOKENIZER_FILE)).unwrap();
    let prompt = tok.encode("ne").unwrap();

    let mut g = GenerateArgs::new(&model, "ne");
    g.max_new = 4;
    g.backend = InferenceBackend::Vulkan;
    let out = run_generate(&g).unwrap();
    assert_eq!(out.prompt_len, prompt.len());
    assert_eq!(out.tokens.len(), prompt.len() + 4);
    assert_eq!(out.text, tok.decode(&out.tokens).unwrap());
    assert_eq!(run_generate(&g).unwrap(), out);

    // 量子化なしでも CLI の --backend が使える。
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let (mut o, mut e) = (Vec::new(), Vec::new());
    let code = run(
        &s(&[
            "generate",
            "--model",
            model.to_str().unwrap(),
            "--prompt",
            "ne",
            "--max-new",
            "2",
            "--backend",
            "vulkan",
        ]),
        &mut o,
        &mut e,
    );
    assert_eq!(code, 0);
    assert!(e.is_empty());
}

#[test]
fn run_entry_points_and_exit_codes() {
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();

    let (mut o, mut e) = (Vec::new(), Vec::new());
    let m = model.to_str().unwrap();
    let code = run(
        &s(&[
            "generate",
            "--model",
            m,
            "--prompt",
            "nexyra ",
            "--max-new",
            "3",
        ]),
        &mut o,
        &mut e,
    );
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&e));
    assert!(!o.is_empty());

    let (mut o, mut e) = (Vec::new(), Vec::new());
    assert_eq!(run(&s(&["bogus"]), &mut o, &mut e), 2);
    assert!(!e.is_empty() && o.is_empty());

    // 存在しない model は実行時エラー。
    let (mut o, mut e) = (Vec::new(), Vec::new());
    let missing = tmp.path().join("nope");
    let code = run(
        &s(&[
            "generate",
            "--model",
            missing.to_str().unwrap(),
            "--prompt",
            "x",
        ]),
        &mut o,
        &mut e,
    );
    assert_eq!(code, 1);

    // 存在しない corpus は Error::Io。
    let a = TrainArgs::new(tmp.path().join("none.txt"), tmp.path().join("o2"));
    assert!(matches!(
        run_train(&a),
        Err(nexyra_cli::CliError::Runtime(nexyra_core::Error::Io { .. }))
    ));

    let (mut o, mut e) = (Vec::new(), Vec::new());
    assert_eq!(run(&s(&["--version"]), &mut o, &mut e), 0);
    assert!(String::from_utf8(o).unwrap().starts_with("nexyra "));
    assert!(matches!(parse_args(&s(&["--help"])), Ok(Command::Help)));
}
