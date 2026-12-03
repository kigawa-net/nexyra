//! `serve`: 保存済みモデルを OpenAI 互換 API（[`nexyra_api`]）として配信する。
//!
//! HTTP/JSON の処理は `nexyra-api` に任せ、このモジュールはモデルを保持して
//! [`Completer`] を実装するだけである。
//!
//! # 起動例
//!
//! ```text
//! nexyra train --corpus corpus.txt --out model
//! nexyra serve --model model --addr 127.0.0.1:8080 --max-tokens 32
//! curl -s localhost:8080/v1/completions \
//!   -d '{"prompt":"nexyra","max_tokens":8,"temperature":0}'
//! ```
//!
//! # 並行性
//!
//! モデル（計算グラフ）を所有する生成ワーカースレッドを 1 本だけ起動し、
//! HTTP スレッドはリクエストをキューへ積んで応答を待つ。`f32` 推論では
//! [`BatchRunner`] が複数系列をまとめて 1 トークンずつ進める。量子化推論は
//! バッチ非対応なので、ワーカー内で 1 リクエストずつ実行する。
//!
//! キュー長には上限（[`MAX_QUEUED_JOBS`]）があり、あふれた分は HTTP スレッドを
//! ブロックさせてバックプレッシャにする。受付は `priority` と待ちステップによる
//! エージングで決める。長いプロンプトは [`MAX_PREFILL_TOKENS`] ごとに分割して
//! prefill し、他の系列のデコードを止めない。呼び出し側が購読をやめた系列は、
//! 次のステップで [`BatchRunner::cancel`] により取り消す。

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, TryRecvError};
use std::sync::{Arc, Mutex};

use nexyra_api::{Completer, CompletionRequest, CompletionResponse, RunningServer, Server};
use nexyra_autograd::Graph;
use nexyra_core::Error;
use nexyra_infer::{BatchEvent, BatchRequest, BatchRunner, Sampler, SamplingConfig};
use nexyra_lm::{QuantizedTransformerLm, TransformerLm};
use nexyra_tokenizer::BpeTokenizer;

use crate::args::{InferenceBackend, QuantizedMode, ServeArgs};
use crate::error::CliError;
use crate::{generate_quantized_tokens, load_model, LoadedModel, SelectedBackend};

/// 小さなデモモデルが同じ語句を繰り返すのを抑えるペナルティ。
const REPETITION_PENALTY: f32 = 1.3;

/// 同時にバッチ実行する系列数の上限。
const MAX_BATCH: usize = 8;

/// 生成ワーカーが受け付ける待機リクエスト数の上限（バックプレッシャ）。
const MAX_QUEUED_JOBS: usize = 64;

/// 完了したプロンプトの KV cache を保持する件数（prefix 共有）。
const MAX_PREFIX_ENTRIES: usize = 8;

/// 1 ステップで prefill するプロンプトトークン数の上限（長いプロンプトで
/// 他の系列のデコードを止めないための分割）。
const MAX_PREFILL_TOKENS: usize = 64;

/// サーバー側の既定値。
#[derive(Debug, Clone, PartialEq)]
pub struct ServeDefaults {
    /// 1 リクエストの生成トークン数の上限。リクエストの `max_tokens` との小さい方を使う。
    pub max_tokens: usize,
    /// 温度の既定値。リクエストの `temperature` が 0 より大きければそちらを優先する。
    pub temperature: f32,
    /// サンプリングの基準シード。リクエストごとに連番を加える。
    pub seed: u64,
}

impl Default for ServeDefaults {
    fn default() -> Self {
        Self {
            max_tokens: 16,
            temperature: 0.0,
            seed: 0,
        }
    }
}

impl From<&ServeArgs> for ServeDefaults {
    fn from(a: &ServeArgs) -> Self {
        Self {
            max_tokens: a.max_tokens,
            temperature: a.temperature,
            seed: a.seed,
        }
    }
}

/// `serve` の推論設定（量子化の有無と実行先）。
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InferenceOptions {
    /// 量子化推論の精度。`None` で通常の `f32` 推論。
    pub quantized: Option<QuantizedMode>,
    /// 量子化推論の実行先。
    pub backend: InferenceBackend,
}

impl From<&ServeArgs> for InferenceOptions {
    fn from(a: &ServeArgs) -> Self {
        Self {
            quantized: a.quantized,
            backend: a.backend,
        }
    }
}

struct State {
    graph: Graph,
    lm: TransformerLm,
    backend: SelectedBackend,
    quantized: Option<QuantizedTransformerLm>,
}

/// 生成ワーカーへの依頼。
struct Job {
    prompt: Vec<u32>,
    sampler: Sampler,
    max_new: usize,
    priority: u8,
    reply: mpsc::Sender<Reply>,
}

/// ワーカーから呼び出し側への応答。
enum Reply {
    Token(u32),
    Done(Result<(), Error>),
}

/// モデルを所有し、キューからリクエストを取り出して 1 トークンずつ進める。
struct Worker {
    state: State,
    /// `f32` 推論のときだけ `Some`。量子化推論はバッチ非対応。
    runner: Option<BatchRunner>,
    /// 実行中・待機中のリクエストの応答先。
    jobs: HashMap<u64, mpsc::Sender<Reply>>,
    next_id: u64,
}

impl Worker {
    fn submit(&mut self, job: Job) {
        let Job {
            prompt,
            sampler,
            max_new,
            priority,
            reply,
        } = job;
        if self.runner.is_none() {
            self.run_quantized(prompt, sampler, max_new, reply);
            return;
        }
        let id = self.next_id;
        self.next_id += 1;
        let request = BatchRequest {
            id,
            prompt,
            sampler,
            max_new_tokens: max_new,
            eos_token: None,
            stop_on_eos: true,
            priority,
        };
        let runner = self.runner.as_mut().expect("checked above");
        match runner.submit(request) {
            Ok(()) => {
                self.jobs.insert(id, reply);
            }
            Err(e) => {
                let _ = reply.send(Reply::Done(Err(e)));
            }
        }
    }

    /// 量子化推論。ワーカー内で 1 リクエストずつ実行する。
    fn run_quantized(
        &mut self,
        prompt: Vec<u32>,
        mut sampler: Sampler,
        max_new: usize,
        reply: mpsc::Sender<Reply>,
    ) {
        let state = &mut self.state;
        let Some(model) = &state.quantized else {
            let _ = reply.send(Reply::Done(Err(Error::io(
                "serve: quantized worker has no quantized model",
            ))));
            return;
        };
        let result = generate_quantized_tokens(
            model,
            &state.backend,
            &prompt,
            &mut sampler,
            max_new,
            |token| {
                let _ = reply.send(Reply::Token(token));
                Ok(())
            },
        );
        let done = match result {
            Ok(_) => Reply::Done(Ok(())),
            Err(e) => Reply::Done(Err(e)),
        };
        let _ = reply.send(done);
    }

    fn step(&mut self) -> Result<Vec<BatchEvent>, Error> {
        let Self { state, runner, .. } = self;
        let Some(runner) = runner.as_mut() else {
            return Ok(Vec::new());
        };
        runner.step(&mut state.graph, &state.backend, &state.lm)
    }

    fn dispatch(&mut self, events: Vec<BatchEvent>) {
        let mut cancelled = Vec::new();
        for event in events {
            match event {
                BatchEvent::Token { id, token } => {
                    if let Some(reply) = self.jobs.get(&id) {
                        if reply.send(Reply::Token(token)).is_err() {
                            // 呼び出し側が購読をやめた（切断・sink エラー）。
                            cancelled.push(id);
                        }
                    }
                }
                BatchEvent::Finished { id, .. } => {
                    if let Some(reply) = self.jobs.remove(&id) {
                        let _ = reply.send(Reply::Done(Ok(())));
                    }
                }
            }
        }
        if !cancelled.is_empty() {
            for id in &cancelled {
                self.jobs.remove(id);
            }
            if let Some(runner) = self.runner.as_mut() {
                runner.cancel(&cancelled);
            }
        }
    }

    /// ステップ失敗時に実行中・待機中の全リクエストを失敗させ、runner を作り直す。
    fn fail_all(&mut self, error: Error) {
        for (_, reply) in self.jobs.drain() {
            let _ = reply.send(Reply::Done(Err(error.clone())));
        }
        let Some(runner) = self.runner.as_ref() else {
            return;
        };
        let fixed_len = runner.fixed_len();
        let max_batch = runner.max_batch();
        let max_prefix = runner.prefix_cache().max_entries();
        let max_prefill = runner.max_prefill_tokens();
        self.state.graph.truncate(fixed_len);
        self.runner = Some(
            BatchRunner::with_limits(
                &self.state.graph,
                &self.state.lm,
                max_batch,
                max_prefix,
                max_prefill,
            )
            .expect("max_batch is positive"),
        );
    }

    fn run(mut self, jobs: mpsc::Receiver<Job>) {
        loop {
            loop {
                match jobs.try_recv() {
                    Ok(job) => self.submit(job),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }
            let idle = match self.runner.as_ref() {
                Some(runner) => runner.is_idle(),
                None => true,
            };
            if idle {
                match jobs.recv() {
                    Ok(job) => {
                        self.submit(job);
                        continue;
                    }
                    Err(_) => return,
                }
            }
            match self.step() {
                Ok(events) => self.dispatch(events),
                Err(e) => self.fail_all(e),
            }
        }
    }
}

struct ModelCompleter {
    jobs: Mutex<mpsc::SyncSender<Job>>,
    tokenizer: Arc<BpeTokenizer>,
    max_seq_len: usize,
    defaults: ServeDefaults,
    counter: AtomicU64,
}

impl ModelCompleter {
    /// リクエストから生成に必要な部品を作る（プロンプトは末尾 `max_seq_len` に切る）。
    fn prepare(&self, req: &CompletionRequest) -> Result<(usize, Vec<u32>, Sampler, u8), Error> {
        let max_new = req.max_tokens.min(self.defaults.max_tokens);
        let temperature = if req.temperature > 0.0 {
            req.temperature
        } else {
            self.defaults.temperature
        };
        let seed = self
            .defaults
            .seed
            .wrapping_add(self.counter.fetch_add(1, Ordering::Relaxed));
        let sampler = Sampler::new(SamplingConfig {
            temperature,
            top_k: None,
            top_p: 1.0,
            seed,
            repetition_penalty: REPETITION_PENALTY,
        })?;
        let mut prompt = self.tokenizer.encode(&req.prompt)?;
        if prompt.len() > self.max_seq_len {
            prompt.drain(..prompt.len() - self.max_seq_len);
        }
        Ok((max_new, prompt, sampler, req.priority))
    }

    fn enqueue(&self, job: Job) -> Result<(), Error> {
        let tx = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tx.send(job)
            .map_err(|_| Error::io("serve: inference worker stopped"))
    }
}

impl Completer for ModelCompleter {
    fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse, Error> {
        let (max_new, prompt, sampler, priority) = self.prepare(req)?;
        let model = nexyra_api::MODEL_ID.to_string();
        if max_new == 0 {
            return Ok(CompletionResponse {
                text: String::new(),
                model,
            });
        }
        let (tx, rx) = mpsc::channel();
        self.enqueue(Job {
            prompt,
            sampler,
            max_new,
            priority,
            reply: tx,
        })?;
        let mut tokens = Vec::new();
        loop {
            match rx.recv() {
                Ok(Reply::Token(token)) => tokens.push(token),
                Ok(Reply::Done(Ok(()))) => break,
                Ok(Reply::Done(Err(e))) => return Err(e),
                Err(_) => return Err(Error::io("serve: inference worker stopped")),
            }
        }
        let text = self.tokenizer.decode(&tokens)?;
        Ok(CompletionResponse { text, model })
    }

    fn complete_stream(
        &self,
        req: &CompletionRequest,
        sink: &mut dyn FnMut(&str) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (max_new, prompt, sampler, priority) = self.prepare(req)?;
        if max_new == 0 {
            return Ok(());
        }
        let (tx, rx) = mpsc::channel();
        self.enqueue(Job {
            prompt,
            sampler,
            max_new,
            priority,
            reply: tx,
        })?;
        let mut pending: Vec<u8> = Vec::new();
        loop {
            match rx.recv() {
                Ok(Reply::Token(token)) => {
                    if let Some(bytes) = self.tokenizer.token_bytes(token) {
                        pending.extend_from_slice(bytes);
                    }
                    flush_utf8(&mut pending, sink)?;
                }
                Ok(Reply::Done(Ok(()))) => break,
                Ok(Reply::Done(Err(e))) => return Err(e),
                Err(_) => return Err(Error::io("serve: inference worker stopped")),
            }
        }
        if !pending.is_empty() {
            sink(&String::from_utf8_lossy(&pending))?;
        }
        Ok(())
    }
}

/// `pending` のうち有効な UTF-8 の接頭辞を `sink` へ流し、未完の末尾は残す。
///
/// 不完全な末尾（文字の途中）は次のトークンに持ち越す。不正なバイト列は
/// U+FFFD に置き換えて進める（デコードが止まらないようにする）。
fn flush_utf8(
    pending: &mut Vec<u8>,
    sink: &mut dyn FnMut(&str) -> Result<(), Error>,
) -> Result<(), Error> {
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                if !s.is_empty() {
                    sink(s)?;
                }
                pending.clear();
                return Ok(());
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let invalid = e.error_len();
                if valid > 0 {
                    let s = std::str::from_utf8(&pending[..valid]).expect("valid prefix");
                    sink(s)?;
                    pending.drain(..valid);
                    continue;
                }
                if invalid.is_some() {
                    sink("\u{FFFD}")?;
                    pending.remove(0);
                    continue;
                }
                return Ok(());
            }
        }
    }
}

/// 起動したモデルの概要。
struct ModelInfo {
    vocab_size: usize,
    num_parameters: usize,
}

fn start(
    model_dir: &Path,
    addr: &str,
    defaults: &ServeDefaults,
    options: &InferenceOptions,
) -> Result<(RunningServer, ModelInfo), Error> {
    if defaults.max_tokens == 0 {
        return Err(Error::invalid_argument("serve: max_tokens must be > 0"));
    }
    if !defaults.temperature.is_finite() || defaults.temperature < 0.0 {
        return Err(Error::invalid_argument(
            "serve: temperature must be finite and >= 0",
        ));
    }
    let LoadedModel {
        graph,
        lm,
        tokenizer,
        num_parameters,
    } = load_model(model_dir)?;
    let quantized = match options.quantized {
        Some(mode) => Some(match mode {
            QuantizedMode::I8 => lm.quantize(&graph)?,
            QuantizedMode::I4 => lm.quantize_i4(&graph)?,
        }),
        None => None,
    };
    let backend = SelectedBackend::new(options.backend)?;
    let info = ModelInfo {
        vocab_size: tokenizer.vocab_size(),
        num_parameters,
    };
    let max_seq_len = lm.config().max_seq_len;
    // 量子化推論はバッチ非対応なので、そのときは runner を作らない。
    let runner = if quantized.is_some() {
        None
    } else {
        Some(BatchRunner::with_limits(
            &graph,
            &lm,
            MAX_BATCH,
            MAX_PREFIX_ENTRIES,
            MAX_PREFILL_TOKENS,
        )?)
    };
    let worker = Worker {
        state: State {
            graph,
            lm,
            backend,
            quantized,
        },
        runner,
        jobs: HashMap::new(),
        next_id: 0,
    };
    let (jobs_tx, jobs_rx) = mpsc::sync_channel(MAX_QUEUED_JOBS);
    std::thread::Builder::new()
        .name("nexyra-serve-worker".into())
        .spawn(move || worker.run(jobs_rx))
        .map_err(|e| Error::io(format!("serve worker: {e}")))?;
    let completer = ModelCompleter {
        jobs: Mutex::new(jobs_tx),
        tokenizer: Arc::new(tokenizer),
        max_seq_len,
        defaults: defaults.clone(),
        counter: AtomicU64::new(0),
    };
    let server = Server::bind(addr, completer)?;
    Ok((server, info))
}

/// `model_dir` のモデルを読み込み、`addr` で API サーバーを起動して返す。
///
/// `addr` にポート 0 を指定すると空きポートが割り当てられる
/// （[`RunningServer::addr`] で取得）。返された [`RunningServer`] を Drop
/// または `shutdown` するまで待ち受ける。通常の `f32` 推論を使う。
///
/// # Errors
///
/// モデルファイルの欠落・破損、`defaults` の不正値、bind の失敗。
pub fn start_server(
    model_dir: &Path,
    addr: &str,
    defaults: &ServeDefaults,
) -> Result<RunningServer, Error> {
    start_server_with(model_dir, addr, defaults, &InferenceOptions::default())
}

/// [`start_server`] と同じだが、量子化の有無と実行バックエンドを指定できる。
///
/// `options.quantized` が `Some` のときはモデルをその場で量子化する。
/// `backend` に Vulkan を指定して利用できなければエラーを返す。
pub fn start_server_with(
    model_dir: &Path,
    addr: &str,
    defaults: &ServeDefaults,
    options: &InferenceOptions,
) -> Result<RunningServer, Error> {
    start(model_dir, addr, defaults, options).map(|(s, _)| s)
}

/// [`start_server`] で起動し、概要を 1 行 `out` に書いてから（通常は永久に）待機する。
///
/// 停止はプロセスの終了による（Ctrl-C のハンドリングはしない）。
///
/// # Errors
///
/// [`start_server`] のエラー、または `out` への書き込み失敗（[`CliError::Runtime`]）。
pub fn run_serve(args: &ServeArgs, out: &mut dyn Write) -> Result<(), CliError> {
    let (server, info) = start(
        &args.model,
        &args.addr,
        &ServeDefaults::from(args),
        &InferenceOptions::from(args),
    )?;
    writeln!(
        out,
        "serving vocab: {}, parameters: {}, listening on http://{}",
        info.vocab_size,
        info.num_parameters,
        server.addr()
    )
    .and_then(|()| out.flush())
    .map_err(|e| CliError::Runtime(Error::io(format!("stdout: {e}"))))?;
    loop {
        std::thread::park();
    }
}
