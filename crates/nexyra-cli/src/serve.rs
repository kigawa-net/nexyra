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
use std::time::{Duration, Instant};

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

/// prefix キャッシュが保持してよい K/V の合計バイト数。長いプロンプトを
/// 多く保持してメモリが膨らむのを防ぐ。
const MAX_PREFIX_BYTES: usize = 64 * 1024 * 1024;

/// 1 ステップで prefill するプロンプトトークン数の上限（長いプロンプトで
/// 他の系列のデコードを止めないための分割）。
const MAX_PREFILL_TOKENS: usize = 64;

/// 待ち行列で待てるステップ数の上限。キューがあふれたときの早めの失敗に使う。
const MAX_QUEUE_STEPS: u32 = 256;

/// 実行中の系列が保持してよい KV cache トークン数の合計上限（バッチトークン予算）。
const MAX_BATCH_TOKENS: usize = 4096;

/// 受理前の取り消し要求を保持する上限（無限に溜めないため）。
const MAX_PENDING_CANCELLATIONS: usize = 1024;

/// アイドル時に新しい依頼と取り消し要求を待つ時間。
const IDLE_POLL: Duration = Duration::from_millis(20);

/// TTFT ヒストグラムの上限（秒）。Prometheus の `histogram_quantile` で
/// p50 / p95 を出せるようにする。
const TTFT_BUCKETS: [f64; 11] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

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

/// サーブ中の生成メトリクス。ワーカーが更新し、`/metrics` で公開する。
#[derive(Debug)]
struct Metrics {
    requests: AtomicU64,
    completed: AtomicU64,
    failed: AtomicU64,
    cancelled: AtomicU64,
    expired: AtomicU64,
    prompt_tokens: AtomicU64,
    tokens: AtomicU64,
    steps: AtomicU64,
    /// バッチステップの実行時間の合計（マイクロ秒）。
    step_micros: AtomicU64,
    /// デコード対象の系列が 1 本以上あったステップの実行時間の合計（マイクロ秒）。
    decode_micros: AtomicU64,
    /// バッチ推論で生成したトークン数（量子化経路は含まない）。
    decode_tokens: AtomicU64,
    ttft_count: AtomicU64,
    ttft_micros_sum: AtomicU64,
    /// `TTFT_BUCKETS` に対応する累積カウント。
    ttft_buckets: Vec<AtomicU64>,
    active: AtomicU64,
    prefilling: AtomicU64,
    pending: AtomicU64,
    batch_tokens: AtomicU64,
    /// prefix キャッシュが保持している K/V のバイト数。
    prefix_bytes: AtomicU64,
    prefix_hits: AtomicU64,
    prefix_misses: AtomicU64,
    prefix_reused_tokens: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        let buckets = (0..TTFT_BUCKETS.len()).map(|_| AtomicU64::new(0)).collect();
        Self {
            requests: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            cancelled: AtomicU64::new(0),
            expired: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            tokens: AtomicU64::new(0),
            steps: AtomicU64::new(0),
            step_micros: AtomicU64::new(0),
            decode_micros: AtomicU64::new(0),
            batch_tokens: AtomicU64::new(0),
            ttft_count: AtomicU64::new(0),
            ttft_micros_sum: AtomicU64::new(0),
            ttft_buckets: buckets,
            active: AtomicU64::new(0),
            prefilling: AtomicU64::new(0),
            pending: AtomicU64::new(0),
            decode_tokens: AtomicU64::new(0),
            prefix_bytes: AtomicU64::new(0),
            prefix_hits: AtomicU64::new(0),
            prefix_misses: AtomicU64::new(0),
            prefix_reused_tokens: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
        }
    }
}

impl Metrics {
    fn record_ttft(&self, elapsed: Duration) {
        let micros = elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
        let seconds = micros as f64 / 1_000_000.0;
        self.ttft_count.fetch_add(1, Ordering::Relaxed);
        self.ttft_micros_sum.fetch_add(micros, Ordering::Relaxed);
        for (slot, upper) in self.ttft_buckets.iter().zip(TTFT_BUCKETS.iter()) {
            if seconds <= *upper {
                slot.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn render(&self) -> String {
        let v = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let ttft_sum = v(&self.ttft_micros_sum) as f64 / 1_000_000.0;
        let mut buckets = String::new();
        for (slot, upper) in self.ttft_buckets.iter().zip(TTFT_BUCKETS.iter()) {
            buckets.push_str(&format!(
                "nexyra_serve_ttft_seconds_bucket{{le=\"{upper}\"}} {}\n",
                slot.load(Ordering::Relaxed)
            ));
        }
        buckets.push_str(&format!(
            "nexyra_serve_ttft_seconds_bucket{{le=\"+Inf\"}} {}\n",
            v(&self.ttft_count)
        ));
        format!(
            "\
# HELP nexyra_serve_requests_total Accepted completion requests.
# TYPE nexyra_serve_requests_total counter
nexyra_serve_requests_total {}
# HELP nexyra_serve_responses_total Finished requests by result.
# TYPE nexyra_serve_responses_total counter
nexyra_serve_responses_total{{result=\"ok\"}} {}
nexyra_serve_responses_total{{result=\"error\"}} {}
nexyra_serve_responses_total{{result=\"cancelled\"}} {}
nexyra_serve_responses_total{{result=\"expired\"}} {}
# HELP nexyra_serve_tokens_total Generated tokens.
# TYPE nexyra_serve_tokens_total counter
nexyra_serve_tokens_total {}
# HELP nexyra_serve_prompt_tokens_total Prompt tokens submitted.
# TYPE nexyra_serve_prompt_tokens_total counter
nexyra_serve_prompt_tokens_total {}
# HELP nexyra_serve_steps_total Batched inference steps.
# TYPE nexyra_serve_steps_total counter
nexyra_serve_steps_total {}
# HELP nexyra_serve_step_seconds_total Wall time spent in batched inference steps.
# TYPE nexyra_serve_step_seconds_total counter
nexyra_serve_step_seconds_total {:.6}
# HELP nexyra_serve_decode_seconds_total Wall time spent in steps that decoded tokens.
# TYPE nexyra_serve_decode_seconds_total counter
nexyra_serve_decode_seconds_total {:.6}
# HELP nexyra_serve_tokens_per_second Lifetime average tokens per decode second.
# TYPE nexyra_serve_tokens_per_second gauge
nexyra_serve_tokens_per_second {:.3}
# HELP nexyra_serve_ttft_seconds Time to first token.
# TYPE nexyra_serve_ttft_seconds histogram
{}
nexyra_serve_ttft_seconds_sum {:.6}
nexyra_serve_ttft_seconds_count {}
# HELP nexyra_serve_batch_active Active sequences.
# TYPE nexyra_serve_batch_active gauge
nexyra_serve_batch_active {}
# HELP nexyra_serve_batch_prefilling Sequences in prefill.
# TYPE nexyra_serve_batch_prefilling gauge
nexyra_serve_batch_prefilling {}
# HELP nexyra_serve_batch_pending Queued requests.
# TYPE nexyra_serve_batch_pending gauge
nexyra_serve_batch_pending {}
# HELP nexyra_serve_batch_tokens KV cache tokens held by running and prefilling sequences.
# TYPE nexyra_serve_batch_tokens gauge
nexyra_serve_batch_tokens {}
# HELP nexyra_serve_prefix_bytes K/V bytes held by the prefix cache.
# TYPE nexyra_serve_prefix_bytes gauge
nexyra_serve_prefix_bytes {}
# HELP nexyra_serve_prefix_cache_total Prompt prefix cache lookups.
# TYPE nexyra_serve_prefix_cache_total counter
nexyra_serve_prefix_cache_total{{result=\"hit\"}} {}
nexyra_serve_prefix_cache_total{{result=\"miss\"}} {}
# HELP nexyra_serve_prefix_reused_tokens_total Prompt tokens matched in the prefix cache.
# TYPE nexyra_serve_prefix_reused_tokens_total counter
nexyra_serve_prefix_reused_tokens_total {}
# HELP nexyra_serve_kv_cache_total KV cache pool lookups.
# TYPE nexyra_serve_kv_cache_total counter
nexyra_serve_kv_cache_total{{result=\"hit\"}} {}
nexyra_serve_kv_cache_total{{result=\"miss\"}} {}
",
            v(&self.requests),
            v(&self.completed),
            v(&self.failed),
            v(&self.cancelled),
            v(&self.expired),
            v(&self.tokens),
            v(&self.prompt_tokens),
            v(&self.steps),
            v(&self.step_micros) as f64 / 1_000_000.0,
            v(&self.decode_micros) as f64 / 1_000_000.0,
            {
                let secs = v(&self.decode_micros) as f64 / 1_000_000.0;
                if secs > 0.0 {
                    v(&self.decode_tokens) as f64 / secs
                } else {
                    0.0
                }
            },
            buckets,
            ttft_sum,
            v(&self.ttft_count),
            v(&self.active),
            v(&self.prefilling),
            v(&self.pending),
            v(&self.batch_tokens),
            v(&self.prefix_bytes),
            v(&self.prefix_hits),
            v(&self.prefix_misses),
            v(&self.prefix_reused_tokens),
            v(&self.cache_hits),
            v(&self.cache_misses),
        )
    }
}

/// リクエストから生成に必要な部品を作ったもの。
struct Prepared {
    max_new: usize,
    prompt: Vec<u32>,
    sampler: Sampler,
    priority: u8,
    request_id: Option<String>,
}

/// 生成ワーカーへの依頼。
struct Job {
    /// クライアント指定の ID（あれば取り消しに使う）。
    request_id: Option<String>,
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
    metrics: Arc<Metrics>,
    registry: Arc<Mutex<Registry>>,
}

/// クライアント指定 ID と内部 ID の対応、および取り消し要求。
///
/// HTTP スレッド（[`ModelCompleter::cancel`]）と生成ワーカーの間で共有する。
#[derive(Debug, Default)]
struct Registry {
    /// 外部 `request_id` → 内部 ID。
    ids: HashMap<String, u64>,
    /// 取り消し要求された外部 `request_id`。
    cancelled: Vec<String>,
}

impl Registry {
    fn lock(mutex: &Mutex<Registry>) -> std::sync::MutexGuard<'_, Registry> {
        // パニックで poison されても中身は壊れていない（単なる対応表）。
        mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Worker {
    fn submit(&mut self, job: Job) {
        let Job {
            request_id,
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
        if let Some(name) = &request_id {
            let mut registry = Registry::lock(&self.registry);
            if let Some(pos) = registry.cancelled.iter().position(|s| s == name) {
                // `DELETE` が先に来ていた（または同じ ID の取り消し待ち）。
                registry.cancelled.remove(pos);
                registry.ids.remove(name);
                self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                let _ = reply.send(Reply::Done(Err(Error::invalid_argument(
                    "serve: request was cancelled",
                ))));
                return;
            }
            registry.ids.insert(name.clone(), id);
        }
        let request = BatchRequest {
            id,
            prompt,
            sampler,
            max_new_tokens: max_new,
            eos_token: None,
            stop_on_eos: true,
            priority,
            deadline_steps: Some(MAX_QUEUE_STEPS),
        };
        let runner = self.runner.as_mut().expect("checked above");
        match runner.submit(request) {
            Ok(()) => {
                self.jobs.insert(id, reply);
            }
            Err(e) => {
                if let Some(name) = &request_id {
                    Registry::lock(&self.registry).ids.remove(name);
                }
                self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                let _ = reply.send(Reply::Done(Err(e)));
            }
        }
    }

    /// 外部 `request_id` の取り消し要求を runner に反映し、該当ジョブを失敗させる。
    fn apply_cancellations(&mut self) {
        let ids = {
            let mut registry = Registry::lock(&self.registry);
            if registry.cancelled.is_empty() {
                return;
            }
            let mut ids = Vec::new();
            let mut remaining = Vec::new();
            for name in std::mem::take(&mut registry.cancelled) {
                match registry.ids.remove(&name) {
                    Some(id) => ids.push(id),
                    // まだ受理されていない。submit 側で落とすので覚えておく。
                    None => remaining.push(name),
                }
            }
            registry.cancelled = remaining;
            ids
        };
        if ids.is_empty() {
            return;
        }
        if let Some(runner) = self.runner.as_mut() {
            let n = runner.cancel(&ids);
            self.metrics
                .cancelled
                .fetch_add(n as u64, Ordering::Relaxed);
        }
        for id in ids {
            if let Some(reply) = self.jobs.remove(&id) {
                let _ = reply.send(Reply::Done(Err(Error::invalid_argument(
                    "serve: request was cancelled",
                ))));
            }
        }
    }

    /// 完了・失敗した内部 ID の外部対応を消す。
    fn forget(&self, id: u64) {
        let mut registry = Registry::lock(&self.registry);
        if let Some(name) = registry
            .ids
            .iter()
            .find(|(_, v)| **v == id)
            .map(|(k, _)| k.clone())
        {
            registry.ids.remove(&name);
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
        let metrics = Arc::clone(&self.metrics);
        let state = &mut self.state;
        let Some(model) = &state.quantized else {
            metrics.failed.fetch_add(1, Ordering::Relaxed);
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
                metrics.tokens.fetch_add(1, Ordering::Relaxed);
                let _ = reply.send(Reply::Token(token));
                Ok(())
            },
        );
        let done = match result {
            Ok(_) => {
                metrics.completed.fetch_add(1, Ordering::Relaxed);
                Reply::Done(Ok(()))
            }
            Err(e) => {
                metrics.failed.fetch_add(1, Ordering::Relaxed);
                Reply::Done(Err(e))
            }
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
                    self.metrics.tokens.fetch_add(1, Ordering::Relaxed);
                    self.metrics.decode_tokens.fetch_add(1, Ordering::Relaxed);
                    if let Some(reply) = self.jobs.get(&id) {
                        if reply.send(Reply::Token(token)).is_err() {
                            // 呼び出し側が購読をやめた（切断・sink エラー）。
                            cancelled.push(id);
                        }
                    }
                }
                BatchEvent::Finished { id, .. } => {
                    self.metrics.completed.fetch_add(1, Ordering::Relaxed);
                    self.forget(id);
                    if let Some(reply) = self.jobs.remove(&id) {
                        let _ = reply.send(Reply::Done(Ok(())));
                    }
                }
                BatchEvent::Expired { id, waited } => {
                    self.metrics.expired.fetch_add(1, Ordering::Relaxed);
                    self.forget(id);
                    if let Some(reply) = self.jobs.remove(&id) {
                        let _ = reply.send(Reply::Done(Err(Error::invalid_argument(format!(
                            "serve: request expired after {waited} steps"
                        )))));
                    }
                }
            }
        }
        if !cancelled.is_empty() {
            for id in &cancelled {
                self.forget(*id);
                self.jobs.remove(id);
            }
            if let Some(runner) = self.runner.as_mut() {
                let n = runner.cancel(&cancelled);
                self.metrics
                    .cancelled
                    .fetch_add(n as u64, Ordering::Relaxed);
            }
        }
    }

    /// runner の現在値をゲージとキャッシュ統計に反映する。
    fn publish(&self) {
        let (
            active,
            prefilling,
            pending,
            batch_tokens,
            prefix_bytes,
            prefix_hits,
            prefix_misses,
            prefix_reused,
            cache_hits,
            cache_misses,
        ) = match self.runner.as_ref() {
            Some(runner) => (
                runner.active_len() as u64,
                runner.prefilling_len() as u64,
                runner.pending_len() as u64,
                runner.batch_tokens() as u64,
                runner.prefix_cache().bytes() as u64,
                runner.prefix_cache().hits(),
                runner.prefix_cache().misses(),
                runner.prefix_cache().reused_tokens(),
                runner.cache_pool().hits(),
                runner.cache_pool().misses(),
            ),
            None => (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        };
        self.metrics.active.store(active, Ordering::Relaxed);
        self.metrics.prefilling.store(prefilling, Ordering::Relaxed);
        self.metrics.pending.store(pending, Ordering::Relaxed);
        self.metrics
            .batch_tokens
            .store(batch_tokens, Ordering::Relaxed);
        self.metrics
            .prefix_bytes
            .store(prefix_bytes, Ordering::Relaxed);
        self.metrics
            .prefix_hits
            .store(prefix_hits, Ordering::Relaxed);
        self.metrics
            .prefix_misses
            .store(prefix_misses, Ordering::Relaxed);
        self.metrics
            .prefix_reused_tokens
            .store(prefix_reused, Ordering::Relaxed);
        self.metrics.cache_hits.store(cache_hits, Ordering::Relaxed);
        self.metrics
            .cache_misses
            .store(cache_misses, Ordering::Relaxed);
    }

    /// ステップ失敗時に実行中・待機中の全リクエストを失敗させ、runner を作り直す。
    fn fail_all(&mut self, error: Error) {
        for (_, reply) in self.jobs.drain() {
            let _ = reply.send(Reply::Done(Err(error.clone())));
        }
        Registry::lock(&self.registry).ids.clear();
        let Some(runner) = self.runner.as_ref() else {
            return;
        };
        let fixed_len = runner.fixed_len();
        let max_batch = runner.max_batch();
        let max_prefix = runner.prefix_cache().max_entries();
        let max_prefix_bytes = runner.max_prefix_bytes();
        let max_prefill = runner.max_prefill_tokens();
        let max_tokens = runner.max_batch_tokens();
        self.state.graph.truncate(fixed_len);
        self.runner = Some(
            BatchRunner::with_prefix_bytes(
                &self.state.graph,
                &self.state.lm,
                max_batch,
                max_prefix,
                max_prefix_bytes,
                max_prefill,
                max_tokens,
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
            self.publish();
            self.apply_cancellations();
            let idle = match self.runner.as_ref() {
                Some(runner) => runner.is_idle(),
                None => true,
            };
            if idle {
                // 取り消し要求だけで起きられるよう、短いタイムアウトで待つ。
                match jobs.recv_timeout(IDLE_POLL) {
                    Ok(job) => {
                        self.submit(job);
                        self.publish();
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        self.apply_cancellations();
                        self.publish();
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
            let decoding = match self.runner.as_ref() {
                Some(runner) => runner.active_len() > 0,
                None => false,
            };
            if self.runner.is_some() {
                self.metrics.steps.fetch_add(1, Ordering::Relaxed);
            }
            let started = Instant::now();
            let result = self.step();
            let elapsed = started.elapsed();
            let micros = elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
            self.metrics
                .step_micros
                .fetch_add(micros, Ordering::Relaxed);
            if decoding {
                self.metrics
                    .decode_micros
                    .fetch_add(micros, Ordering::Relaxed);
            }
            match result {
                Ok(events) => self.dispatch(events),
                Err(e) => self.fail_all(e),
            }
            self.publish();
        }
    }
}

struct ModelCompleter {
    jobs: Mutex<mpsc::SyncSender<Job>>,
    tokenizer: Arc<BpeTokenizer>,
    max_seq_len: usize,
    defaults: ServeDefaults,
    counter: AtomicU64,
    metrics: Arc<Metrics>,
    registry: Arc<Mutex<Registry>>,
}

impl ModelCompleter {
    /// リクエストから生成に必要な部品を作る（プロンプトは末尾 `max_seq_len` に切る）。
    fn prepare(&self, req: &CompletionRequest) -> Result<Prepared, Error> {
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
        Ok(Prepared {
            max_new,
            prompt,
            sampler,
            priority: req.priority,
            request_id: req.request_id.clone(),
        })
    }

    fn enqueue(&self, prepared: Prepared, reply: mpsc::Sender<Reply>) -> Result<(), Error> {
        let Prepared {
            max_new,
            prompt,
            sampler,
            priority,
            request_id,
        } = prepared;
        let job = Job {
            request_id,
            prompt,
            sampler,
            max_new,
            priority,
            reply,
        };
        let prompt_tokens = job.prompt.len() as u64;
        let tx = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tx.send(job).map_err(|_| {
            self.metrics.failed.fetch_add(1, Ordering::Relaxed);
            Error::io("serve: inference worker stopped")
        })?;
        self.metrics.requests.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .prompt_tokens
            .fetch_add(prompt_tokens, Ordering::Relaxed);
        Ok(())
    }
}

impl Completer for ModelCompleter {
    fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse, Error> {
        let prepared = self.prepare(req)?;
        let model = nexyra_api::MODEL_ID.to_string();
        if prepared.max_new == 0 {
            return Ok(CompletionResponse {
                text: String::new(),
                model,
            });
        }
        let started = Instant::now();
        let (tx, rx) = mpsc::channel();
        self.enqueue(prepared, tx)?;
        let mut tokens = Vec::new();
        loop {
            match rx.recv() {
                Ok(Reply::Token(token)) => {
                    if tokens.is_empty() {
                        self.metrics.record_ttft(started.elapsed());
                    }
                    tokens.push(token);
                }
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
        let prepared = self.prepare(req)?;
        if prepared.max_new == 0 {
            return Ok(());
        }
        let started = Instant::now();
        let (tx, rx) = mpsc::channel();
        self.enqueue(prepared, tx)?;
        let mut pending: Vec<u8> = Vec::new();
        let mut first = true;
        loop {
            match rx.recv() {
                Ok(Reply::Token(token)) => {
                    if first {
                        self.metrics.record_ttft(started.elapsed());
                        first = false;
                    }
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

    fn metrics(&self) -> Option<String> {
        Some(self.metrics.render())
    }

    fn cancel(&self, request_id: &str) -> Result<(), Error> {
        let mut registry = Registry::lock(&self.registry);
        // 受理前の取り消しも覚えておく（`submit` 側で落とす）。既に完了した ID は
        // 対応が消えているので何もしないが、冪等に成功させる。
        if !registry.cancelled.iter().any(|s| s == request_id)
            && registry.cancelled.len() < MAX_PENDING_CANCELLATIONS
        {
            registry.cancelled.push(request_id.to_string());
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
        Some(BatchRunner::with_prefix_bytes(
            &graph,
            &lm,
            MAX_BATCH,
            MAX_PREFIX_ENTRIES,
            MAX_PREFIX_BYTES,
            MAX_PREFILL_TOKENS,
            MAX_BATCH_TOKENS,
        )?)
    };
    let metrics = Arc::new(Metrics::default());
    let registry = Arc::new(Mutex::new(Registry::default()));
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
        metrics: Arc::clone(&metrics),
        registry: Arc::clone(&registry),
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
        metrics,
        registry,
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
