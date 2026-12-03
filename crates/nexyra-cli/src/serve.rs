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
//! モデル（計算グラフ）は 1 つで、`Mutex` により生成を直列化する。
//! 複数接続は受け付けるが、生成中の他リクエストはロック待ちになる。

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use nexyra_api::{Completer, CompletionRequest, CompletionResponse, RunningServer, Server};
use nexyra_autograd::Graph;
use nexyra_backend_cpu::CpuBackend;
use nexyra_backend_vulkan::VulkanBackend;
use nexyra_compute::QuantizedMatmul;
use nexyra_core::Error;
use nexyra_infer::{CachedGenerator, GenerateConfig, Sampler, SamplingConfig};
use nexyra_lm::{QuantizedTransformerLm, TransformerLm};
use nexyra_tokenizer::BpeTokenizer;

use crate::args::{InferenceBackend, QuantizedMode, ServeArgs};
use crate::error::CliError;
use crate::{generate_quantized_tokens, load_model, LoadedModel};

/// 小さなデモモデルが同じ語句を繰り返すのを抑えるペナルティ。
const REPETITION_PENALTY: f32 = 1.3;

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

struct QuantizedState {
    lm: QuantizedTransformerLm,
    exec: Box<dyn QuantizedMatmul>,
}

struct State {
    graph: Graph,
    lm: TransformerLm,
    tokenizer: BpeTokenizer,
    fixed_len: usize,
    quantized: Option<QuantizedState>,
}

struct ModelCompleter {
    state: Mutex<State>,
    defaults: ServeDefaults,
    counter: AtomicU64,
}

impl ModelCompleter {
    /// ロックを取る。パニックで poison されていても、グラフはどのみち
    /// `fixed_len` まで巻き戻してから使うので回復して続行する。
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Completer for ModelCompleter {
    fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse, Error> {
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
        let model = nexyra_api::MODEL_ID.to_string();
        if max_new == 0 {
            return Ok(CompletionResponse {
                text: String::new(),
                model,
            });
        }

        let mut sampler = Sampler::new(SamplingConfig {
            temperature,
            top_k: None,
            top_p: 1.0,
            seed,
            repetition_penalty: REPETITION_PENALTY,
        })?;

        let mut guard = self.lock();
        let st = &mut *guard;
        let mut prompt = st.tokenizer.encode(&req.prompt)?;
        let max_seq = st.lm.config().max_seq_len;
        if prompt.len() > max_seq {
            prompt.drain(..prompt.len() - max_seq);
        }
        let tokens = if let Some(q) = &st.quantized {
            generate_quantized_tokens(
                &q.lm,
                q.exec.as_ref(),
                &prompt,
                &mut sampler,
                max_new,
                |_| Ok(()),
            )?
        } else {
            // 前回の中断などで残った中間ノードを捨ててから生成器を作る。
            st.graph.truncate(st.fixed_len);
            let mut generator = CachedGenerator::new(&st.graph, &st.lm);
            let result = generator.generate(
                &mut st.graph,
                &CpuBackend::new(),
                &st.lm,
                &prompt,
                &mut sampler,
                &GenerateConfig::new(max_new),
            );
            st.graph.truncate(st.fixed_len);
            result?
        };
        let text = st.tokenizer.decode(&tokens[prompt.len()..])?;
        Ok(CompletionResponse { text, model })
    }

    fn complete_stream(
        &self,
        req: &CompletionRequest,
        sink: &mut dyn FnMut(&str) -> Result<(), Error>,
    ) -> Result<(), Error> {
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
        if max_new == 0 {
            return Ok(());
        }
        let mut sampler = Sampler::new(SamplingConfig {
            temperature,
            top_k: None,
            top_p: 1.0,
            seed,
            repetition_penalty: REPETITION_PENALTY,
        })?;

        let mut guard = self.lock();
        let State {
            graph,
            lm,
            tokenizer,
            fixed_len,
            quantized,
        } = &mut *guard;
        let mut prompt = tokenizer.encode(&req.prompt)?;
        let max_seq = lm.config().max_seq_len;
        if prompt.len() > max_seq {
            prompt.drain(..prompt.len() - max_seq);
        }
        let mut pending: Vec<u8> = Vec::new();
        if let Some(q) = quantized {
            generate_quantized_tokens(
                &q.lm,
                q.exec.as_ref(),
                &prompt,
                &mut sampler,
                max_new,
                |token| {
                    if let Some(bytes) = tokenizer.token_bytes(token) {
                        pending.extend_from_slice(bytes);
                    }
                    flush_utf8(&mut pending, &mut *sink)
                },
            )?;
        } else {
            graph.truncate(*fixed_len);
            let mut generator = CachedGenerator::new(graph, lm);
            let result = generator.generate_stream(
                graph,
                &CpuBackend::new(),
                lm,
                &prompt,
                &mut sampler,
                &GenerateConfig::new(max_new),
                |token| {
                    if let Some(bytes) = tokenizer.token_bytes(token) {
                        pending.extend_from_slice(bytes);
                    }
                    flush_utf8(&mut pending, &mut *sink)
                },
            );
            graph.truncate(*fixed_len);
            result?;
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
        fixed_len,
        num_parameters,
    } = load_model(model_dir)?;
    let quantized = match options.quantized {
        Some(mode) => {
            let model = match mode {
                QuantizedMode::I8 => lm.quantize(&graph)?,
                QuantizedMode::I4 => lm.quantize_i4(&graph)?,
            };
            let exec: Box<dyn QuantizedMatmul> = match options.backend {
                InferenceBackend::Cpu => Box::new(CpuBackend::new()),
                InferenceBackend::Vulkan => Box::new(VulkanBackend::new()?),
            };
            Some(QuantizedState { lm: model, exec })
        }
        None => None,
    };
    let info = ModelInfo {
        vocab_size: tokenizer.vocab_size(),
        num_parameters,
    };
    let completer = ModelCompleter {
        state: Mutex::new(State {
            graph,
            lm,
            tokenizer,
            fixed_len,
            quantized,
        }),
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
