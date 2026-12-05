//! # nexyra-api
//!
//! OpenAI 互換の最小 HTTP API サーバー。外部 crate を使わず、HTTP/1.1 と JSON を自前で扱う。
//!
//! モデルの読み込みや LM との接続はこのクレートでは行わず、[`Completer`] トレイトで抽象化する。
//! 実装は CLI 側などで提供する。
//!
//! 対応エンドポイント: `GET /v1/models`、`POST /v1/completions`、
//! `POST /v1/chat/completions`、`DELETE /v1/requests/{id}`（取り消し）、
//! `GET /health`、`GET /metrics`（実装があれば）。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]

mod http;
pub mod json;

use std::io::ErrorKind;
use std::marker::PhantomData;
use std::net::{SocketAddr, TcpListener};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub use nexyra_core::{Error, Result};

use json::{escape, Json};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-api";

/// API が公開するモデル ID。
pub const MODEL_ID: &str = "nexyra-kotova";

/// 同時に処理する接続数の上限。超過分は 503 で即時に断る。
const MAX_CONNECTIONS: usize = 64;

/// テキスト補完リクエスト。
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionRequest {
    /// プロンプト。
    pub prompt: String,
    /// 生成する最大トークン数。
    pub max_tokens: usize,
    /// サンプリング温度（0.0 は貪欲）。
    pub temperature: f32,
    /// SSE でストリーミングするか。
    pub stream: bool,
    /// 受付の優先度（0..=255、大きいほど先）。省略時は 0。
    ///
    /// OpenAI 互換 API の拡張。バッチ推論の待ち行列で同じ実効優先度なら古い順。
    pub priority: u8,
    /// クライアントが付ける識別子。省略時は `None`。
    ///
    /// `DELETE /v1/requests/{id}` で実行中のリクエストを取り消すときに使う。
    /// 1..=128 バイト。
    pub request_id: Option<String>,
}

/// テキスト補完レスポンス。
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionResponse {
    /// 生成されたテキスト。
    pub text: String,
    /// 使用したモデル名。
    pub model: String,
}

/// API サーバーの設定。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ApiConfig {
    /// 設定すると `Authorization: Bearer <token>` を要求する。`/health` は除外。
    pub auth_token: Option<String>,
}

impl ApiConfig {
    /// トークン付きの設定を作る。空文字はエラー。
    pub fn with_token(token: impl Into<String>) -> Result<Self> {
        let token = token.into();
        if token.is_empty() || token.len() > 1024 {
            return Err(Error::invalid_argument(
                "api: auth token must be 1..=1024 bytes",
            ));
        }
        Ok(Self {
            auth_token: Some(token),
        })
    }

    fn validate(&self) -> Result<()> {
        if let Some(token) = &self.auth_token {
            if token.is_empty() || token.len() > 1024 {
                return Err(Error::invalid_argument(
                    "api: auth token must be 1..=1024 bytes",
                ));
            }
        }
        Ok(())
    }
}

/// 補完を行うバックエンド。複数の接続スレッドから同時に呼ばれる。
pub trait Completer: Send + Sync {
    /// プロンプトを補完する。エラーは HTTP 500 として返される。
    fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse>;

    /// プロンプトを補完し、生成されたテキストを断片ごとに `sink` へ渡す。
    ///
    /// 既定実装は [`Completer::complete`] を呼び、結果を 1 回だけ `sink` に渡す。
    /// トークン単位で配信したい実装はこれを上書きする。
    fn complete_stream(
        &self,
        req: &CompletionRequest,
        sink: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<()> {
        let resp = self.complete(req)?;
        if !resp.text.is_empty() {
            sink(&resp.text)?;
        }
        Ok(())
    }

    /// `request_id` のリクエストの取り消しを要求する。
    ///
    /// 実行中・待機中なら次のステップで止まり、`complete` / `complete_stream` は
    /// [`Error::invalid_argument`] を返す。存在しない・既に完了した ID は `Ok(())`
    /// （冪等）。既定実装は取り消しに非対応で、常に `Ok(())` を返す。
    fn cancel(&self, request_id: &str) -> Result<()> {
        let _ = request_id;
        Ok(())
    }

    /// Prometheus テキスト形式のメトリクスを返す。    ///
    /// 既定は `None` で、`GET /metrics` は 404 になる。実装が `Some` を返すと
    /// `text/plain` でそのまま配信する。認証が有効なサーバーでは `/metrics` も
    /// Bearer 認証の対象になる。
    fn metrics(&self) -> Option<String> {
        None
    }
}

/// HTTP サーバー。[`Server::bind`] で起動する。
pub struct Server<C: Completer> {
    _marker: PhantomData<fn() -> C>,
}

impl<C: Completer + 'static> Server<C> {
    /// `addr` に bind してバックグラウンドで待ち受けを始める。
    ///
    /// ポート 0 を指定すると空きポートが割り当てられる（[`RunningServer::addr`] で取得）。
    pub fn bind(addr: &str, completer: C) -> Result<RunningServer> {
        Self::bind_with_config(addr, completer, ApiConfig::default())
    }

    /// 認証などの設定を指定して起動する。
    pub fn bind_with_config(addr: &str, completer: C, config: ApiConfig) -> Result<RunningServer> {
        config.validate()?;
        let listener =
            TcpListener::bind(addr).map_err(|e| Error::io(format!("bind {addr}: {e}")))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| Error::io(e.to_string()))?;
        let local = listener
            .local_addr()
            .map_err(|e| Error::io(e.to_string()))?;
        let stop = Arc::new(AtomicBool::new(false));
        let completer: Arc<dyn Completer> = Arc::new(completer);
        let config = Arc::new(config);
        let accept_stop = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("nexyra-api-accept".into())
            .spawn(move || accept_loop(&listener, &completer, &accept_stop, &config))
            .map_err(|e| Error::io(e.to_string()))?;
        Ok(RunningServer {
            addr: local,
            stop,
            handle: Some(handle),
        })
    }
}

/// 起動中のサーバー。Drop で待ち受けを止め、全スレッドを join する。
pub struct RunningServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl RunningServer {
    /// 実際に待ち受けているアドレス。
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// 停止を要求して終了を待つ（Drop と同じ。明示的に呼んでもよい）。
    pub fn shutdown(mut self) {
        self.stop_and_join();
    }

    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn accept_loop(
    listener: &TcpListener,
    completer: &Arc<dyn Completer>,
    stop: &Arc<AtomicBool>,
    config: &Arc<ApiConfig>,
) {
    let active = Arc::new(AtomicUsize::new(0));
    let mut handles: Vec<JoinHandle<()>> = Vec::new();
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((mut stream, _)) => {
                // accept した socket が nonblocking を引き継ぐ環境があるため明示する。
                let _ = stream.set_nonblocking(false);
                handles.retain(|h| !h.is_finished());
                if active.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
                    http::write_response(
                        &mut stream,
                        503,
                        &[],
                        &error_body("server busy", "server_error"),
                    );
                    continue;
                }
                active.fetch_add(1, Ordering::SeqCst);
                let completer = Arc::clone(completer);
                let stop = Arc::clone(stop);
                let active_c = Arc::clone(&active);
                let config = Arc::clone(config);
                let spawned =
                    thread::Builder::new()
                        .name("nexyra-api-conn".into())
                        .spawn(move || {
                            handle_connection(&mut stream, completer.as_ref(), &stop, &config);
                            active_c.fetch_sub(1, Ordering::SeqCst);
                        });
                match spawned {
                    Ok(h) => handles.push(h),
                    Err(_) => {
                        active.fetch_sub(1, Ordering::SeqCst);
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(5)),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            // 接続単位の一時的エラー等。ビジーループを避けて継続する。
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
    for h in handles {
        let _ = h.join();
    }
}

fn error_body(message: &str, kind: &str) -> String {
    format!(
        "{{\"error\":{{\"message\":{},\"type\":{}}}}}",
        escape(message),
        escape(kind)
    )
}

fn token_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// `Authorization: Bearer` を検証する。`/health` は認証不要。
fn check_auth(req: &http::Request, config: &ApiConfig) -> Result<()> {
    let Some(token) = &config.auth_token else {
        return Ok(());
    };
    if req.path == "/health" {
        return Ok(());
    }
    let supplied = req.authorization.as_deref().and_then(|value| {
        let (scheme, rest) = value.split_once(' ')?;
        scheme.eq_ignore_ascii_case("bearer").then_some(rest)
    });
    match supplied {
        Some(value) if token_eq(value.as_bytes(), token.as_bytes()) => Ok(()),
        _ => Err(Error::invalid_argument("unauthorized")),
    }
}

fn handle_connection(
    stream: &mut std::net::TcpStream,
    completer: &dyn Completer,
    stop: &AtomicBool,
    config: &ApiConfig,
) {
    loop {
        let req = match http::read_request(stream, stop) {
            Ok(r) => r,
            Err(e) => {
                let kind = if e.status >= 500 {
                    "server_error"
                } else {
                    "invalid_request_error"
                };
                http::write_response(stream, e.status, &[], &error_body(&e.message, kind));
                return;
            }
        };
        let keep_alive = req.keep_alive;
        if check_auth(&req, config).is_err() {
            http::write_response_conn(
                stream,
                401,
                &[("WWW-Authenticate", "Bearer")],
                &error_body("missing or invalid bearer token", "invalid_request_error"),
                keep_alive,
            );
            if keep_alive {
                continue;
            }
            return;
        }
        let (status, headers, body) = if req.path == "/v1/chat/completions" && req.method == "POST"
        {
            match chat_request(&req) {
                Err(m) => (400, Vec::new(), error_body(&m, "invalid_request_error")),
                Ok(creq) if creq.stream => {
                    stream_chat(stream, completer, &creq);
                    return;
                }
                Ok(creq) => chat_reply(completer, &creq),
            }
        } else if req.path == "/v1/completions" && req.method == "POST" {
            match parse_completion_request(&req) {
                Err(m) => (400, Vec::new(), error_body(&m, "invalid_request_error")),
                Ok(creq) if creq.stream => {
                    stream_completions(stream, completer, &creq);
                    return;
                }
                Ok(creq) => completions_reply(completer, &creq),
            }
        } else {
            route(&req, completer)
        };
        http::write_response_conn(stream, status, &headers, &body, keep_alive);
        if !keep_alive {
            return;
        }
    }
}

type Reply = (u16, Vec<(&'static str, &'static str)>, String);

fn bad(status: u16, message: &str) -> Reply {
    let kind = if status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (status, Vec::new(), error_body(message, kind))
}

fn route(req: &http::Request, completer: &dyn Completer) -> Reply {
    let allow = match req.path.as_str() {
        "/v1/models" | "/health" | "/metrics" => "GET",
        "/v1/completions" => "POST",
        "/v1/chat/completions" => "POST",
        p if p.starts_with("/v1/requests/") => "DELETE",
        _ => return bad(404, "not found"),
    };
    if req.method != allow {
        let mut r = bad(405, "method not allowed");
        r.1.push(("Allow", allow));
        return r;
    }
    match req.path.as_str() {
        "/v1/models" => (
            200,
            Vec::new(),
            format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"owned_by\":\"nexyra\"}}]}}",
                escape(MODEL_ID)
            ),
        ),
        "/health" => (200, Vec::new(), "{\"status\":\"ok\"}".to_string()),
        p if p.starts_with("/v1/requests/") => cancellations(req, completer),
        "/metrics" => match completer.metrics() {
            Some(body) => (
                200,
                vec![("Content-Type", "text/plain; version=0.0.4; charset=utf-8")],
                body,
            ),
            None => bad(404, "metrics are not available"),
        },
        _ => completions(req, completer),
    }
}

fn cancellations(req: &http::Request, completer: &dyn Completer) -> Reply {
    let Some(id) = req.path.strip_prefix("/v1/requests/") else {
        return bad(404, "not found");
    };
    if id.is_empty() {
        return bad(400, "'id' is required");
    }
    match completer.cancel(id) {
        Ok(()) => (
            200,
            Vec::new(),
            format!("{{\"id\":{},\"cancelled\":true}}", escape(id)),
        ),
        Err(e) => bad(500, &format!("cancel failed: {e}")),
    }
}

fn parse_priority(json: &Json) -> std::result::Result<u8, String> {
    match json.get("priority") {
        None | Some(Json::Null) => Ok(0),
        Some(Json::Number(n)) => {
            if n.fract() != 0.0 || *n < 0.0 || *n > 255.0 {
                return Err("'priority' must be an integer in 0..=255".into());
            }
            Ok(*n as u8)
        }
        Some(_) => Err("'priority' must be a number".into()),
    }
}

fn parse_request_id(json: &Json) -> std::result::Result<Option<String>, String> {
    match json.get("request_id") {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(s)) if (1..=128).contains(&s.len()) => Ok(Some(s.clone())),
        Some(Json::String(_)) => Err("'request_id' must be 1..=128 bytes".into()),
        Some(_) => Err("'request_id' must be a string".into()),
    }
}

fn parse_completion_request(req: &http::Request) -> std::result::Result<CompletionRequest, String> {
    if !req.has_content_length {
        return Err("Content-Length header is required".into());
    }
    let text = std::str::from_utf8(&req.body).map_err(|_| "body is not valid UTF-8".to_string())?;
    let json = Json::parse(text).map_err(|e| format!("invalid JSON: {e}"))?;
    if !matches!(json, Json::Object(_)) {
        return Err("request body must be a JSON object".into());
    }
    let prompt = match json.get("prompt") {
        Some(Json::String(s)) => s.clone(),
        Some(_) => return Err("'prompt' must be a string".into()),
        None => return Err("'prompt' is required".into()),
    };
    let max_tokens = match json.get("max_tokens") {
        None | Some(Json::Null) => 16,
        Some(Json::Number(n)) => {
            if n.fract() != 0.0 || *n < 0.0 || *n > f64::from(u32::MAX) {
                return Err("'max_tokens' must be an integer in 0..=4294967295".into());
            }
            *n as usize
        }
        Some(_) => return Err("'max_tokens' must be a number".into()),
    };
    let temperature = match json.get("temperature") {
        None | Some(Json::Null) => 0.0,
        Some(Json::Number(n)) => {
            let t = *n as f32;
            if !t.is_finite() || t < 0.0 {
                return Err("'temperature' must be a finite number >= 0".into());
            }
            t
        }
        Some(_) => return Err("'temperature' must be a number".into()),
    };
    let stream = match json.get("stream") {
        None | Some(Json::Null) => false,
        Some(Json::Bool(b)) => *b,
        Some(_) => return Err("'stream' must be a boolean".into()),
    };
    Ok(CompletionRequest {
        prompt,
        max_tokens,
        temperature,
        stream,
        priority: parse_priority(&json)?,
        request_id: parse_request_id(&json)?,
    })
}

fn chat_request(req: &http::Request) -> std::result::Result<CompletionRequest, String> {
    if !req.has_content_length {
        return Err("Content-Length header is required".into());
    }
    let text = std::str::from_utf8(&req.body).map_err(|_| "body is not valid UTF-8".to_string())?;
    let json = Json::parse(text).map_err(|e| format!("invalid JSON: {e}"))?;
    if !matches!(json, Json::Object(_)) {
        return Err("request body must be a JSON object".into());
    }
    let messages = match json.get("messages") {
        Some(Json::Array(items)) if !items.is_empty() => items,
        Some(Json::Array(_)) => return Err("'messages' must not be empty".into()),
        Some(_) => return Err("'messages' must be an array".into()),
        None => return Err("'messages' is required".into()),
    };
    let mut prompt = String::new();
    let mut first = true;
    for message in messages {
        let role = match message.get("role") {
            Some(Json::String(s)) => s.as_str(),
            Some(_) => return Err("message 'role' must be a string".into()),
            None => return Err("message 'role' is required".into()),
        };
        let content = match message.get("content") {
            Some(Json::String(s)) => s.as_str(),
            Some(_) => return Err("message 'content' must be a string".into()),
            None => return Err("message 'content' is required".into()),
        };
        // ベースモデルなので、ロール名は付けず本文を続ける。
        let _ = role;
        if !first {
            prompt.push('\n');
        }
        first = false;
        prompt.push_str(content);
    }

    let max_tokens = match json.get("max_tokens") {
        None | Some(Json::Null) => 16,
        Some(Json::Number(n)) => {
            if n.fract() != 0.0 || *n < 0.0 || *n > f64::from(u32::MAX) {
                return Err("'max_tokens' must be an integer in 0..=4294967295".into());
            }
            *n as usize
        }
        Some(_) => return Err("'max_tokens' must be a number".into()),
    };
    let temperature = match json.get("temperature") {
        None | Some(Json::Null) => 0.0,
        Some(Json::Number(n)) => {
            let t = *n as f32;
            if !t.is_finite() || t < 0.0 {
                return Err("'temperature' must be a finite number >= 0".into());
            }
            t
        }
        Some(_) => return Err("'temperature' must be a number".into()),
    };
    let stream = match json.get("stream") {
        None | Some(Json::Null) => false,
        Some(Json::Bool(b)) => *b,
        Some(_) => return Err("'stream' must be a boolean".into()),
    };
    Ok(CompletionRequest {
        prompt,
        max_tokens,
        temperature,
        stream,
        priority: parse_priority(&json)?,
        request_id: parse_request_id(&json)?,
    })
}

fn next_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("cmpl-{nanos:x}{n:04x}")
}

fn completions(req: &http::Request, completer: &dyn Completer) -> Reply {
    match parse_completion_request(req) {
        Ok(creq) => completions_reply(completer, &creq),
        Err(m) => bad(400, &m),
    }
}

fn completions_reply(completer: &dyn Completer, creq: &CompletionRequest) -> Reply {
    let resp = match catch_unwind(AssertUnwindSafe(|| completer.complete(creq))) {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return bad(500, &format!("completion failed: {e}")),
        Err(_) => return bad(500, "completion failed: internal error"),
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let body = format!(
        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"text\":{},\"index\":0,\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":0,\"completion_tokens\":0,\"total_tokens\":0}}}}",
        escape(&next_id()),
        escape(MODEL_ID),
        escape(&resp.text)
    );
    (200, Vec::new(), body)
}

fn chat_reply(completer: &dyn Completer, creq: &CompletionRequest) -> Reply {
    let resp = match catch_unwind(AssertUnwindSafe(|| completer.complete(creq))) {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return bad(500, &format!("completion failed: {e}")),
        Err(_) => return bad(500, "completion failed: internal error"),
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let body = format!(
        "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":0,\"completion_tokens\":0,\"total_tokens\":0}}}}",
        escape(&next_id()),
        escape(MODEL_ID),
        escape(&resp.text)
    );
    (200, Vec::new(), body)
}

fn sse_chat_event(id: &str, created: u64, text: &str, finish_reason: Option<&str>) -> String {
    let finish = match finish_reason {
        Some(f) => escape(f),
        None => "null".to_string(),
    };
    let delta = if text.is_empty() {
        "{}".to_string()
    } else {
        format!("{{\"content\":{}}}", escape(text))
    };
    format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{finish}}}]}}\n\n",
        escape(id),
        escape(MODEL_ID)
    )
}

fn stream_chat(
    stream: &mut std::net::TcpStream,
    completer: &dyn Completer,
    creq: &CompletionRequest,
) {
    let id = next_id();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let started = std::cell::Cell::new(false);
    let outcome = {
        let mut sink = |delta: &str| -> Result<()> {
            if !started.get() {
                http::start_chunked(stream, "text/event-stream")
                    .map_err(|e| Error::io(format!("sse start: {e}")))?;
                started.set(true);
            }
            http::write_chunk(stream, &sse_chat_event(&id, created, delta, None))
                .map_err(|e| Error::io(format!("sse write: {e}")))
        };
        catch_unwind(AssertUnwindSafe(|| {
            completer.complete_stream(creq, &mut sink)
        }))
    };
    match outcome {
        Ok(Ok(())) => {
            if !started.get() {
                let _ = http::start_chunked(stream, "text/event-stream");
            }
            let _ = http::write_chunk(stream, &sse_chat_event(&id, created, "", Some("stop")));
            let _ = http::write_chunk(stream, "data: [DONE]\n\n");
            let _ = http::end_chunks(stream);
        }
        Ok(Err(e)) => stream_error(stream, started.get(), &format!("completion failed: {e}")),
        Err(_) => stream_error(stream, started.get(), "completion failed: internal error"),
    }
}

/// SSE の 1 イベント（`data: {...}\n\n`）。
fn sse_event(id: &str, created: u64, text: &str, finish_reason: Option<&str>) -> String {
    let finish = match finish_reason {
        Some(f) => escape(f),
        None => "null".to_string(),
    };
    format!(
        "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"text\":{},\"index\":0,\"finish_reason\":{finish}}}]}}\n\n",
        escape(id),
        escape(MODEL_ID),
        escape(text)
    )
}

/// `stream: true` のときの chunked SSE 応答。
///
/// 最初の断片を送る前にエラーになった場合は通常の JSON 500 を返す。
/// 送信開始後のエラーは `data: {"error":...}` を送って終了する（HTTP ステータスは 200 のまま）。
fn stream_completions(
    stream: &mut std::net::TcpStream,
    completer: &dyn Completer,
    creq: &CompletionRequest,
) {
    let id = next_id();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let started = std::cell::Cell::new(false);

    let outcome = {
        let mut sink = |delta: &str| -> Result<()> {
            if !started.get() {
                http::start_chunked(stream, "text/event-stream")
                    .map_err(|e| Error::io(format!("sse start: {e}")))?;
                started.set(true);
            }
            http::write_chunk(stream, &sse_event(&id, created, delta, None))
                .map_err(|e| Error::io(format!("sse write: {e}")))
        };
        catch_unwind(AssertUnwindSafe(|| {
            completer.complete_stream(creq, &mut sink)
        }))
    };

    match outcome {
        Ok(Ok(())) => {
            if !started.get() {
                let _ = http::start_chunked(stream, "text/event-stream");
            }
            let _ = http::write_chunk(stream, &sse_event(&id, created, "", Some("stop")));
            let _ = http::write_chunk(stream, "data: [DONE]\n\n");
            let _ = http::end_chunks(stream);
        }
        Ok(Err(e)) => stream_error(stream, started.get(), &format!("completion failed: {e}")),
        Err(_) => stream_error(stream, started.get(), "completion failed: internal error"),
    }
}

fn stream_error(stream: &mut std::net::TcpStream, started: bool, message: &str) {
    if !started {
        http::write_response(stream, 500, &[], &error_body(message, "server_error"));
        return;
    }
    let _ = http::write_chunk(
        stream,
        &format!("data: {}\n\n", error_body(message, "server_error")),
    );
    let _ = http::write_chunk(stream, "data: [DONE]\n\n");
    let _ = http::end_chunks(stream);
}

#[cfg(test)]
mod tests;
