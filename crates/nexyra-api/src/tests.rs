use super::*;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Instant;

struct Fixed(String);

impl Completer for Fixed {
    fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
        Ok(CompletionResponse {
            text: self.0.clone(),
            model: "x".into(),
        })
    }
}

struct Failing;

impl Completer for Failing {
    fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
        Err(Error::invalid_argument("boom \"quoted\""))
    }
}

struct Panicking;

impl Completer for Panicking {
    fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
        panic!("test panic");
    }
}

struct WithMetrics;

impl Completer for WithMetrics {
    fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
        Ok(CompletionResponse {
            text: String::new(),
            model: "x".into(),
        })
    }

    fn metrics(&self) -> Option<String> {
        Some("# TYPE nexyra_test_total counter\nnexyra_test_total 3\n".into())
    }
}

/// 受け取った引数をそのまま JSON で返す Completer。
struct Inspect;

impl Completer for Inspect {
    fn complete(&self, r: &CompletionRequest) -> Result<CompletionResponse> {
        Ok(CompletionResponse {
            text: format!(
                "{}|{}|{}|{}|{}",
                r.prompt,
                r.max_tokens,
                r.temperature,
                r.priority,
                r.request_id.as_deref().unwrap_or("-")
            ),
            model: "x".into(),
        })
    }
}

struct Resp {
    status: u16,
    head: String,
    body: String,
}

fn raw(addr: SocketAddr, request: &[u8]) -> Resp {
    raw_with(addr, request, false)
}

fn raw_with(addr: SocketAddr, request: &[u8], half_close: bool) -> Resp {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(request).unwrap();
    if half_close {
        s.shutdown(std::net::Shutdown::Write).unwrap();
    }
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    let text = String::from_utf8(buf).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").expect("response has head/body");
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    Resp {
        status,
        head: head.to_string(),
        body: body.to_string(),
    }
}

fn post(addr: SocketAddr, path: &str, body: &str) -> Resp {
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    raw(addr, req.as_bytes())
}

fn get(addr: SocketAddr, path: &str) -> Resp {
    raw(
        addr,
        format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes(),
    )
}

fn delete(addr: SocketAddr, path: &str) -> Resp {
    raw(
        addr,
        format!("DELETE {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes(),
    )
}

/// `cancel` された ID を記録する Completer。
struct Cancellable;

impl Completer for Cancellable {
    fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        Ok(CompletionResponse {
            text: req.request_id.clone().unwrap_or_default(),
            model: "x".into(),
        })
    }

    fn cancel(&self, request_id: &str) -> Result<()> {
        if request_id == "boom" {
            return Err(Error::invalid_argument("cannot cancel"));
        }
        Ok(())
    }
}

fn start(c: impl Completer + 'static) -> RunningServer {
    Server::bind("127.0.0.1:0", c).unwrap()
}

fn start_with_token(c: impl Completer + 'static, token: &str) -> RunningServer {
    Server::bind_with_config("127.0.0.1:0", c, ApiConfig::with_token(token).unwrap()).unwrap()
}

/// 1 レスポンス分だけ読む（Content-Length を使う）。
fn read_one(s: &mut TcpStream) -> String {
    let mut head = Vec::new();
    let mut b = [0u8; 1];
    loop {
        s.read_exact(&mut b).unwrap();
        head.push(b[0]);
        if head.ends_with(b"\r\n\r\n") {
            break;
        }
    }
    let text = String::from_utf8(head.clone()).unwrap();
    let len: usize = text
        .lines()
        .find_map(|l| l.strip_prefix("Content-Length: "))
        .unwrap()
        .parse()
        .unwrap();
    let mut body = vec![0u8; len];
    s.read_exact(&mut body).unwrap();
    let mut out = text;
    out.push_str(&String::from_utf8(body).unwrap());
    out
}

fn is_error_json(r: &Resp) {
    let j = Json::parse(&r.body).unwrap();
    assert!(
        j.get("error").and_then(|e| e.get("message")).is_some(),
        "{}",
        r.body
    );
}

#[test]
fn get_models() {
    let s = start(Fixed("a".into()));
    let r = get(s.addr(), "/v1/models");
    assert_eq!(r.status, 200);
    assert!(r
        .head
        .to_ascii_lowercase()
        .contains("content-type: application/json"));
    assert!(r.head.contains("Connection: close"));
    assert_eq!(
        r.body,
        r#"{"object":"list","data":[{"id":"nexyra-kotova","object":"model","owned_by":"nexyra"}]}"#
    );
    let j = Json::parse(&r.body).unwrap();
    assert_eq!(j.get("object").and_then(Json::as_str), Some("list"));
}

#[test]
fn get_health_and_query_string() {
    let s = start(Fixed("a".into()));
    let r = get(s.addr(), "/health?x=1");
    assert_eq!(r.status, 200);
    assert_eq!(r.body, r#"{"status":"ok"}"#);
}

#[test]
fn metrics_endpoint_is_opt_in() {
    let s = start(Fixed("a".into()));
    let r = get(s.addr(), "/metrics");
    assert_eq!(r.status, 404);
    is_error_json(&r);

    let s = start(WithMetrics);
    let r = get(s.addr(), "/metrics");
    assert_eq!(r.status, 200);
    assert!(
        r.head
            .to_ascii_lowercase()
            .contains("content-type: text/plain"),
        "{}",
        r.head
    );
    assert!(r.body.contains("nexyra_test_total 3"), "{}", r.body);

    // GET 以外は 405。
    let r = post(s.addr(), "/metrics", "{}");
    assert_eq!(r.status, 405);
}

#[test]
fn completions_ok_and_content_length_matches() {
    let s = start(Fixed("ok".into()));
    let r = post(
        s.addr(),
        "/v1/completions",
        r#"{"prompt":"hi","max_tokens":5,"temperature":0.7,"stream":false}"#,
    );
    assert_eq!(r.status, 200);
    let cl: usize = r
        .head
        .lines()
        .find_map(|l| l.strip_prefix("Content-Length: "))
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(cl, r.body.len());
    let j = Json::parse(&r.body).unwrap();
    assert_eq!(
        j.get("object").and_then(Json::as_str),
        Some("text_completion")
    );
    assert!(j
        .get("id")
        .and_then(Json::as_str)
        .unwrap()
        .starts_with("cmpl-"));
    assert!(j.get("created").and_then(Json::as_f64).unwrap() > 1.0e9);
    assert_eq!(j.get("model").and_then(Json::as_str), Some("nexyra-kotova"));
    let Some(Json::Array(choices)) = j.get("choices") else {
        panic!("choices")
    };
    assert_eq!(choices[0].get("text").and_then(Json::as_str), Some("ok"));
    assert_eq!(choices[0].get("index").and_then(Json::as_f64), Some(0.0));
    assert_eq!(
        choices[0].get("finish_reason").and_then(Json::as_str),
        Some("stop")
    );
    assert_eq!(
        j.get("usage")
            .and_then(|u| u.get("total_tokens"))
            .and_then(Json::as_f64),
        Some(0.0)
    );
}

#[test]
fn response_escapes_strings() {
    let text = "He said \"hi\"\nline2\\ tab\t 日本語 😀 \u{01}";
    let s = start(Fixed(text.into()));
    let r = post(s.addr(), "/v1/completions", r#"{"prompt":"p"}"#);
    assert_eq!(r.status, 200);
    assert!(r.body.contains("\\\"hi\\\"") && r.body.contains("\\n") && r.body.contains("\\u0001"));
    assert!(!r.body.contains('\n'));
    let j = Json::parse(&r.body).unwrap();
    let Some(Json::Array(c)) = j.get("choices") else {
        panic!()
    };
    assert_eq!(c[0].get("text").and_then(Json::as_str), Some(text));
}

#[test]
fn request_defaults_and_unicode_prompt() {
    let s = start(Inspect);
    let r = post(s.addr(), "/v1/completions", r#"{"prompt":"日😀\"q\"\n"}"#);
    assert_eq!(r.status, 200);
    let j = Json::parse(&r.body).unwrap();
    let Some(Json::Array(c)) = j.get("choices") else {
        panic!()
    };
    assert_eq!(
        c[0].get("text").and_then(Json::as_str),
        Some("日😀\"q\"\n|16|0|0|-")
    );
    // 生の UTF-8 と null のデフォルト扱い。
    let r = post(
        s.addr(),
        "/v1/completions",
        r#"{"prompt":"絵😀","max_tokens":null,"temperature":1.5}"#,
    );
    assert!(r.body.contains("絵😀|16|1.5|0|-"), "{}", r.body);
}

#[test]
fn priority_is_parsed_and_validated() {
    let s = start(Inspect);
    let r = post(
        s.addr(),
        "/v1/completions",
        r#"{"prompt":"a","priority":7}"#,
    );
    assert_eq!(r.status, 200);
    assert!(r.body.contains("|16|0|7|-"), "{}", r.body);

    let r = post(
        s.addr(),
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"priority":9}"#,
    );
    assert_eq!(r.status, 200);
    assert!(r.body.contains("|16|0|9|-"), "{}", r.body);

    for body in [
        r#"{"prompt":"a","priority":-1}"#,
        r#"{"prompt":"a","priority":256}"#,
        r#"{"prompt":"a","priority":1.5}"#,
        r#"{"prompt":"a","priority":"high"}"#,
    ] {
        let r = post(s.addr(), "/v1/completions", body);
        assert_eq!(r.status, 400, "body {body}");
        is_error_json(&r);
    }
}

#[test]
fn cancel_endpoint_calls_the_completer() {
    let s = start(Cancellable);
    let r = delete(s.addr(), "/v1/requests/abc");
    assert_eq!(r.status, 200);
    assert!(r.body.contains(r#""id":"abc""#), "{}", r.body);
    assert!(r.body.contains(r#""cancelled":true"#), "{}", r.body);

    // Completer が返したエラーは 500。
    let r = delete(s.addr(), "/v1/requests/boom");
    assert_eq!(r.status, 500);
    is_error_json(&r);

    // 空 ID は 400、GET は 405。
    let r = delete(s.addr(), "/v1/requests/");
    assert_eq!(r.status, 400);
    let r = get(s.addr(), "/v1/requests/abc");
    assert_eq!(r.status, 405);
    assert!(r.head.contains("Allow: DELETE"), "{}", r.head);
}

#[test]
fn request_id_is_validated_and_passed_through() {
    let s = start(Cancellable);
    let r = post(
        s.addr(),
        "/v1/completions",
        r#"{"prompt":"a","request_id":"req-1"}"#,
    );
    assert_eq!(r.status, 200);
    assert!(r.body.contains("req-1"), "{}", r.body);

    for body in [
        r#"{"prompt":"a","request_id":""}"#,
        r#"{"prompt":"a","request_id":123}"#,
        r#"{"prompt":"a","request_id":"0123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789"}"#,
    ] {
        let r = post(s.addr(), "/v1/completions", body);
        assert_eq!(r.status, 400, "body {body}");
        is_error_json(&r);
    }
}

#[test]
fn unknown_path_404() {
    let s = start(Fixed("a".into()));
    let r = get(s.addr(), "/nope");
    assert_eq!(r.status, 404);
    is_error_json(&r);
}

#[test]
fn wrong_method_405_with_allow() {
    let s = start(Fixed("a".into()));
    let r = get(s.addr(), "/v1/completions");
    assert_eq!(r.status, 405);
    assert!(r.head.contains("Allow: POST"));
    is_error_json(&r);
    let r = post(s.addr(), "/v1/models", "{}");
    assert_eq!(r.status, 405);
    assert!(r.head.contains("Allow: GET"));
}

#[test]
fn invalid_json_400() {
    let s = start(Fixed("a".into()));
    for body in ["{", "not json", "[]", "\"x\"", r#"{"prompt":"\ud800"}"#, ""] {
        let r = post(s.addr(), "/v1/completions", body);
        assert_eq!(r.status, 400, "body {body:?}");
        is_error_json(&r);
    }
    // 不正 UTF-8
    let mut req = b"POST /v1/completions HTTP/1.1\r\nContent-Length: 3\r\n\r\n".to_vec();
    req.extend_from_slice(&[b'{', 0xff, b'}']);
    assert_eq!(raw(s.addr(), &req).status, 400);
}

#[test]
fn missing_content_length_400() {
    let s = start(Fixed("a".into()));
    let r = raw(
        s.addr(),
        b"POST /v1/completions HTTP/1.1\r\nHost: x\r\n\r\n",
    );
    assert_eq!(r.status, 400);
    is_error_json(&r);
}

#[test]
fn chunked_and_bad_content_length_400() {
    let s = start(Fixed("a".into()));
    let r = raw(
        s.addr(),
        b"POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
    );
    assert_eq!(r.status, 400);
    for cl in ["abc", "-1", "+3", "1 2", ""] {
        let req = format!("POST /v1/completions HTTP/1.1\r\nContent-Length: {cl}\r\n\r\n{{}}");
        assert_eq!(raw(s.addr(), req.as_bytes()).status, 400, "cl {cl:?}");
    }
    let r = raw(
        s.addr(),
        b"POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}",
    );
    assert_eq!(r.status, 400);
}

#[test]
fn malformed_requests_400() {
    let s = start(Fixed("a".into()));
    assert_eq!(raw(s.addr(), b"garbage\r\n\r\n").status, 400);
    assert_eq!(raw(s.addr(), b"GET / HTTP/2.0\r\n\r\n").status, 400);
    assert_eq!(
        raw(s.addr(), b"GET /health HTTP/1.1\r\nbad header\r\n\r\n").status,
        400
    );
    // ボディ途中で切断されても、サーバーは落ちずに次の接続を処理できる。
    let truncated = b"POST /v1/completions HTTP/1.1\r\nContent-Length: 50\r\n\r\n{";
    assert_eq!(raw_with(s.addr(), truncated, true).status, 400);
    assert_eq!(get(s.addr(), "/health").status, 200);
}

#[test]
fn body_too_large_413() {
    let s = start(Fixed("a".into()));
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
        http::MAX_BODY + 1
    );
    assert_eq!(raw(s.addr(), req.as_bytes()).status, 413);
    // 上限ちょうどは受理される（prompt 文字列で埋める）。
    let overhead = r#"{"prompt":""}"#.len();
    let body = format!(
        r#"{{"prompt":"{}"}}"#,
        "a".repeat(http::MAX_BODY - overhead)
    );
    assert_eq!(body.len(), http::MAX_BODY);
    assert_eq!(post(s.addr(), "/v1/completions", &body).status, 200);
}

#[test]
fn field_type_validation_400() {
    let s = start(Fixed("a".into()));
    for body in [
        r#"{}"#,
        r#"{"prompt":1}"#,
        r#"{"prompt":null}"#,
        r#"{"prompt":["a"]}"#,
        r#"{"prompt":"a","max_tokens":"5"}"#,
        r#"{"prompt":"a","max_tokens":-1}"#,
        r#"{"prompt":"a","max_tokens":1.5}"#,
        r#"{"prompt":"a","max_tokens":4294967296}"#,
        r#"{"prompt":"a","max_tokens":1e20}"#,
        r#"{"prompt":"a","temperature":"hot"}"#,
        r#"{"prompt":"a","temperature":-0.5}"#,
        r#"{"prompt":"a","temperature":1e300}"#,
    ] {
        let r = post(s.addr(), "/v1/completions", body);
        assert_eq!(r.status, 400, "body {body}");
        is_error_json(&r);
    }
    let r = post(
        s.addr(),
        "/v1/completions",
        r#"{"prompt":"a","max_tokens":4294967295,"temperature":0}"#,
    );
    assert_eq!(r.status, 200);
}

#[test]
fn completer_error_is_500_json() {
    let s = start(Failing);
    let r = post(s.addr(), "/v1/completions", r#"{"prompt":"a"}"#);
    assert_eq!(r.status, 500);
    let j = Json::parse(&r.body).unwrap();
    let msg = j
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(Json::as_str)
        .unwrap();
    assert!(msg.contains("boom \"quoted\""));
}

#[test]
fn completer_panic_is_500_and_server_survives() {
    let s = start(Panicking);
    let r = post(s.addr(), "/v1/completions", r#"{"prompt":"a"}"#);
    assert_eq!(r.status, 500);
    assert_eq!(get(s.addr(), "/health").status, 200);
}

#[test]
fn concurrent_requests() {
    let s = start(Fixed("c".into()));
    let addr = s.addr();
    let hs: Vec<_> = (0..16)
        .map(|_| thread::spawn(move || post(addr, "/v1/completions", r#"{"prompt":"a"}"#).status))
        .collect();
    for h in hs {
        assert_eq!(h.join().unwrap(), 200);
    }
}

#[test]
fn drop_stops_server_promptly() {
    let s = start(Fixed("a".into()));
    let addr = s.addr();
    assert_eq!(get(addr, "/health").status, 200);
    // 何も送らない接続が残っていても Drop は短時間で終わる。
    let _idle = TcpStream::connect(addr).unwrap();
    thread::sleep(Duration::from_millis(50));
    let t = Instant::now();
    drop(s);
    assert!(
        t.elapsed() < Duration::from_secs(3),
        "drop took {:?}",
        t.elapsed()
    );
    assert!(
        TcpStream::connect(addr).is_err(),
        "listener should be closed"
    );
}

#[test]
fn shutdown_method_works() {
    let s = start(Fixed("a".into()));
    let addr = s.addr();
    s.shutdown();
    assert!(TcpStream::connect(addr).is_err());
}

#[test]
fn bind_error_is_reported() {
    assert!(Server::bind("not an address", Fixed("a".into())).is_err());
}

struct Streamer;

impl Completer for Streamer {
    fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
        Ok(CompletionResponse {
            text: "ab".into(),
            model: "x".into(),
        })
    }

    fn complete_stream(
        &self,
        _req: &CompletionRequest,
        sink: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<()> {
        sink("a")?;
        sink("b")?;
        Ok(())
    }
}

struct StreamFail;

impl Completer for StreamFail {
    fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
        Err(Error::invalid_argument("nope"))
    }
}

struct StreamMidFail;

impl Completer for StreamMidFail {
    fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
        Ok(CompletionResponse {
            text: "a".into(),
            model: "x".into(),
        })
    }

    fn complete_stream(
        &self,
        _req: &CompletionRequest,
        sink: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<()> {
        sink("a")?;
        Err(Error::invalid_argument("mid"))
    }
}

/// chunked のボディを復号する（テスト用）。
fn dechunk(mut s: &str) -> String {
    let mut out = String::new();
    loop {
        let (line, rest) = s.split_once("\r\n").expect("chunk size line");
        let n = usize::from_str_radix(line.trim(), 16).expect("hex chunk size");
        if n == 0 {
            break;
        }
        out.push_str(&rest[..n]);
        s = &rest[n + 2..];
    }
    out
}

#[test]
fn stream_sends_sse_events() {
    let s = start(Streamer);
    let r = post(
        s.addr(),
        "/v1/completions",
        r#"{"prompt":"x","stream":true}"#,
    );
    assert_eq!(r.status, 200);
    assert!(r.head.contains("Content-Type: text/event-stream"));
    assert!(r.head.contains("Transfer-Encoding: chunked"));
    let body = dechunk(&r.body);
    assert_eq!(body.matches("data: {").count(), 3, "{body}");
    assert!(body.contains("\"text\":\"a\""), "{body}");
    assert!(body.contains("\"text\":\"b\""), "{body}");
    assert!(body.contains("\"finish_reason\":\"stop\""), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
}

#[test]
fn stream_uses_default_complete_stream_once() {
    let s = start(Fixed("hello".into()));
    let r = post(
        s.addr(),
        "/v1/completions",
        r#"{"prompt":"x","stream":true}"#,
    );
    assert_eq!(r.status, 200);
    let body = dechunk(&r.body);
    assert_eq!(body.matches("\"text\":\"hello\"").count(), 1, "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
}

#[test]
fn stream_error_before_first_chunk_is_500_json() {
    let s = start(StreamFail);
    let r = post(
        s.addr(),
        "/v1/completions",
        r#"{"prompt":"x","stream":true}"#,
    );
    assert_eq!(r.status, 500);
    is_error_json(&r);
}

#[test]
fn stream_error_after_start_is_error_event() {
    let s = start(StreamMidFail);
    let r = post(
        s.addr(),
        "/v1/completions",
        r#"{"prompt":"x","stream":true}"#,
    );
    assert_eq!(r.status, 200);
    let body = dechunk(&r.body);
    assert!(body.contains("\"error\""), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
}

#[test]
fn chat_completion_maps_messages_to_completion() {
    let s = start(Inspect);
    let r = post(
        s.addr(),
        "/v1/chat/completions",
        r#"{"messages":[{"role":"system","content":"be nice"},{"role":"user","content":"hi"}],"max_tokens":5,"temperature":0}"#,
    );
    assert_eq!(r.status, 200);
    assert!(
        r.body.contains(r#""object":"chat.completion""#),
        "{}",
        r.body
    );
    assert!(r.body.contains(r#""role":"assistant""#), "{}", r.body);
    assert!(r.body.contains("be nice\\nhi"), "{}", r.body);
    assert!(r.body.contains("|5|0|0|-"), "{}", r.body);
}

#[test]
fn chat_streaming_uses_chat_chunks() {
    let s = start(Fixed("hello".into()));
    let r = post(
        s.addr(),
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":true}"#,
    );
    assert_eq!(r.status, 200);
    let body = dechunk(&r.body);
    assert!(
        body.contains(r#""object":"chat.completion.chunk""#),
        "{body}"
    );
    assert!(body.contains(r#""content":"hello""#), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
}

#[test]
fn chat_validation_rejects_bad_messages() {
    let s = start(Fixed("a".into()));
    for body in [
        r#"{}"#,
        r#"{"messages":[]}"#,
        r#"{"messages":[{"role":"user"}]}"#,
        r#"{"messages":[{"role":"user","content":1}]}"#,
    ] {
        let r = post(s.addr(), "/v1/chat/completions", body);
        assert_eq!(r.status, 400, "{body}: {}", r.body);
        is_error_json(&r);
    }
}

#[test]
fn stream_field_must_be_boolean() {
    let s = start(Fixed("a".into()));
    let r = post(s.addr(), "/v1/completions", r#"{"prompt":"x","stream":1}"#);
    assert_eq!(r.status, 400);
    is_error_json(&r);
}

#[test]
fn auth_requires_bearer_token() {
    let s = start_with_token(Fixed("a".into()), "secret");
    let addr = s.addr();

    let r = get(addr, "/v1/models");
    assert_eq!(r.status, 401);
    assert!(r.head.contains("WWW-Authenticate: Bearer"));
    is_error_json(&r);

    let r = raw(
        addr,
        b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer wrong\r\n\r\n",
    );
    assert_eq!(r.status, 401);

    let r = raw(
        addr,
        b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer secret\r\n\r\n",
    );
    assert_eq!(r.status, 200);

    // ヘルスチェックは認証不要。
    assert_eq!(get(addr, "/health").status, 200);
}

#[test]
fn keep_alive_serves_two_requests() {
    let s = start(Fixed("a".into()));
    let mut stream = TcpStream::connect(s.addr()).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    for _ in 0..2 {
        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n\r\n")
            .unwrap();
        let response = read_one(&mut stream);
        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
        assert!(response.contains("Connection: keep-alive"), "{response}");
        assert!(response.ends_with(r#"{"status":"ok"}"#), "{response}");
    }
}
