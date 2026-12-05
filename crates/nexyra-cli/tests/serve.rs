//! train → serve → HTTP の統合テスト。

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use nexyra_api::json::Json;
use nexyra_backend_vulkan::VulkanBackend;
use nexyra_cli::{
    run_train, start_server, start_server_with, InferenceBackend, InferenceOptions, QuantizedMode,
    ServeDefaults, TrainArgs,
};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// 衝突しない一時ディレクトリ。Drop で削除する。
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!("nexyra-serve-test-{}-{n}", std::process::id()));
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
    a.vocab = 256;
    a.hidden = 16;
    a.layers = 1;
    a.heads = 2;
    a.seq_len = 8;
    a.batch = 1;
    a.steps = 3;
    run_train(&a).unwrap();
    out
}

/// `(status, body)` を返す。接続を閉じるまで読む。
fn http(addr: std::net::SocketAddr, request: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    s.write_all(request.as_bytes()).unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let status = raw.split(' ').nth(1).unwrap().parse().unwrap();
    let body = raw
        .split_once("\r\n\r\n")
        .map_or("", |(_, b)| b)
        .to_string();
    (status, body)
}

fn post(addr: std::net::SocketAddr, json: &str) -> (u16, String) {
    http(
        addr,
        &format!(
            "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
            json.len()
        ),
    )
}

fn text_of(body: &str) -> String {
    let j = Json::parse(body).unwrap();
    assert_eq!(
        j.get("object").and_then(Json::as_str),
        Some("text_completion")
    );
    let Some(Json::Array(choices)) = j.get("choices") else {
        panic!("no choices: {body}")
    };
    choices[0]
        .get("text")
        .and_then(Json::as_str)
        .expect("text is a string")
        .to_string()
}

#[test]
fn train_serve_http() {
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let defaults = ServeDefaults {
        max_tokens: 4,
        temperature: 0.0,
        seed: 1,
    };
    let server = start_server(&model, "127.0.0.1:0", &defaults).unwrap();
    let addr = server.addr();

    let (st, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":2}"#);
    assert_eq!(st, 200, "{body}");
    let first = text_of(&body);

    // max_tokens がサーバー既定（4）より大きくても 400 にならず、返る。
    let (st, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":100}"#);
    assert_eq!(st, 200, "{body}");
    let long = text_of(&body);
    // greedy なので短い方は長い方の先頭と一致する（バイト列の切れ目の lossy 変換を除く）。
    assert!(long.len() >= first.len() || long.contains('\u{FFFD}'));

    // greedy は決定的。
    let (_, again) = post(addr, r#"{"prompt":"nexyra","max_tokens":2}"#);
    assert_eq!(text_of(&again), first);

    // サンプリングと、max_seq_len(8) を超えるプロンプト（末尾に切り詰め）。
    let (st, body) = post(
        addr,
        r#"{"prompt":"nexyra","max_tokens":3,"temperature":0.8}"#,
    );
    assert_eq!(st, 200, "{body}");
    text_of(&body);
    let (st, body) = post(
        addr,
        r#"{"prompt":"a much longer prompt than eight tokens"}"#,
    );
    assert_eq!(st, 200, "{body}");
    text_of(&body);

    // max_tokens 0 は生成せず空。
    let (st, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":0}"#);
    assert_eq!(st, 200, "{body}");
    assert_eq!(text_of(&body), "");

    // 空プロンプトは生成側のエラー → 500。
    let (st, _) = post(addr, r#"{"prompt":""}"#);
    assert_eq!(st, 500);

    let (st, body) = http(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("nexyra-kotova"));

    server.shutdown();
}

#[test]
fn start_server_errors() {
    let tmp = TempDir::new();
    let defaults = ServeDefaults::default();
    // モデルが無い。
    assert!(start_server(tmp.path(), "127.0.0.1:0", &defaults).is_err());
    let model = train_small(&tmp);
    // 不正な既定値と bind 失敗。
    let zero = ServeDefaults {
        max_tokens: 0,
        ..ServeDefaults::default()
    };
    assert!(start_server(&model, "127.0.0.1:0", &zero).is_err());
    assert!(start_server(&model, "not-an-addr", &defaults).is_err());
}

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
fn serve_quantized_http() {
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let defaults = ServeDefaults {
        max_tokens: 4,
        temperature: 0.0,
        seed: 1,
    };
    for mode in [QuantizedMode::I8, QuantizedMode::I4] {
        let options = InferenceOptions {
            quantized: Some(mode),
            backend: InferenceBackend::Cpu,
        };
        let server = start_server_with(&model, "127.0.0.1:0", &defaults, &options).unwrap();
        let addr = server.addr();

        let (st, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":2}"#);
        assert_eq!(st, 200, "{body}");
        let first = text_of(&body);

        // greedy は決定的で、通常推論と同じ API 契約を満たす。
        let (_, again) = post(addr, r#"{"prompt":"nexyra","max_tokens":2}"#);
        assert_eq!(text_of(&again), first);

        // ストリーミングでも量子化経路が動く。
        let (status, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":3,"stream":true}"#);
        assert_eq!(status, 200);
        let text = dechunk(&body);
        assert!(text.contains("data: {"), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");

        // max_tokens 0 は生成せず空。
        let (st, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":0}"#);
        assert_eq!(st, 200, "{body}");
        assert_eq!(text_of(&body), "");

        server.shutdown();
    }
}

#[test]
fn serve_f32_with_vulkan_backend() {
    if !VulkanBackend::is_available() {
        return;
    }
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let defaults = ServeDefaults {
        max_tokens: 4,
        temperature: 0.0,
        seed: 1,
    };
    let options = InferenceOptions {
        quantized: None,
        backend: InferenceBackend::Vulkan,
    };
    let server = start_server_with(&model, "127.0.0.1:0", &defaults, &options).unwrap();
    let addr = server.addr();

    let (st, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":2}"#);
    assert_eq!(st, 200, "{body}");
    let first = text_of(&body);
    let (_, again) = post(addr, r#"{"prompt":"nexyra","max_tokens":2}"#);
    assert_eq!(text_of(&again), first);

    let (status, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":3,"stream":true}"#);
    assert_eq!(status, 200);
    assert!(dechunk(&body).ends_with("data: [DONE]\n\n"));

    server.shutdown();
}

#[test]
fn serve_handles_concurrent_requests() {
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let defaults = ServeDefaults {
        max_tokens: 2,
        temperature: 0.0,
        seed: 1,
    };
    let server = start_server(&model, "127.0.0.1:0", &defaults).unwrap();
    let addr = server.addr();

    let (st, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":2}"#);
    assert_eq!(st, 200, "{body}");
    let expected = text_of(&body);

    // 同時接続でも生成ワーカーがバッチで処理し、貪欲生成の結果は変わらない。
    let mut threads = Vec::new();
    for _ in 0..6 {
        threads.push(std::thread::spawn(move || {
            let (st, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":2}"#);
            assert_eq!(st, 200, "{body}");
            text_of(&body)
        }));
    }
    for thread in threads {
        assert_eq!(thread.join().unwrap(), expected);
    }
    server.shutdown();
}

/// Prometheus テキストから `key value` 行の値を取り出す。
fn metric_value(body: &str, key: &str) -> u64 {
    body.lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("metric {key} not found in {body}"))
        .parse()
        .unwrap()
}

/// Prometheus テキストから `key value` 行の浮動小数点値を取り出す。
fn metric_float(body: &str, key: &str) -> f64 {
    body.lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("metric {key} not found in {body}"))
        .parse()
        .unwrap()
}

#[test]
fn serve_exposes_metrics() {
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let defaults = ServeDefaults {
        max_tokens: 3,
        temperature: 0.0,
        seed: 1,
    };
    let server = start_server(&model, "127.0.0.1:0", &defaults).unwrap();
    let addr = server.addr();
    for _ in 0..2 {
        let (st, body) = post(addr, r#"{"prompt":"nexyra","max_tokens":2}"#);
        assert_eq!(st, 200, "{body}");
    }

    let (st, body) = http(
        addr,
        "GET /metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(st, 200, "{body}");
    assert_eq!(metric_value(&body, "nexyra_serve_requests_total"), 2);
    assert_eq!(
        metric_value(&body, "nexyra_serve_responses_total{result=\"ok\"}"),
        2
    );
    assert_eq!(metric_value(&body, "nexyra_serve_tokens_total"), 4);
    assert_eq!(metric_value(&body, "nexyra_serve_ttft_seconds_count"), 2);
    assert_eq!(
        metric_value(&body, "nexyra_serve_ttft_seconds_bucket{le=\"+Inf\"}"),
        2
    );
    assert!(metric_value(&body, "nexyra_serve_prompt_tokens_total") > 0);
    assert!(metric_value(&body, "nexyra_serve_steps_total") > 0);
    assert!(metric_value(&body, "nexyra_serve_prefix_reused_tokens_total") > 0);
    // 完了したプロンプトの K/V が prefix キャッシュに残っている。
    assert!(metric_value(&body, "nexyra_serve_prefix_bytes") > 0);
    // 生成が終わっているので稼働中のトークンは 0。
    assert_eq!(metric_value(&body, "nexyra_serve_batch_tokens"), 0);
    // ステップとデコードの経過時間、および tokens/sec が出ている。
    assert!(metric_float(&body, "nexyra_serve_step_seconds_total") > 0.0);
    assert!(metric_float(&body, "nexyra_serve_decode_seconds_total") > 0.0);
    assert!(metric_float(&body, "nexyra_serve_tokens_per_second") > 0.0);
    server.shutdown();
}

/// 生成ワーカーが処理中のリクエストを `DELETE /v1/requests/{id}` で取り消す。
#[test]
fn serve_cancel_stops_a_request() {
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let defaults = ServeDefaults {
        max_tokens: 16,
        temperature: 0.0,
        seed: 1,
    };
    let server = start_server(&model, "127.0.0.1:0", &defaults).unwrap();
    let addr = server.addr();

    // 長めの生成を開始する（戻りは待たない）。
    let request = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        r#"{"prompt":"nexyra","max_tokens":16,"request_id":"kill-me"}"#.len(),
        r#"{"prompt":"nexyra","max_tokens":16,"request_id":"kill-me"}"#
    );
    let mut conn = TcpStream::connect(addr).unwrap();
    conn.write_all(request.as_bytes()).unwrap();

    // 生成が始まるのを待ってから取り消す。
    std::thread::sleep(Duration::from_millis(20));
    let (status, body) = http(
        addr,
        "DELETE /v1/requests/kill-me HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(status, 200, "{body}");
    assert!(body.contains(r#""cancelled":true"#), "{body}");

    // 接続は閉じる。取り消しが間に合えば 500、完了していれば 200。
    let mut raw = String::new();
    conn.set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let _ = conn.read_to_string(&mut raw);
    assert!(
        raw.contains("HTTP/1.1 200") || raw.contains("HTTP/1.1 500"),
        "{raw}"
    );

    // 完了後の取り消しは冪等に 200。
    let (status, _) = http(
        addr,
        "DELETE /v1/requests/kill-me HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(status, 200);
    server.shutdown();
}

#[test]
fn serve_streams_sse() {
    let tmp = TempDir::new();
    let model = train_small(&tmp);
    let defaults = ServeDefaults {
        max_tokens: 4,
        temperature: 0.0,
        seed: 1,
    };
    let server = start_server(&model, "127.0.0.1:0", &defaults).unwrap();
    let (status, body) = post(
        server.addr(),
        r#"{"prompt":"nexyra","max_tokens":3,"stream":true}"#,
    );
    assert_eq!(status, 200);
    let text = dechunk(&body);
    assert!(text.contains("data: {"), "{text}");
    assert!(text.contains("\"finish_reason\":\"stop\""), "{text}");
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    server.shutdown();
}
