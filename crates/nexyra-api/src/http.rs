//! 最小限の HTTP/1.1 リクエスト読み取りとレスポンス書き出し。

use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// リクエストボディの最大バイト数。
pub const MAX_BODY: usize = 1024 * 1024;
/// リクエスト行とヘッダ部の最大バイト数。
const MAX_HEAD: usize = 16 * 1024;
/// ヘッダの最大個数。
const MAX_HEADERS: usize = 100;
/// リクエスト全体を読み切るまでの期限。
const READ_DEADLINE: Duration = Duration::from_secs(10);
/// 個々の read のタイムアウト（停止フラグを確認する間隔）。
const READ_POLL: Duration = Duration::from_millis(100);

/// パース済みリクエスト。
pub struct Request {
    pub method: String,
    /// クエリ文字列を除いたパス。
    pub path: String,
    pub body: Vec<u8>,
    pub has_content_length: bool,
    /// `Connection: keep-alive` が指定されたか。
    pub keep_alive: bool,
    /// `Authorization` ヘッダ（あれば）。
    pub authorization: Option<String>,
}

/// HTTP レベルのエラー（ステータスとメッセージ）。
pub struct HttpError {
    pub status: u16,
    pub message: String,
}

fn herr(status: u16, message: &str) -> HttpError {
    HttpError {
        status,
        message: message.to_string(),
    }
}

/// ステータスコードの理由句。
pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

fn find_head_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// ストリームから 1 リクエストを読む。
pub fn read_request(stream: &mut TcpStream, stop: &AtomicBool) -> Result<Request, HttpError> {
    let _ = stream.set_read_timeout(Some(READ_POLL));
    let deadline = Instant::now() + READ_DEADLINE;
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];

    // 1 回 read して buf に追記する。EOF は Ok(false)。
    let mut fill = |buf: &mut Vec<u8>| -> Result<bool, HttpError> {
        loop {
            if stop.load(Ordering::Relaxed) {
                return Err(herr(503, "server shutting down"));
            }
            if Instant::now() >= deadline {
                return Err(herr(408, "request timed out"));
            }
            match stream.read(&mut chunk) {
                Ok(0) => return Ok(false),
                Ok(n) => {
                    buf.extend_from_slice(&chunk[..n]);
                    return Ok(true);
                }
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(_) => return Err(herr(400, "connection error")),
            }
        }
    };

    let head_end = loop {
        if let Some(i) = find_head_end(&buf) {
            break i;
        }
        if buf.len() > MAX_HEAD {
            return Err(herr(431, "request header too large"));
        }
        if !fill(&mut buf)? {
            return Err(herr(400, "incomplete request"));
        }
    };
    if head_end > MAX_HEAD {
        return Err(herr(431, "request header too large"));
    }
    let head = std::str::from_utf8(&buf[..head_end])
        .map_err(|_| herr(400, "request header is not valid UTF-8"))?
        .to_string();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(herr(400, "malformed request line"));
    };
    if method.is_empty() || !method.bytes().all(|b| b.is_ascii_uppercase()) {
        return Err(herr(400, "malformed method"));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(herr(400, "unsupported HTTP version"));
    }
    if !target.starts_with('/') {
        return Err(herr(400, "unsupported request target"));
    }
    let path = target.split(['?', '#']).next().unwrap_or("/").to_string();

    let mut content_length: Option<usize> = None;
    let mut keep_alive = false;
    let mut authorization: Option<String> = None;
    let mut count = 0;
    for line in lines {
        count += 1;
        if count > MAX_HEADERS {
            return Err(herr(431, "too many headers"));
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(herr(400, "malformed header"));
        };
        if name.is_empty() || name.bytes().any(|b| b <= b' ' || b == 0x7f) {
            return Err(herr(400, "malformed header name"));
        }
        let value = value.trim_matches([' ', '\t']);
        if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(herr(400, "Transfer-Encoding (chunked) is not supported"));
        }
        if name.eq_ignore_ascii_case("connection") {
            keep_alive = value
                .split(',')
                .any(|part| part.trim().eq_ignore_ascii_case("keep-alive"));
        }
        if name.eq_ignore_ascii_case("authorization") {
            authorization = Some(value.to_string());
        }
        if name.eq_ignore_ascii_case("content-length") {
            if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                return Err(herr(400, "invalid Content-Length"));
            }
            let n: usize = value
                .parse()
                .map_err(|_| herr(413, "request body too large"))?;
            if content_length.is_some_and(|prev| prev != n) {
                return Err(herr(400, "conflicting Content-Length"));
            }
            content_length = Some(n);
        }
    }

    let len = content_length.unwrap_or(0);
    if len > MAX_BODY {
        return Err(herr(413, "request body too large"));
    }
    let body_start = head_end + 4;
    while buf.len() < body_start + len {
        if !fill(&mut buf)? {
            return Err(herr(400, "incomplete request body"));
        }
    }
    Ok(Request {
        method: method.to_string(),
        path,
        body: buf[body_start..body_start + len].to_vec(),
        has_content_length: content_length.is_some(),
        keep_alive,
        authorization,
    })
}

/// レスポンスを書き出す（`Connection: close`）。
pub fn write_response(
    stream: &mut TcpStream,
    status: u16,
    extra_headers: &[(&str, &str)],
    body: &str,
) {
    write_response_conn(stream, status, extra_headers, body, false);
}

/// `keep_alive` を指定してレスポンスを書き出す。
pub fn write_response_conn(
    stream: &mut TcpStream,
    status: u16,
    extra_headers: &[(&str, &str)],
    body: &str,
    keep_alive: bool,
) {
    let connection = if keep_alive { "keep-alive" } else { "close" };
    let content_type = extra_headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map_or("application/json; charset=utf-8", |(_, v)| *v);
    let mut out = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {connection}\r\n",
        reason(status),
        body.len()
    );
    for (k, v) in extra_headers {
        if k.eq_ignore_ascii_case("content-type") {
            continue;
        }
        out.push_str(k);
        out.push_str(": ");
        out.push_str(v);
        out.push_str("\r\n");
    }
    out.push_str("\r\n");
    out.push_str(body);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let _ = stream.write_all(out.as_bytes());
    let _ = stream.flush();
}

/// `200 OK` の chunked ストリーミングレスポンスを開始する。
pub fn start_chunked(stream: &mut TcpStream, content_type: &str) -> std::io::Result<()> {
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

/// chunked の 1 チャンクを書く。
pub fn write_chunk(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(format!("{:x}\r\n", data.len()).as_bytes())?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

/// chunked の終端（0 長チャンク）を書く。
pub fn end_chunks(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()
}
