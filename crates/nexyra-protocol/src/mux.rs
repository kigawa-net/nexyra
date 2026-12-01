//! 1 本の TCP 接続上でのストリーム多重化。
//!
//! [`Frame`] の `stream` を使い、複数の論理ストリームを 1 接続に相乗りさせる。
//! 受信側は対象ストリーム以外のフレームをバッファし、後から取り出せる。
//! フロー制御（ウィンドウ）はまだ無く、バッファ上限を超えたらエラーにする。

use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

use nexyra_core::{Error, Result};

use crate::{Connection, Frame, MessageType};

/// 他ストリームのフレームを保持する上限（バイト）。
pub const MAX_BUFFERED_BYTES: usize = 16 * 1024 * 1024;

/// 多重化された接続。ストリーム 0 は予約で使えない。
#[derive(Debug)]
pub struct MuxConnection {
    conn: Connection,
    inbound: BTreeMap<u32, VecDeque<Frame>>,
    buffered_bytes: usize,
}

impl MuxConnection {
    /// 接続を包む。
    pub fn new(conn: Connection) -> Self {
        Self {
            conn,
            inbound: BTreeMap::new(),
            buffered_bytes: 0,
        }
    }

    /// `stream` にフレームを送る。
    pub fn send(
        &mut self,
        stream: u32,
        kind: MessageType,
        payload: impl Into<Vec<u8>>,
    ) -> Result<()> {
        self.send_with_flags(stream, kind, 0, payload)
    }

    /// フラグ付きでフレームを送る。
    pub fn send_with_flags(
        &mut self,
        stream: u32,
        kind: MessageType,
        flags: u16,
        payload: impl Into<Vec<u8>>,
    ) -> Result<()> {
        if stream == 0 {
            return Err(Error::invalid_argument("mux: stream 0 is reserved"));
        }
        let frame = Frame::new(kind, stream, payload)?.with_flags(flags)?;
        self.conn.send(&frame)
    }

    /// `stream` の次のフレームを待つ。他のストリームのフレームは内部にバッファする。
    pub fn recv(&mut self, stream: u32) -> Result<Frame> {
        if stream == 0 {
            return Err(Error::invalid_argument("mux: stream 0 is reserved"));
        }
        if let Some(frame) = self.pop_queued(stream) {
            return Ok(frame);
        }
        loop {
            let frame = self.conn.recv()?;
            if frame.stream == stream {
                return Ok(frame);
            }
            self.buffer(frame)?;
        }
    }

    /// バッファ済みを含め、次に届いたフレームを 1 つ返す。
    ///
    /// 複数のストリームにバッファがある場合は stream ID の小さい方を先に返す
    /// （到着順ではない）。どれも無ければ接続から読む。
    pub fn recv_any(&mut self) -> Result<Frame> {
        if let Some(stream) = self
            .inbound
            .iter()
            .find(|(_, q)| !q.is_empty())
            .map(|(&s, _)| s)
        {
            if let Some(frame) = self.pop_queued(stream) {
                return Ok(frame);
            }
        }
        self.conn.recv()
    }

    /// バッファ済みのフレームがあるストリーム数。
    pub fn buffered_streams(&self) -> usize {
        self.inbound.values().filter(|q| !q.is_empty()).count()
    }

    /// バッファ済みの合計バイト数。
    pub fn buffered_bytes(&self) -> usize {
        self.buffered_bytes
    }

    /// 元の接続を取り出す。バッファ済みフレームは失われる。
    pub fn into_inner(self) -> Connection {
        self.conn
    }

    /// 読み取りタイムアウトを設定する。`None` で無期限。
    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> Result<()> {
        self.conn.set_read_timeout(timeout)
    }

    /// 書き込みタイムアウトを設定する。`None` で無期限。
    pub fn set_write_timeout(&self, timeout: Option<Duration>) -> Result<()> {
        self.conn.set_write_timeout(timeout)
    }

    fn pop_queued(&mut self, stream: u32) -> Option<Frame> {
        let queue = self.inbound.get_mut(&stream)?;
        let frame = queue.pop_front()?;
        self.buffered_bytes -= frame.payload.len();
        Some(frame)
    }

    fn buffer(&mut self, frame: Frame) -> Result<()> {
        let total = self.buffered_bytes.saturating_add(frame.payload.len());
        if total > MAX_BUFFERED_BYTES {
            return Err(Error::Unsupported("mux: receive buffer overflow"));
        }
        self.buffered_bytes = total;
        self.inbound
            .entry(frame.stream)
            .or_default()
            .push_back(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    fn pair() -> (MuxConnection, MuxConnection) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = thread::spawn(move || {
            MuxConnection::new(
                Connection::connect(&addr.to_string(), Duration::from_secs(5)).unwrap(),
            )
        });
        let (stream, _) = listener.accept().unwrap();
        let server = MuxConnection::new(Connection::new(stream).unwrap());
        (client.join().unwrap(), server)
    }

    #[test]
    fn interleaved_streams_are_separated_and_ordered() {
        let (mut a, mut b) = pair();
        a.send(1, MessageType::TensorChunk, b"a1".to_vec()).unwrap();
        a.send(2, MessageType::Ping, b"b1".to_vec()).unwrap();
        a.send(1, MessageType::TensorChunk, b"a2".to_vec()).unwrap();

        assert_eq!(b.recv(2).unwrap().payload, b"b1");
        assert_eq!(b.recv(1).unwrap().payload, b"a1");
        assert_eq!(b.recv(1).unwrap().payload, b"a2");
        assert_eq!(a.buffered_streams(), 0);

        b.send(3, MessageType::Pong, b"p".to_vec()).unwrap();
        assert_eq!(a.recv(3).unwrap().payload, b"p");
    }

    #[test]
    fn recv_any_returns_queued_then_reads() {
        let (mut a, mut b) = pair();
        a.send(2, MessageType::Ping, b"x".to_vec()).unwrap();
        a.send(1, MessageType::Ping, b"y".to_vec()).unwrap();
        // stream 2 を待つ間に stream 1 をバッファする。
        assert_eq!(b.recv(2).unwrap().payload, b"x");
        assert_eq!(b.recv_any().unwrap().stream, 1);
    }

    #[test]
    fn stream_zero_is_rejected() {
        let (mut a, _b) = pair();
        assert!(a.send(0, MessageType::Ping, Vec::new()).is_err());
        assert!(a.recv(0).is_err());
    }
}
