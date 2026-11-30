//! Nexyra Protocol の TCP トランスポート。
//!
//! 1 接続 = 1 本の TCP ストリームとして、[`Frame`] の送受信だけを担当する。
//! 多重化・フロー制御はフレームの `stream` と `flags` を使う上位層の責務で、
//! ここではフレーム境界の復元とタイムアウトだけを扱う。

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

use nexyra_core::{Error, Result};

use crate::{Frame, FrameDecoder};

/// 受信バッファの 1 回の読み取りサイズ。
const READ_CHUNK: usize = 16 * 1024;

/// フレームを送受信する TCP 接続。
#[derive(Debug)]
pub struct Connection {
    stream: TcpStream,
    decoder: FrameDecoder,
}

impl Connection {
    /// 接続済みのストリームを包む。Nagle を無効化する。
    pub fn new(stream: TcpStream) -> Result<Self> {
        stream
            .set_nodelay(true)
            .map_err(|e| Error::io(format!("tcp nodelay: {e}")))?;
        Ok(Self {
            stream,
            decoder: FrameDecoder::new(),
        })
    }

    /// `addr`（`host:port`）へ接続する。各候補アドレスを `timeout` で順に試す。
    pub fn connect(addr: &str, timeout: Duration) -> Result<Self> {
        if timeout.is_zero() {
            return Err(Error::invalid_argument(
                "tcp timeout must be greater than 0",
            ));
        }
        let addrs: Vec<SocketAddr> = addr
            .to_socket_addrs()
            .map_err(|e| Error::io(format!("resolve {addr}: {e}")))?
            .collect();
        if addrs.is_empty() {
            return Err(Error::invalid_argument(format!("no addresses for {addr}")));
        }
        let mut last = None;
        for socket in addrs {
            match TcpStream::connect_timeout(&socket, timeout) {
                Ok(stream) => return Self::new(stream),
                Err(e) => last = Some(e),
            }
        }
        Err(Error::io(format!(
            "connect {addr}: {}",
            last.map_or_else(|| "failed".to_string(), |e| e.to_string())
        )))
    }

    /// 相手側のアドレス。
    pub fn peer_addr(&self) -> Result<SocketAddr> {
        self.stream
            .peer_addr()
            .map_err(|e| Error::io(format!("peer_addr: {e}")))
    }

    /// 読み取りタイムアウトを設定する。`None` で無期限。
    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> Result<()> {
        self.stream
            .set_read_timeout(timeout)
            .map_err(|e| Error::io(format!("set_read_timeout: {e}")))
    }

    /// 書き込みタイムアウトを設定する。`None` で無期限。
    pub fn set_write_timeout(&self, timeout: Option<Duration>) -> Result<()> {
        self.stream
            .set_write_timeout(timeout)
            .map_err(|e| Error::io(format!("set_write_timeout: {e}")))
    }

    /// 1 フレームを送る。
    pub fn send(&mut self, frame: &Frame) -> Result<()> {
        let bytes = frame.encode()?;
        self.stream
            .write_all(&bytes)
            .and_then(|()| self.stream.flush())
            .map_err(|e| Error::io(format!("tcp write: {e}")))
    }

    /// 1 フレームを受信する。接続が閉じられたらエラー。
    pub fn recv(&mut self) -> Result<Frame> {
        loop {
            if let Some(frame) = self.decoder.next_frame()? {
                return Ok(frame);
            }
            let mut chunk = [0u8; READ_CHUNK];
            match self.stream.read(&mut chunk) {
                Ok(0) => {
                    return Err(Error::io("tcp connection closed"));
                }
                Ok(n) => {
                    self.decoder.push(&chunk[..n])?;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => {
                    return Err(Error::io(format!("tcp read: {e}")));
                }
            }
        }
    }

    /// 復号待ちのバイト数（部分受信しているフレーム）。
    pub fn buffered(&self) -> usize {
        self.decoder.buffered()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Frame, MessageType};
    use std::net::TcpListener;
    use std::thread;

    fn pair() -> (Connection, Connection) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = thread::spawn(move || {
            Connection::connect(&addr.to_string(), Duration::from_secs(5)).unwrap()
        });
        let (server_stream, _) = listener.accept().unwrap();
        let server = Connection::new(server_stream).unwrap();
        (client.join().unwrap(), server)
    }

    #[test]
    fn send_recv_roundtrip_both_ways() {
        let (mut client, mut server) = pair();
        for (kind, size) in [
            (MessageType::Hello, 0usize),
            (MessageType::Ping, 1),
            (MessageType::TensorChunk, 4096),
            (MessageType::TensorChunk, 1024 * 1024),
        ] {
            let payload = vec![0xABu8; size];
            let frame = Frame::new(kind, 3, payload).unwrap();
            client.send(&frame).unwrap();
            assert_eq!(server.recv().unwrap(), frame);

            let reply = Frame::new(MessageType::Pong, 3, vec![1, 2, 3]).unwrap();
            server.send(&reply).unwrap();
            assert_eq!(client.recv().unwrap(), reply);
        }
    }

    #[test]
    fn closed_connection_is_error() {
        let (mut client, server) = pair();
        drop(server);
        assert!(client.recv().is_err());
    }

    #[test]
    fn read_timeout_is_error() {
        let (mut client, _server) = pair();
        client
            .set_read_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        assert!(client.recv().is_err());
    }

    #[test]
    fn connect_rejects_bad_input() {
        assert!(Connection::connect("127.0.0.1:0", Duration::ZERO).is_err());
        assert!(Connection::connect("not an address", Duration::from_secs(1)).is_err());
    }
}
