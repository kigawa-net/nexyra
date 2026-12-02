//! TCP 接続を使った [`RingLink`] 実装。
//!
//! 1 ランクは「次のランクへの送信専用の接続」と「前のランクからの受信専用の接続」を
//! 1 本ずつ持つ。全二重の TCP なので、送信と受信は独立に進められる。
//! フレームは `MessageType::Collective` のペイロードに `f32` を並べたもの。

use nexyra_core::{Error, Result};
use nexyra_protocol::{
    decode_f32, encode_f32, recv_tensor_acked, send_tensor_acked_adaptive, CongestionWindow,
    Connection, Frame, MessageType, MuxConnection, TensorMeta, MAX_PAYLOAD,
};

use crate::RingLink;

use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// 送信用と受信用の 2 接続を持つリングリンク。
#[derive(Debug)]
pub struct FrameLink {
    outgoing: Connection,
    incoming: Connection,
}

impl FrameLink {
    /// 送信用・受信用の接続から作る。
    pub fn new(outgoing: Connection, incoming: Connection) -> Self {
        Self { outgoing, incoming }
    }

    /// 送信用の接続。
    pub fn outgoing(&self) -> &Connection {
        &self.outgoing
    }

    /// 受信用の接続。
    pub fn incoming(&self) -> &Connection {
        &self.incoming
    }
}

impl RingLink for FrameLink {
    fn send_next(&mut self, chunk: &[f32]) -> Result<()> {
        let payload = encode_f32(chunk)?;
        let frame = Frame::new(MessageType::Collective, 0, payload)?;
        self.outgoing.send(&frame)
    }

    fn recv_prev(&mut self) -> Result<Vec<f32>> {
        let frame = self.incoming.recv()?;
        if frame.kind != MessageType::Collective {
            return Err(Error::invalid_argument(format!(
                "collective: unexpected message type {:?}",
                frame.kind
            )));
        }
        decode_f32(&frame.payload)
    }
}

/// [`ReliableFrameLink`] の設定。
#[derive(Debug, Clone)]
pub struct ReliableConfig {
    /// ACK 待ちのタイムアウト。
    pub timeout: Duration,
    /// タイムアウト時の再送回数。
    pub max_retries: u32,
    /// 輻輳ウィンドウの初期値（チャンク数）。
    pub initial_window: usize,
    /// 輻輳ウィンドウの最小値。
    pub min_window: usize,
    /// 輻輳ウィンドウの最大値。
    pub max_window: usize,
    /// 1 チャンクのバイト数。
    pub chunk_size: u32,
}

impl Default for ReliableConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(1),
            max_retries: 3,
            initial_window: 4,
            min_window: 1,
            max_window: 64,
            chunk_size: 64 * 1024,
        }
    }
}

/// ACK・再送・輻輳制御つきの [`RingLink`]（WAN 向け）。
///
/// 送信と受信をそれぞれ専用スレッドで動かすため、`send_next` はキューに積むだけで
/// ブロックしない。受信側は `recv_tensor_acked` でチャンクごとに ACK を返し、
/// 送信側は [`CongestionWindow`] を更新しながら再送する。
///
/// 接続は 1 方向ずつ（送信用・受信用）で、それぞれ全二重に使う。
/// スレッドは接続が切れるかチャネルが閉じるまで動き、Drop では join しない。
#[derive(Debug)]
pub struct ReliableFrameLink {
    tx: mpsc::Sender<Vec<f32>>,
    rx: mpsc::Receiver<Vec<f32>>,
}

impl ReliableFrameLink {
    /// 既定の設定で作る。
    pub fn new(outgoing: Connection, incoming: Connection) -> Result<Self> {
        Self::with_config(outgoing, incoming, ReliableConfig::default())
    }

    /// 設定を指定して作る。
    pub fn with_config(
        outgoing: Connection,
        incoming: Connection,
        config: ReliableConfig,
    ) -> Result<Self> {
        if config.timeout.is_zero() {
            return Err(Error::invalid_argument(
                "collective: retry timeout must be greater than 0",
            ));
        }
        if config.chunk_size == 0 || config.chunk_size as usize > MAX_PAYLOAD {
            return Err(Error::invalid_argument(
                "collective: chunk_size must be in 1..=MAX_PAYLOAD",
            ));
        }
        // 設定の検証（範囲外ならここでエラー）。
        CongestionWindow::new(config.initial_window, config.min_window, config.max_window)?;
        let (tx, out_rx) = mpsc::channel::<Vec<f32>>();
        let (in_tx, rx) = mpsc::channel::<Vec<f32>>();
        let send_config = config.clone();
        thread::Builder::new()
            .name("collective-send".into())
            .spawn(move || sender_loop(outgoing, out_rx, send_config))
            .map_err(|e| Error::io(format!("collective send thread: {e}")))?;
        thread::Builder::new()
            .name("collective-recv".into())
            .spawn(move || receiver_loop(incoming, in_tx, config))
            .map_err(|e| Error::io(format!("collective recv thread: {e}")))?;
        Ok(Self { tx, rx })
    }
}

fn f32_bytes(data: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for value in data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn bytes_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(Error::shape(
            "collective: received payload is not a multiple of 4",
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn meta(name: &str, data_len: usize, chunk_size: u32) -> TensorMeta {
    TensorMeta {
        name: name.to_string(),
        dtype: 0,
        shape: vec![(data_len / 4) as u64],
        data_len: data_len as u64,
        chunk_size,
    }
}

fn sender_loop(conn: Connection, rx: mpsc::Receiver<Vec<f32>>, config: ReliableConfig) {
    let mut mux = MuxConnection::new(conn);
    let mut cwnd =
        match CongestionWindow::new(config.initial_window, config.min_window, config.max_window) {
            Ok(c) => c,
            Err(_) => return,
        };
    while let Ok(chunk) = rx.recv() {
        let bytes = f32_bytes(&chunk);
        let meta = meta("collective", bytes.len(), config.chunk_size);
        if send_tensor_acked_adaptive(
            &mut mux,
            1,
            &meta,
            &bytes,
            &mut cwnd,
            config.timeout,
            config.max_retries,
        )
        .is_err()
        {
            return;
        }
    }
}

fn receiver_loop(conn: Connection, tx: mpsc::Sender<Vec<f32>>, _config: ReliableConfig) {
    let mut mux = MuxConnection::new(conn);
    loop {
        let Ok((_, bytes)) = recv_tensor_acked(&mut mux, 1) else {
            return;
        };
        let Ok(chunk) = bytes_f32(&bytes) else {
            return;
        };
        if tx.send(chunk).is_err() {
            return;
        }
    }
}

impl RingLink for ReliableFrameLink {
    fn send_next(&mut self, chunk: &[f32]) -> Result<()> {
        self.tx
            .send(chunk.to_vec())
            .map_err(|e| Error::io(format!("collective send queue: {e}")))
    }

    fn recv_prev(&mut self) -> Result<Vec<f32>> {
        self.rx
            .recv()
            .map_err(|e| Error::io(format!("collective recv queue: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    use crate::all_reduce_sum;

    /// クライアント側とサーバー側の接続を 1 組作る。
    fn pair() -> (Connection, Connection) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = thread::spawn(move || {
            Connection::connect(&addr.to_string(), Duration::from_secs(5)).unwrap()
        });
        let (stream, _) = listener.accept().unwrap();
        (client.join().unwrap(), Connection::new(stream).unwrap())
    }

    #[test]
    fn two_ranks_all_reduce_over_tcp() {
        // rank0 の送信 → rank1 の受信 / rank1 の送信 → rank0 の受信
        let (out0, in1) = pair();
        let (out1, in0) = pair();

        let r0 = thread::spawn(move || {
            let mut link = FrameLink::new(out0, in0);
            let mut data = vec![0.0f32; 4];
            all_reduce_sum(&mut link, 0, 2, &mut data).unwrap();
            data
        });
        let r1 = thread::spawn(move || {
            let mut link = FrameLink::new(out1, in1);
            let mut data = vec![1.0f32; 4];
            all_reduce_sum(&mut link, 1, 2, &mut data).unwrap();
            data
        });
        let d0 = r0.join().unwrap();
        let d1 = r1.join().unwrap();
        assert_eq!(d0, vec![1.0; 4]);
        assert_eq!(d1, vec![1.0; 4]);
    }

    #[test]
    fn wrong_message_type_is_error() {
        let (mut out, incoming) = pair();
        let (dummy, _) = pair();
        let mut link = FrameLink::new(dummy, incoming);
        out.send(&Frame::new(MessageType::Ping, 0, Vec::new()).unwrap())
            .unwrap();
        assert!(link.recv_prev().is_err());
    }

    #[test]
    fn two_ranks_all_reduce_over_reliable_link() {
        let (out0, in1) = pair();
        let (out1, in0) = pair();
        let r0 = thread::spawn(move || {
            let mut link = ReliableFrameLink::new(out0, in0).unwrap();
            let mut data = vec![0.0f32; 64];
            all_reduce_sum(&mut link, 0, 2, &mut data).unwrap();
            data
        });
        let r1 = thread::spawn(move || {
            let mut link = ReliableFrameLink::new(out1, in1).unwrap();
            let mut data = vec![1.0f32; 64];
            all_reduce_sum(&mut link, 1, 2, &mut data).unwrap();
            data
        });
        let d0 = r0.join().unwrap();
        let d1 = r1.join().unwrap();
        assert_eq!(d0, vec![1.0; 64]);
        assert_eq!(d1, vec![1.0; 64]);
    }

    #[test]
    fn three_ranks_all_reduce_over_tcp() {
        let (out0, in1) = pair();
        let (out1, in2) = pair();
        let (out2, in0) = pair();

        let run = |rank: usize, out: Connection, inc: Connection| {
            thread::spawn(move || {
                let mut link = FrameLink::new(out, inc);
                let mut data = vec![rank as f32; 9];
                all_reduce_sum(&mut link, rank, 3, &mut data).unwrap();
                data
            })
        };
        let h0 = run(0, out0, in0);
        let h1 = run(1, out1, in1);
        let h2 = run(2, out2, in2);
        for handle in [h0, h1, h2] {
            assert_eq!(handle.join().unwrap(), vec![3.0; 9]);
        }
    }
}
