//! TCP 接続を使った [`RingLink`] 実装。
//!
//! 1 ランクは「次のランクへの送信専用の接続」と「前のランクからの受信専用の接続」を
//! 1 本ずつ持つ。全二重の TCP なので、送信と受信は独立に進められる。
//! フレームは `MessageType::Collective` のペイロードに `f32` を並べたもの。

use nexyra_core::{Error, Result};
use nexyra_protocol::{decode_f32, encode_f32, Connection, Frame, MessageType};

use crate::RingLink;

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
    fn three_ranks_all_reduce_over_tcp() {
        // 0 -> 1、1 -> 2、2 -> 0 のリング。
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
