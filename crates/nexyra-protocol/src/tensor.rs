//! テンソルのメタデータとチャンク転送。
//!
//! 1 つのストリーム上で、`TensorMeta` フレームの後に `TensorChunk` フレームを
//! 並べる。最後のチャンクには `FLAG_FINAL_CHUNK` を立てる。フロー制御はまだ無い。

use std::time::Duration;

use nexyra_core::{Error, Result};

use crate::mux::MuxConnection;
use crate::{
    get_string, get_u32, get_u64, put_string, put_u32, put_u64, Frame, MessageType,
    FLAG_FINAL_CHUNK, MAX_PAYLOAD,
};

/// 1 テンソルあたりの最大バイト数（1 GiB）。
pub const MAX_TENSOR_BYTES: u64 = 1 << 30;
/// 形状の最大次元数。
pub const MAX_TENSOR_RANK: usize = 8;
/// 名前の最大バイト数。
pub const MAX_NAME_LEN: usize = 256;

/// `TensorMeta` フレームの情報。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    /// テンソル名（1..=256 バイト）。
    pub name: String,
    /// データ型のコード（解釈は上位層に任せる）。
    pub dtype: u8,
    /// 形状。
    pub shape: Vec<u64>,
    /// データの総バイト数。
    pub data_len: u64,
    /// 1 チャンクあたりのバイト数（1..=MAX_PAYLOAD）。
    pub chunk_size: u32,
}

impl TensorMeta {
    /// チャンク数（空データは 1）。
    pub fn num_chunks(&self) -> u64 {
        if self.data_len == 0 {
            1
        } else {
            self.data_len.div_ceil(u64::from(self.chunk_size))
        }
    }

    fn validate(&self) -> Result<()> {
        if self.name.is_empty() || self.name.len() > MAX_NAME_LEN {
            return Err(Error::invalid_argument(
                "tensor: name must be 1..=256 bytes",
            ));
        }
        if self.shape.len() > MAX_TENSOR_RANK {
            return Err(Error::invalid_argument("tensor: rank is too large"));
        }
        if self.data_len > MAX_TENSOR_BYTES {
            return Err(Error::invalid_argument("tensor: data is too large"));
        }
        if self.chunk_size == 0 || self.chunk_size as usize > MAX_PAYLOAD {
            return Err(Error::invalid_argument(
                "tensor: chunk_size must be 1..=MAX_PAYLOAD",
            ));
        }
        if self.num_chunks() > u64::from(u32::MAX) {
            return Err(Error::invalid_argument("tensor: too many chunks"));
        }
        Ok(())
    }

    /// `TensorMeta` のペイロードへ符号化する。
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut out = Vec::new();
        put_string(&mut out, &self.name)?;
        out.push(self.dtype);
        put_u32(&mut out, self.shape.len() as u32);
        for dim in &self.shape {
            put_u64(&mut out, *dim);
        }
        put_u64(&mut out, self.data_len);
        put_u32(&mut out, self.chunk_size);
        Ok(out)
    }

    /// `TensorMeta` のペイロードを読む。
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut pos = 0;
        let name = get_string(bytes, &mut pos)?;
        let dtype = *bytes
            .get(pos)
            .ok_or_else(|| Error::invalid_argument("tensor: truncated dtype"))?;
        pos += 1;
        let rank = get_u32(bytes, &mut pos)? as usize;
        if rank > MAX_TENSOR_RANK {
            return Err(Error::invalid_argument("tensor: rank is too large"));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(get_u64(bytes, &mut pos)?);
        }
        let data_len = get_u64(bytes, &mut pos)?;
        let chunk_size = get_u32(bytes, &mut pos)?;
        if pos != bytes.len() {
            return Err(Error::invalid_argument("tensor: trailing bytes in meta"));
        }
        let meta = Self {
            name,
            dtype,
            shape,
            data_len,
            chunk_size,
        };
        meta.validate()?;
        Ok(meta)
    }
}

fn chunk_payload(index: u32, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + data.len());
    put_u32(&mut out, index);
    out.extend_from_slice(data);
    out
}

/// `meta` と `data` を `stream` に送る。
///
/// `data.len()` が `meta.data_len` と違う場合は `Error::Shape`。
pub fn send_tensor(
    mux: &mut MuxConnection,
    stream: u32,
    meta: &TensorMeta,
    data: &[u8],
) -> Result<()> {
    if data.len() as u64 != meta.data_len {
        return Err(Error::shape(format!(
            "tensor: meta says {} bytes, got {}",
            meta.data_len,
            data.len()
        )));
    }
    mux.send(stream, MessageType::TensorMeta, meta.encode()?)?;
    if data.is_empty() {
        return mux.send_with_flags(
            stream,
            MessageType::TensorChunk,
            FLAG_FINAL_CHUNK,
            chunk_payload(0, &[]),
        );
    }
    let chunk_size = meta.chunk_size as usize;
    let chunks: Vec<&[u8]> = data.chunks(chunk_size).collect();
    for (index, chunk) in chunks.iter().enumerate() {
        let flags = if index + 1 == chunks.len() {
            FLAG_FINAL_CHUNK
        } else {
            0
        };
        mux.send_with_flags(
            stream,
            MessageType::TensorChunk,
            flags,
            chunk_payload(index as u32, chunk),
        )?;
    }
    Ok(())
}

/// `stream` から 1 テンソルを受信する。
///
/// 先頭は `TensorMeta`、続いて `TensorChunk` が番号順に並んでいること。
/// 番号の不一致・長さの不一致・最終フラグの欠落はエラー。
pub fn recv_tensor(mux: &mut MuxConnection, stream: u32) -> Result<(TensorMeta, Vec<u8>)> {
    let frame: Frame = mux.recv(stream)?;
    if frame.kind != MessageType::TensorMeta {
        return Err(Error::invalid_argument(format!(
            "tensor: expected meta, got {:?}",
            frame.kind
        )));
    }
    let meta = TensorMeta::decode(&frame.payload)?;
    let capacity = usize::try_from(meta.data_len.min(MAX_PAYLOAD as u64)).unwrap_or(0);
    let mut out = Vec::with_capacity(capacity);
    let mut expected = 0u32;
    loop {
        let frame = mux.recv(stream)?;
        if frame.kind != MessageType::TensorChunk {
            return Err(Error::invalid_argument(format!(
                "tensor: expected chunk, got {:?}",
                frame.kind
            )));
        }
        let mut pos = 0;
        let index = get_u32(&frame.payload, &mut pos)?;
        if index != expected {
            return Err(Error::invalid_argument(format!(
                "tensor: expected chunk {expected}, got {index}"
            )));
        }
        let chunk = &frame.payload[pos..];
        if chunk.len() > meta.chunk_size as usize {
            return Err(Error::invalid_argument("tensor: chunk is too large"));
        }
        if out.len() as u64 + chunk.len() as u64 > meta.data_len {
            return Err(Error::invalid_argument("tensor: data exceeds meta length"));
        }
        out.extend_from_slice(chunk);
        expected = expected.saturating_add(1);
        if frame.flags & FLAG_FINAL_CHUNK != 0 {
            break;
        }
    }
    if out.len() as u64 != meta.data_len {
        return Err(Error::invalid_argument(format!(
            "tensor: expected {} bytes, got {}",
            meta.data_len,
            out.len()
        )));
    }
    Ok((meta, out))
}

/// ACK を待つウィンドウ付きでテンソルを送る。`window` は 1 以上。
///
/// 各チャンク送信後、受信側は `TensorAck`（受信した index）を返す。送信側は
/// 未 ACK のチャンクが `window` 個に達したら ACK を待つ。`recv_tensor_acked` と対で使う。
pub fn send_tensor_acked(
    mux: &mut MuxConnection,
    stream: u32,
    meta: &TensorMeta,
    data: &[u8],
    window: usize,
) -> Result<()> {
    send_tensor_acked_inner(mux, stream, meta, data, window, None)
}

/// タイムアウト時に未 ACK のチャンクを再送する版。
///
/// `timeout` は ACK 待ちの読み取りタイムアウト。再送は `max_retries` 回まで。
/// 終了時に読み取りタイムアウトを `None` に戻す。
pub fn send_tensor_acked_retry(
    mux: &mut MuxConnection,
    stream: u32,
    meta: &TensorMeta,
    data: &[u8],
    window: usize,
    timeout: Duration,
    max_retries: u32,
) -> Result<()> {
    if timeout.is_zero() {
        return Err(Error::invalid_argument(
            "tensor: timeout must be greater than 0",
        ));
    }
    send_tensor_acked_inner(
        mux,
        stream,
        meta,
        data,
        window,
        Some((timeout, max_retries)),
    )
}

/// 複数のテンソルを同じストリームへ順に送る。
///
/// 受信側は [`recv_tensors`] で同じ個数を読む。各テンソルは [`send_tensor`] と同じ形式。
pub fn send_tensors(
    mux: &mut MuxConnection,
    stream: u32,
    tensors: &[(TensorMeta, Vec<u8>)],
) -> Result<()> {
    for (meta, data) in tensors {
        send_tensor(mux, stream, meta, data)?;
    }
    Ok(())
}

/// [`send_tensors`] の受信側。`count` 個のテンソルを順に読む。
pub fn recv_tensors(
    mux: &mut MuxConnection,
    stream: u32,
    count: usize,
) -> Result<Vec<(TensorMeta, Vec<u8>)>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(recv_tensor(mux, stream)?);
    }
    Ok(out)
}

/// チャンクごとのノンス。ベースノンスの末尾 4 バイトに index を足す。
fn chunk_nonce(base: &[u8; 12], index: usize) -> [u8; 12] {
    let mut nonce = *base;
    let counter = u32::from_le_bytes([nonce[8], nonce[9], nonce[10], nonce[11]]);
    nonce[8..12].copy_from_slice(&counter.wrapping_add(index as u32).to_le_bytes());
    nonce
}

/// ChaCha20-Poly1305 で各チャンクを暗号化してテンソルを送る。
///
/// ノンスはベースノンスの末尾 4 バイトをチャンク番号で進める。同じ鍵と同じ
/// ベースノンスを別のテンソルで再利用してはいけない。チャンク番号は AAD に
/// 含めるため、番号の付け替えも検出する。
pub fn send_tensor_encrypted(
    mux: &mut MuxConnection,
    stream: u32,
    meta: &TensorMeta,
    data: &[u8],
    key: &[u8; 32],
    nonce: &[u8; 12],
) -> Result<()> {
    if data.len() as u64 != meta.data_len {
        return Err(Error::shape(format!(
            "tensor: meta says {} bytes, got {}",
            meta.data_len,
            data.len()
        )));
    }
    mux.send(stream, MessageType::TensorMeta, meta.encode()?)?;
    let chunk_size = meta.chunk_size as usize;
    let chunks: Vec<&[u8]> = if data.is_empty() {
        vec![&[][..]]
    } else {
        data.chunks(chunk_size).collect()
    };
    for (index, chunk) in chunks.iter().enumerate() {
        let flags = if index + 1 == chunks.len() {
            FLAG_FINAL_CHUNK
        } else {
            0
        };
        let index_bytes = (index as u32).to_le_bytes();
        let sealed = crate::crypto::encrypt(key, &chunk_nonce(nonce, index), &index_bytes, chunk);
        let mut payload = Vec::with_capacity(4 + sealed.len());
        payload.extend_from_slice(&index_bytes);
        payload.extend_from_slice(&sealed);
        mux.send_with_flags(stream, MessageType::TensorChunk, flags, payload)?;
    }
    Ok(())
}

/// [`send_tensor_encrypted`] の受信側。復号か認証に失敗したらエラー。
pub fn recv_tensor_encrypted(
    mux: &mut MuxConnection,
    stream: u32,
    key: &[u8; 32],
    nonce: &[u8; 12],
) -> Result<(TensorMeta, Vec<u8>)> {
    let frame: Frame = mux.recv(stream)?;
    if frame.kind != MessageType::TensorMeta {
        return Err(Error::invalid_argument(format!(
            "tensor: expected meta, got {:?}",
            frame.kind
        )));
    }
    let meta = TensorMeta::decode(&frame.payload)?;
    let capacity = usize::try_from(meta.data_len.min(MAX_PAYLOAD as u64)).unwrap_or(0);
    let mut out = Vec::with_capacity(capacity);
    let mut expected = 0u32;
    loop {
        let frame = mux.recv(stream)?;
        if frame.kind != MessageType::TensorChunk {
            return Err(Error::invalid_argument(format!(
                "tensor: expected chunk, got {:?}",
                frame.kind
            )));
        }
        let mut pos = 0;
        let index = get_u32(&frame.payload, &mut pos)?;
        if index != expected {
            return Err(Error::invalid_argument(format!(
                "tensor: expected chunk {expected}, got {index}"
            )));
        }
        let plain = crate::crypto::decrypt(
            key,
            &chunk_nonce(nonce, index as usize),
            &index.to_le_bytes(),
            &frame.payload[pos..],
        )?;
        if plain.len() > meta.chunk_size as usize {
            return Err(Error::invalid_argument("tensor: chunk is too large"));
        }
        if out.len() as u64 + plain.len() as u64 > meta.data_len {
            return Err(Error::invalid_argument("tensor: data exceeds meta length"));
        }
        out.extend_from_slice(&plain);
        expected = expected.saturating_add(1);
        if frame.flags & FLAG_FINAL_CHUNK != 0 {
            break;
        }
    }
    if out.len() as u64 != meta.data_len {
        return Err(Error::invalid_argument(format!(
            "tensor: expected {} bytes, got {}",
            meta.data_len,
            out.len()
        )));
    }
    Ok((meta, out))
}

/// AIMD（加算増加・乗算減少）の輻輳ウィンドウ。
///
/// ACK ごとに増やし、タイムアウトで半減させる。ウィンドウはチャンク数。
#[derive(Debug, Clone, PartialEq)]
pub struct CongestionWindow {
    min: usize,
    max: usize,
    current: usize,
    ssthresh: usize,
}

impl CongestionWindow {
    /// `min <= initial <= max` を要求する。`min` は 1 以上。
    pub fn new(initial: usize, min: usize, max: usize) -> Result<Self> {
        if min == 0 {
            return Err(Error::invalid_argument(
                "congestion: min must be greater than 0",
            ));
        }
        if max < min {
            return Err(Error::invalid_argument(
                "congestion: max must be at least min",
            ));
        }
        if initial < min || initial > max {
            return Err(Error::invalid_argument(
                "congestion: initial must be in min..=max",
            ));
        }
        Ok(Self {
            min,
            max,
            current: initial,
            ssthresh: max,
        })
    }

    /// 現在のウィンドウ（チャンク数）。
    pub fn current(&self) -> usize {
        self.current
    }

    /// スロースタートの閾値。
    pub fn ssthresh(&self) -> usize {
        self.ssthresh
    }

    /// ACK を受けた。閾値未満なら倍、以上なら +1。
    pub fn on_ack(&mut self) {
        if self.current < self.ssthresh {
            self.current = self.current.saturating_mul(2).min(self.max);
        } else {
            self.current = self.current.saturating_add(1).min(self.max);
        }
    }

    /// タイムアウトした。閾値を半分にし、ウィンドウを最小へ戻す。
    pub fn on_timeout(&mut self) {
        self.ssthresh = (self.current / 2).max(self.min);
        self.current = self.min;
    }
}

/// 輻輳ウィンドウを適応させながらテンソルを送る。
///
/// [`send_tensor_acked_retry`] と同じ再送を行うが、未 ACK の許容数は
/// `cwnd` の現在値を使い、ACK で増やしタイムアウトで減らす。
pub fn send_tensor_acked_adaptive(
    mux: &mut MuxConnection,
    stream: u32,
    meta: &TensorMeta,
    data: &[u8],
    cwnd: &mut CongestionWindow,
    timeout: Duration,
    max_retries: u32,
) -> Result<()> {
    if timeout.is_zero() {
        return Err(Error::invalid_argument(
            "tensor: timeout must be greater than 0",
        ));
    }
    if data.len() as u64 != meta.data_len {
        return Err(Error::shape(format!(
            "tensor: meta says {} bytes, got {}",
            meta.data_len,
            data.len()
        )));
    }
    mux.send(stream, MessageType::TensorMeta, meta.encode()?)?;
    let chunks = if data.is_empty() {
        1
    } else {
        data.len().div_ceil(meta.chunk_size as usize)
    };
    mux.set_read_timeout(Some(timeout))?;
    let result = (|| -> Result<()> {
        let mut sent = 0usize;
        let mut acked = 0usize;
        let mut retries = 0u32;
        while acked < chunks {
            let window = cwnd.current();
            while sent < chunks && sent - acked < window {
                send_chunk(mux, stream, meta, data, chunks, sent)?;
                sent += 1;
            }
            let frame = match mux.recv(stream) {
                Ok(frame) => frame,
                Err(e) => {
                    if retries < max_retries {
                        retries += 1;
                        cwnd.on_timeout();
                        for index in acked..sent {
                            send_chunk(mux, stream, meta, data, chunks, index)?;
                        }
                        continue;
                    }
                    return Err(e);
                }
            };
            if frame.kind != MessageType::TensorAck {
                return Err(Error::invalid_argument(format!(
                    "tensor: expected ack, got {:?}",
                    frame.kind
                )));
            }
            let mut pos = 0;
            let ack = get_u32(&frame.payload, &mut pos)? as usize;
            if pos != frame.payload.len() {
                return Err(Error::invalid_argument("tensor: trailing bytes in ack"));
            }
            if ack >= chunks {
                return Err(Error::invalid_argument(format!(
                    "tensor: invalid ack {ack}"
                )));
            }
            if ack < acked {
                continue;
            }
            acked = ack + 1;
            cwnd.on_ack();
        }
        Ok(())
    })();
    let _ = mux.set_read_timeout(None);
    result
}

fn send_chunk(
    mux: &mut MuxConnection,
    stream: u32,
    meta: &TensorMeta,
    data: &[u8],
    chunks: usize,
    index: usize,
) -> Result<()> {
    let start = index * meta.chunk_size as usize;
    let end = (start + meta.chunk_size as usize).min(data.len());
    let chunk = if data.is_empty() {
        &[][..]
    } else {
        &data[start..end]
    };
    let flags = if index + 1 == chunks {
        FLAG_FINAL_CHUNK
    } else {
        0
    };
    mux.send_with_flags(
        stream,
        MessageType::TensorChunk,
        flags,
        chunk_payload(index as u32, chunk),
    )
}

#[allow(clippy::too_many_arguments)]
fn send_tensor_acked_inner(
    mux: &mut MuxConnection,
    stream: u32,
    meta: &TensorMeta,
    data: &[u8],
    window: usize,
    retry: Option<(Duration, u32)>,
) -> Result<()> {
    if window == 0 {
        return Err(Error::invalid_argument(
            "tensor: window must be greater than 0",
        ));
    }
    if data.len() as u64 != meta.data_len {
        return Err(Error::shape(format!(
            "tensor: meta says {} bytes, got {}",
            meta.data_len,
            data.len()
        )));
    }
    mux.send(stream, MessageType::TensorMeta, meta.encode()?)?;

    let chunks = if data.is_empty() {
        1
    } else {
        data.len().div_ceil(meta.chunk_size as usize)
    };
    if let Some((timeout, _)) = retry {
        mux.set_read_timeout(Some(timeout))?;
    }
    let result = (|| -> Result<()> {
        let mut sent = 0usize;
        let mut acked = 0usize;
        let mut retries = 0u32;
        while acked < chunks {
            while sent < chunks && sent - acked < window {
                send_chunk(mux, stream, meta, data, chunks, sent)?;
                sent += 1;
            }
            let frame = match mux.recv(stream) {
                Ok(frame) => frame,
                Err(e) => {
                    if let Some((_, max)) = retry {
                        if retries < max {
                            retries += 1;
                            for index in acked..sent {
                                send_chunk(mux, stream, meta, data, chunks, index)?;
                            }
                            continue;
                        }
                    }
                    return Err(e);
                }
            };
            if frame.kind != MessageType::TensorAck {
                return Err(Error::invalid_argument(format!(
                    "tensor: expected ack, got {:?}",
                    frame.kind
                )));
            }
            let mut pos = 0;
            let ack = get_u32(&frame.payload, &mut pos)? as usize;
            if pos != frame.payload.len() {
                return Err(Error::invalid_argument("tensor: trailing bytes in ack"));
            }
            if ack >= chunks {
                return Err(Error::invalid_argument(format!(
                    "tensor: invalid ack {ack}"
                )));
            }
            if ack < acked {
                // 再送に対する古い ACK。無視する。
                continue;
            }
            acked = ack + 1;
        }
        Ok(())
    })();
    if retry.is_some() {
        let _ = mux.set_read_timeout(None);
    }
    result
}

/// `send_tensor_acked` の受信側。各チャンクを受けたら `TensorAck` を返す。
pub fn recv_tensor_acked(mux: &mut MuxConnection, stream: u32) -> Result<(TensorMeta, Vec<u8>)> {
    let frame: Frame = mux.recv(stream)?;
    if frame.kind != MessageType::TensorMeta {
        return Err(Error::invalid_argument(format!(
            "tensor: expected meta, got {:?}",
            frame.kind
        )));
    }
    let meta = TensorMeta::decode(&frame.payload)?;
    let capacity = usize::try_from(meta.data_len.min(MAX_PAYLOAD as u64)).unwrap_or(0);
    let mut out = Vec::with_capacity(capacity);
    let mut expected = 0u32;
    loop {
        let frame = mux.recv(stream)?;
        if frame.kind != MessageType::TensorChunk {
            return Err(Error::invalid_argument(format!(
                "tensor: expected chunk, got {:?}",
                frame.kind
            )));
        }
        let mut pos = 0;
        let index = get_u32(&frame.payload, &mut pos)?;
        if index < expected {
            // 再送された重複チャンク。データは捨て、ACK だけ返す。
            let mut ack = Vec::new();
            put_u32(&mut ack, index);
            mux.send(stream, MessageType::TensorAck, ack)?;
            continue;
        }
        if index != expected {
            return Err(Error::invalid_argument(format!(
                "tensor: expected chunk {expected}, got {index}"
            )));
        }
        let chunk = &frame.payload[pos..];
        if chunk.len() > meta.chunk_size as usize {
            return Err(Error::invalid_argument("tensor: chunk is too large"));
        }
        if out.len() as u64 + chunk.len() as u64 > meta.data_len {
            return Err(Error::invalid_argument("tensor: data exceeds meta length"));
        }
        out.extend_from_slice(chunk);
        let mut ack = Vec::new();
        put_u32(&mut ack, index);
        mux.send(stream, MessageType::TensorAck, ack)?;
        expected = expected.saturating_add(1);
        if frame.flags & FLAG_FINAL_CHUNK != 0 {
            break;
        }
    }
    if out.len() as u64 != meta.data_len {
        return Err(Error::invalid_argument(format!(
            "tensor: expected {} bytes, got {}",
            meta.data_len,
            out.len()
        )));
    }
    Ok((meta, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mux::MuxConnection;
    use crate::Connection;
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

    fn meta(data_len: u64, chunk_size: u32) -> TensorMeta {
        TensorMeta {
            name: "w1".into(),
            dtype: 0,
            shape: vec![2, 3],
            data_len,
            chunk_size,
        }
    }

    #[test]
    fn meta_roundtrip_and_chunk_count() {
        let m = meta(2500, 1000);
        assert_eq!(m.num_chunks(), 3);
        let bytes = m.encode().unwrap();
        assert_eq!(TensorMeta::decode(&bytes).unwrap(), m);
        assert_eq!(meta(0, 10).num_chunks(), 1);

        let mut bad = bytes;
        bad.push(0);
        assert!(TensorMeta::decode(&bad).is_err());
        assert!(TensorMeta {
            name: String::new(),
            ..meta(1, 1)
        }
        .encode()
        .is_err());
        assert!(meta(1, 0).encode().is_err());
    }

    #[test]
    fn sends_and_receives_in_chunks() {
        let (mut a, mut b) = pair();
        let data: Vec<u8> = (0..2500).map(|i| (i * 13 % 251) as u8).collect();
        let m = meta(data.len() as u64, 1000);
        let handle = thread::spawn(move || {
            send_tensor(&mut a, 1, &m, &data).unwrap();
        });
        let (got_meta, got) = recv_tensor(&mut b, 1).unwrap();
        handle.join().unwrap();
        assert_eq!(got_meta.data_len, 2500);
        assert_eq!(
            got,
            (0..2500).map(|i| (i * 13 % 251) as u8).collect::<Vec<_>>()
        );
    }

    #[test]
    fn sends_empty_tensor_as_one_final_chunk() {
        let (mut a, mut b) = pair();
        let m = meta(0, 10);
        let handle = thread::spawn(move || {
            send_tensor(&mut a, 1, &m, &[]).unwrap();
        });
        let (_, got) = recv_tensor(&mut b, 1).unwrap();
        handle.join().unwrap();
        assert!(got.is_empty());
    }

    #[test]
    fn rejects_wrong_chunk_order() {
        let (mut a, mut b) = pair();
        let m = meta(4, 2);
        a.send(1, MessageType::TensorMeta, m.encode().unwrap())
            .unwrap();
        // 0 ではなく 1 を送る。
        a.send_with_flags(
            1,
            MessageType::TensorChunk,
            FLAG_FINAL_CHUNK,
            chunk_payload(1, b"abcd"),
        )
        .unwrap();
        assert!(recv_tensor(&mut b, 1).is_err());
    }

    #[test]
    fn acked_transfer_respects_window_and_completes() {
        let (mut a, mut b) = pair();
        let data: Vec<u8> = (0..2500).map(|i| (i * 7 % 253) as u8).collect();
        let m = meta(data.len() as u64, 1000);
        let handle = thread::spawn(move || {
            send_tensor_acked(&mut a, 2, &m, &data, 2).unwrap();
        });
        let (got_meta, got) = recv_tensor_acked(&mut b, 2).unwrap();
        handle.join().unwrap();
        assert_eq!(got_meta.num_chunks(), 3);
        assert_eq!(
            got,
            (0..2500).map(|i| (i * 7 % 253) as u8).collect::<Vec<_>>()
        );
    }

    #[test]
    fn acked_transfer_rejects_zero_window() {
        let (mut a, _b) = pair();
        let m = meta(1, 1);
        assert!(send_tensor_acked(&mut a, 1, &m, &[1], 0).is_err());
    }

    #[test]
    fn acked_receiver_ignores_duplicate_chunks() {
        let (mut a, mut b) = pair();
        let m = meta(4, 2);
        a.send(1, MessageType::TensorMeta, m.encode().unwrap())
            .unwrap();
        a.send_with_flags(1, MessageType::TensorChunk, 0, chunk_payload(0, b"ab"))
            .unwrap();
        // 再送された重複。
        a.send_with_flags(1, MessageType::TensorChunk, 0, chunk_payload(0, b"ab"))
            .unwrap();
        a.send_with_flags(
            1,
            MessageType::TensorChunk,
            FLAG_FINAL_CHUNK,
            chunk_payload(1, b"cd"),
        )
        .unwrap();
        let (_, got) = recv_tensor_acked(&mut b, 1).unwrap();
        assert_eq!(got, b"abcd");
    }

    #[test]
    fn retry_gives_up_when_peer_never_acks() {
        let (mut a, mut b) = pair();
        let data: Vec<u8> = (0..1000).map(|i| i as u8).collect();
        let m = meta(data.len() as u64, 100);
        let peer = thread::spawn(move || {
            // ACK を返さない受信側。
            let _ = recv_tensor(&mut b, 1);
        });
        let result = send_tensor_acked_retry(&mut a, 1, &m, &data, 2, Duration::from_millis(20), 1);
        assert!(result.is_err());
        peer.join().unwrap();
    }
}

#[cfg(test)]
mod congestion_tests {
    use super::*;
    use crate::mux::MuxConnection;
    use crate::Connection;
    use std::net::TcpListener;
    use std::thread;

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
    fn window_grows_and_backs_off() {
        let mut cwnd = CongestionWindow::new(1, 1, 8).unwrap();
        assert_eq!(cwnd.current(), 1);
        cwnd.on_ack();
        assert_eq!(cwnd.current(), 2);
        cwnd.on_ack();
        assert_eq!(cwnd.current(), 4);
        cwnd.on_ack();
        assert_eq!(cwnd.current(), 8);
        cwnd.on_ack();
        assert_eq!(cwnd.current(), 8);

        cwnd.on_timeout();
        assert_eq!(cwnd.current(), 1);
        assert_eq!(cwnd.ssthresh(), 4);
        cwnd.on_ack();
        cwnd.on_ack();
        assert_eq!(cwnd.current(), 4);
        // 閾値に達したら +1 ずつ。
        cwnd.on_ack();
        assert_eq!(cwnd.current(), 5);
    }

    #[test]
    fn rejects_bad_window_bounds() {
        assert!(CongestionWindow::new(1, 0, 4).is_err());
        assert!(CongestionWindow::new(1, 4, 2).is_err());
        assert!(CongestionWindow::new(0, 1, 4).is_err());
        assert!(CongestionWindow::new(9, 1, 4).is_err());
    }

    #[test]
    fn adaptive_send_and_receive() {
        let (mut a, mut b) = pair();
        let data: Vec<u8> = (0..5000).map(|i| (i * 7 % 251) as u8).collect();
        let meta = TensorMeta {
            name: "w".into(),
            dtype: 0,
            shape: vec![5000],
            data_len: data.len() as u64,
            chunk_size: 500,
        };
        let mut cwnd = CongestionWindow::new(2, 1, 8).unwrap();
        let expected_meta = meta.clone();
        let expected_data = data.clone();
        let handle = thread::spawn(move || {
            send_tensor_acked_adaptive(
                &mut a,
                1,
                &meta,
                &data,
                &mut cwnd,
                Duration::from_secs(5),
                3,
            )
            .unwrap();
            cwnd.current()
        });
        let (got_meta, got) = recv_tensor_acked(&mut b, 1).unwrap();
        let current = handle.join().unwrap();
        assert_eq!(got_meta, expected_meta);
        assert_eq!(got, expected_data);
        assert!(current >= 1);
    }
}

#[cfg(test)]
mod encrypted_tests {
    use super::*;
    use crate::mux::MuxConnection;
    use crate::Connection;
    use std::net::TcpListener;
    use std::thread;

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

    fn meta(len: u64) -> TensorMeta {
        TensorMeta {
            name: "enc".into(),
            dtype: 0,
            shape: vec![len],
            data_len: len,
            chunk_size: 500,
        }
    }

    #[test]
    fn encrypted_roundtrip_over_tcp() {
        let (mut a, mut b) = pair();
        let data: Vec<u8> = (0..1500).map(|i| (i * 13 % 251) as u8).collect();
        let m = meta(data.len() as u64);
        let key = [9u8; 32];
        let nonce = [1u8; 12];
        let expected = data.clone();
        let handle = thread::spawn(move || {
            send_tensor_encrypted(&mut a, 1, &m, &data, &key, &nonce).unwrap();
        });
        let (got_meta, got) = recv_tensor_encrypted(&mut b, 1, &key, &nonce).unwrap();
        handle.join().unwrap();
        assert_eq!(got_meta.data_len, expected.len() as u64);
        assert_eq!(got, expected);
    }

    #[test]
    fn wrong_key_is_rejected() {
        let (mut a, mut b) = pair();
        let data = vec![5u8; 700];
        let m = meta(data.len() as u64);
        let handle = thread::spawn(move || {
            send_tensor_encrypted(&mut a, 1, &m, &data, &[1u8; 32], &[0u8; 12]).unwrap();
        });
        let result = recv_tensor_encrypted(&mut b, 1, &[2u8; 32], &[0u8; 12]);
        handle.join().unwrap();
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod tensor_list_tests {
    use super::*;
    use crate::mux::MuxConnection;
    use crate::Connection;
    use std::net::TcpListener;
    use std::thread;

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
    fn sends_and_receives_a_list() {
        let (mut a, mut b) = pair();
        let list: Vec<(TensorMeta, Vec<u8>)> = (0..3u8)
            .map(|i| {
                let data = vec![i + 1; 300 + i as usize];
                (
                    TensorMeta {
                        name: format!("t{i}"),
                        dtype: 0,
                        shape: vec![data.len() as u64],
                        data_len: data.len() as u64,
                        chunk_size: 128,
                    },
                    data,
                )
            })
            .collect();
        let expected = list.clone();
        let handle = thread::spawn(move || {
            send_tensors(&mut a, 1, &list).unwrap();
        });
        let got = recv_tensors(&mut b, 1, 3).unwrap();
        handle.join().unwrap();
        assert_eq!(got, expected);
    }
}
