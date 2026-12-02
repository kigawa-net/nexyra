//! # nexyra-collective
//!
//! 集合通信のうち、リング上の AllReduce（sum）を実装する。
//!
//! 各ランクは前後のランクとだけ [`RingLink`] でやり取りする。アルゴリズムは
//! reduce-scatter（N-1 ステップ）→ allgather（N-1 ステップ）で、転送量は
//! リング方式の 2(N-1)/N 倍になる。
//!
//! 制約:
//! - テンソル長はワールドサイズで割り切れること（不均等チャンクは未対応）。
//! - `RingLink` は送信と受信を同時に進められること（ブロッキングの順序で
//!   デッドロックしないこと）。
//!
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use nexyra_core::{Error, Result};

mod tcp;

pub use tcp::{FrameLink, ReliableConfig, ReliableFrameLink};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-collective";

/// リング上の隣接ランクとのチャンク交換。
pub trait RingLink {
    /// 次のランクへチャンクを送る。
    fn send_next(&mut self, chunk: &[f32]) -> Result<()>;

    /// 前のランクからチャンクを受け取る。
    fn recv_prev(&mut self) -> Result<Vec<f32>>;
}

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_argument(format!("collective: {}", message.into()))
}

fn check(rank: usize, world: usize, len: usize) -> Result<usize> {
    if world == 0 {
        return Err(invalid("world size must be greater than 0"));
    }
    if rank >= world {
        return Err(invalid(format!("rank {rank} is outside world {world}")));
    }
    if len % world != 0 {
        return Err(invalid(format!(
            "tensor length {len} is not divisible by world {world}"
        )));
    }
    Ok(len / world)
}

/// 全ランクの `data` の和を、全ランクの `data` に書き戻す。
///
/// `world == 1` は何もしない。`data.len()` が `world` で割り切れない場合は
/// `Error::InvalidArgument`。受信したチャンク長が想定と違う場合は
/// `Error::Shape`。
pub fn all_reduce_sum(
    link: &mut impl RingLink,
    rank: usize,
    world: usize,
    data: &mut [f32],
) -> Result<()> {
    let chunk = check(rank, world, data.len())?;
    if world == 1 || data.is_empty() {
        return Ok(());
    }

    // reduce-scatter: rank r は step s でチャンク (r - s) を送り、
    // (r - s - 1) を受け取って加算する。N-1 ステップ後、rank r は
    // チャンク (r + 1) を完全に縮約した状態になる。
    for step in 0..world - 1 {
        let send = (rank + world - step) % world;
        let recv = (rank + world - step - 1) % world;
        let range = send * chunk..(send + 1) * chunk;
        link.send_next(&data[range])?;
        let incoming = link.recv_prev()?;
        if incoming.len() != chunk {
            return Err(Error::shape(format!(
                "all_reduce_sum: expected {chunk} floats, got {}",
                incoming.len()
            )));
        }
        let range = recv * chunk..(recv + 1) * chunk;
        for (dst, src) in data[range].iter_mut().zip(incoming) {
            *dst += src;
        }
    }

    // allgather: rank r は step s でチャンク (r + 1 - s) を送り、
    // (r - s) を受け取って書き込む。
    for step in 0..world - 1 {
        let send = (rank + 1 + world - step) % world;
        let recv = (rank + world - step) % world;
        let range = send * chunk..(send + 1) * chunk;
        link.send_next(&data[range])?;
        let incoming = link.recv_prev()?;
        if incoming.len() != chunk {
            return Err(Error::shape(format!(
                "all_reduce_sum: expected {chunk} floats, got {}",
                incoming.len()
            )));
        }
        let range = recv * chunk..(recv + 1) * chunk;
        data[range].copy_from_slice(&incoming);
    }
    Ok(())
}

/// 各ランクのチャンクを全ランクへ集める。
///
/// `send_chunk` はこのランクが提供するデータ、`out` は `world * send_chunk.len()`
/// 要素で、ランク `i` のチャンクが `out[i*len..(i+1)*len]` に入る。
/// `world == 1` は `out` の先頭にコピーするだけ。
pub fn all_gather(
    link: &mut impl RingLink,
    rank: usize,
    world: usize,
    send_chunk: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if world == 0 {
        return Err(invalid("world size must be greater than 0"));
    }
    if rank >= world {
        return Err(invalid(format!("rank {rank} is outside world {world}")));
    }
    let chunk = send_chunk.len();
    let want = chunk.checked_mul(world).ok_or(Error::Overflow)?;
    if out.len() != want {
        return Err(Error::shape(format!(
            "all_gather: expected {want} floats, got {}",
            out.len()
        )));
    }
    out[rank * chunk..(rank + 1) * chunk].copy_from_slice(send_chunk);
    if world == 1 || chunk == 0 {
        return Ok(());
    }
    for step in 0..world - 1 {
        let send = (rank + world - step) % world;
        let recv = (rank + world - step - 1) % world;
        let range = send * chunk..(send + 1) * chunk;
        link.send_next(&out[range])?;
        let incoming = link.recv_prev()?;
        if incoming.len() != chunk {
            return Err(Error::shape(format!(
                "all_gather: expected {chunk} floats, got {}",
                incoming.len()
            )));
        }
        let range = recv * chunk..(recv + 1) * chunk;
        out[range].copy_from_slice(&incoming);
    }
    Ok(())
}

/// 全ランクが全ランクへ別々のチャンクを送るための直接リンク。
///
/// リングではなく全対全の接続を前提とする。送信は全ピア分を先に行い、その後で
/// 受信する（小さなチャンク向け。大きなチャンクは非同期送信が必要）。
pub trait MeshLink {
    /// `to` ランクへチャンクを送る。
    fn send_to(&mut self, to: usize, chunk: &[f32]) -> Result<()>;
    /// `from` ランクからチャンクを受け取る。
    fn recv_from(&mut self, from: usize) -> Result<Vec<f32>>;
}

/// 全ランクが全ランクへ別々のチャンクを送る（all-to-all、直接リンク版）。
///
/// `send` は `world` 個のチャンクを連結したもので、`send[d*chunk..(d+1)*chunk]`
/// がランク `d` 宛て。`recv` も同じ長さで、ランク `s` から届いたチャンクが
/// `recv[s*chunk..(s+1)*chunk]` に入る。
///
/// 分割テンソルの再配置（各ランクが担当シャードを入れ替える）に使う。
/// `send.len()` が `world` で割り切れない場合は `Error::InvalidArgument`。
pub fn all_to_all_mesh(
    link: &mut impl MeshLink,
    rank: usize,
    world: usize,
    send: &[f32],
    recv: &mut [f32],
) -> Result<()> {
    if world == 0 {
        return Err(invalid("world size must be greater than 0"));
    }
    if rank >= world {
        return Err(invalid(format!("rank {rank} is outside world {world}")));
    }
    if send.len() % world != 0 {
        return Err(invalid(format!(
            "all_to_all_mesh: send length {} is not divisible by world {world}",
            send.len()
        )));
    }
    if recv.len() != send.len() {
        return Err(Error::shape(format!(
            "all_to_all_mesh: expected {} floats, got {}",
            send.len(),
            recv.len()
        )));
    }
    let chunk = send.len() / world;
    recv[rank * chunk..(rank + 1) * chunk].copy_from_slice(&send[rank * chunk..(rank + 1) * chunk]);
    if world == 1 || chunk == 0 {
        return Ok(());
    }
    for to in 0..world {
        if to != rank {
            link.send_to(to, &send[to * chunk..(to + 1) * chunk])?;
        }
    }
    for from in 0..world {
        if from == rank {
            continue;
        }
        let incoming = link.recv_from(from)?;
        if incoming.len() != chunk {
            return Err(Error::shape(format!(
                "all_to_all_mesh: expected {chunk} floats from rank {from}, got {}",
                incoming.len()
            )));
        }
        recv[from * chunk..(from + 1) * chunk].copy_from_slice(&incoming);
    }
    Ok(())
}

/// `root` の `data` を全ランクへ配る（リング順に転送する）。
///
/// `world == 1` は何もしない。`root >= world` は `Error::InvalidArgument`。
pub fn broadcast(
    link: &mut impl RingLink,
    rank: usize,
    world: usize,
    root: usize,
    data: &mut [f32],
) -> Result<()> {
    if world == 0 {
        return Err(invalid("world size must be greater than 0"));
    }
    if rank >= world {
        return Err(invalid(format!("rank {rank} is outside world {world}")));
    }
    if root >= world {
        return Err(invalid(format!("root {root} is outside world {world}")));
    }
    if world == 1 {
        return Ok(());
    }
    for step in 0..world - 1 {
        let sender = (root + step) % world;
        let receiver = (root + step + 1) % world;
        if rank == sender {
            link.send_next(data)?;
        } else if rank == receiver {
            let incoming = link.recv_prev()?;
            if incoming.len() != data.len() {
                return Err(Error::shape(format!(
                    "broadcast: expected {} floats, got {}",
                    data.len(),
                    incoming.len()
                )));
            }
            data.copy_from_slice(&incoming);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::thread;

    struct SimLink {
        tx: Sender<Vec<f32>>,
        rx: Receiver<Vec<f32>>,
    }

    impl RingLink for SimLink {
        fn send_next(&mut self, chunk: &[f32]) -> Result<()> {
            self.tx
                .send(chunk.to_vec())
                .map_err(|e| Error::io(format!("collective send: {e}")))
        }

        fn recv_prev(&mut self) -> Result<Vec<f32>> {
            self.rx
                .recv()
                .map_err(|e| Error::io(format!("collective recv: {e}")))
        }
    }

    struct SimMesh {
        tx: Vec<Sender<Vec<f32>>>,
        rx: Vec<Option<Receiver<Vec<f32>>>>,
    }

    impl MeshLink for SimMesh {
        fn send_to(&mut self, to: usize, chunk: &[f32]) -> Result<()> {
            self.tx[to]
                .send(chunk.to_vec())
                .map_err(|e| Error::io(format!("collective send: {e}")))
        }

        fn recv_from(&mut self, from: usize) -> Result<Vec<f32>> {
            self.rx[from]
                .as_ref()
                .expect("receiver")
                .recv()
                .map_err(|e| Error::io(format!("collective recv: {e}")))
        }
    }

    /// ランクごとにスレッドを立て、リング状のチャネルで allreduce する。
    fn simulate(per_rank: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let world = per_rank.len();
        let mut senders = Vec::with_capacity(world);
        let mut receivers: Vec<Option<Receiver<Vec<f32>>>> = Vec::with_capacity(world);
        for _ in 0..world {
            let (tx, rx) = mpsc::channel();
            senders.push(tx);
            receivers.push(Some(rx));
        }
        let mut handles = Vec::with_capacity(world);
        for (rank, mut data) in per_rank.into_iter().enumerate() {
            let tx = senders[rank].clone();
            let rx = receivers[(rank + world - 1) % world]
                .take()
                .expect("receiver");
            let mut link = SimLink { tx, rx };
            handles.push(thread::spawn(move || {
                all_reduce_sum(&mut link, rank, world, &mut data).unwrap();
                data
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread"))
            .collect()
    }

    fn sums(per_rank: &[Vec<f32>]) -> Vec<f32> {
        let len = per_rank[0].len();
        (0..len)
            .map(|j| per_rank.iter().map(|d| d[j]).sum())
            .collect()
    }

    fn simulate_gather(per_rank: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let world = per_rank.len();
        let mut senders = Vec::with_capacity(world);
        let mut receivers: Vec<Option<Receiver<Vec<f32>>>> = Vec::with_capacity(world);
        for _ in 0..world {
            let (tx, rx) = mpsc::channel();
            senders.push(tx);
            receivers.push(Some(rx));
        }
        let chunk = per_rank[0].len();
        let mut handles = Vec::with_capacity(world);
        for (rank, data) in per_rank.into_iter().enumerate() {
            let tx = senders[rank].clone();
            let rx = receivers[(rank + world - 1) % world]
                .take()
                .expect("receiver");
            let mut link = SimLink { tx, rx };
            handles.push(thread::spawn(move || {
                let mut out = vec![0.0f32; world * chunk];
                all_gather(&mut link, rank, world, &data, &mut out).unwrap();
                out
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread"))
            .collect()
    }

    fn simulate_broadcast(per_rank: Vec<Vec<f32>>, root: usize) -> Vec<Vec<f32>> {
        let world = per_rank.len();
        let mut senders = Vec::with_capacity(world);
        let mut receivers: Vec<Option<Receiver<Vec<f32>>>> = Vec::with_capacity(world);
        for _ in 0..world {
            let (tx, rx) = mpsc::channel();
            senders.push(tx);
            receivers.push(Some(rx));
        }
        let mut handles = Vec::with_capacity(world);
        for (rank, mut data) in per_rank.into_iter().enumerate() {
            let tx = senders[rank].clone();
            let rx = receivers[(rank + world - 1) % world]
                .take()
                .expect("receiver");
            let mut link = SimLink { tx, rx };
            handles.push(thread::spawn(move || {
                broadcast(&mut link, rank, world, root, &mut data).unwrap();
                data
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread"))
            .collect()
    }

    fn simulate_all_to_all_mesh(per_rank: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let world = per_rank.len();
        let mut senders: Vec<Vec<Option<Sender<Vec<f32>>>>> =
            (0..world).map(|_| vec![None; world]).collect();
        let mut receivers: Vec<Vec<Option<Receiver<Vec<f32>>>>> = (0..world)
            .map(|_| (0..world).map(|_| None).collect())
            .collect();
        for from in 0..world {
            for to in 0..world {
                let (tx, rx) = mpsc::channel();
                senders[from][to] = Some(tx);
                receivers[to][from] = Some(rx);
            }
        }
        let len = per_rank[0].len();
        let mut handles = Vec::with_capacity(world);
        for (rank, send) in per_rank.into_iter().enumerate() {
            let tx = senders[rank]
                .iter()
                .map(|s| s.clone().expect("sender"))
                .collect();
            let rx = receivers[rank]
                .iter_mut()
                .enumerate()
                .map(|(i, r)| if i == rank { None } else { r.take() })
                .collect();
            let mut link = SimMesh { tx, rx };
            handles.push(thread::spawn(move || {
                let mut recv = vec![0.0f32; len];
                all_to_all_mesh(&mut link, rank, world, &send, &mut recv).unwrap();
                recv
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread"))
            .collect()
    }

    #[test]
    fn four_ranks_sum() {
        let per_rank: Vec<Vec<f32>> = (0..4)
            .map(|r| (0..8).map(|j| (r * 10 + j) as f32).collect())
            .collect();
        let want = sums(&per_rank);
        for data in simulate(per_rank) {
            assert_eq!(data, want);
        }
    }

    #[test]
    fn three_ranks_sum() {
        let per_rank: Vec<Vec<f32>> = (0..3)
            .map(|r| (0..9).map(|j| (r as f32) - (j as f32) * 0.5).collect())
            .collect();
        let want = sums(&per_rank);
        for data in simulate(per_rank) {
            assert_eq!(data, want);
        }
    }

    #[test]
    fn single_rank_is_noop_and_empty_is_ok() {
        let (tx, rx) = mpsc::channel();
        let mut link = SimLink { tx, rx };
        let mut data = vec![1.0, 2.0];
        all_reduce_sum(&mut link, 0, 1, &mut data).unwrap();
        assert_eq!(data, vec![1.0, 2.0]);
        all_reduce_sum(&mut link, 0, 4, &mut []).unwrap();
    }

    #[test]
    fn validation_errors() {
        let (tx, rx) = mpsc::channel();
        let mut link = SimLink { tx, rx };
        assert!(all_reduce_sum(&mut link, 0, 0, &mut [1.0]).is_err());
        assert!(all_reduce_sum(&mut link, 2, 2, &mut [1.0, 2.0]).is_err());
        assert!(all_reduce_sum(&mut link, 0, 4, &mut [1.0, 2.0, 3.0]).is_err());
    }

    #[test]
    fn gather_collects_every_rank_chunk() {
        let per_rank: Vec<Vec<f32>> = (0..4).map(|r| vec![r as f32, r as f32 + 0.5]).collect();
        for out in simulate_gather(per_rank) {
            assert_eq!(out, vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]);
        }
    }

    #[test]
    fn broadcast_sends_root_data_to_all() {
        let per_rank: Vec<Vec<f32>> = (0..4).map(|r| vec![r as f32, r as f32, r as f32]).collect();
        for data in simulate_broadcast(per_rank.clone(), 0) {
            assert_eq!(data, vec![0.0; 3]);
        }
        for data in simulate_broadcast(per_rank, 2) {
            assert_eq!(data, vec![2.0; 3]);
        }
    }

    #[test]
    fn gather_and_broadcast_validation() {
        let (tx, rx) = mpsc::channel();
        let mut link = SimLink { tx, rx };
        let mut out = vec![0.0; 4];
        assert!(all_gather(&mut link, 0, 0, &[1.0], &mut out).is_err());
        assert!(all_gather(&mut link, 1, 1, &[1.0], &mut out).is_err());
        assert!(all_gather(&mut link, 0, 2, &[1.0], &mut out[..3]).is_err());
        assert!(broadcast(&mut link, 0, 0, 0, &mut [1.0]).is_err());
        assert!(broadcast(&mut link, 0, 2, 2, &mut [1.0]).is_err());
        let mut single = vec![3.0];
        broadcast(&mut link, 0, 1, 0, &mut single).unwrap();
        assert_eq!(single, vec![3.0]);
    }

    #[test]
    fn all_to_all_mesh_transposes_chunks() {
        let world = 4;
        let chunk = 2;
        let per_rank: Vec<Vec<f32>> = (0..world)
            .map(|r| {
                (0..world)
                    .flat_map(|d| [(r * 10 + d) as f32, (r * 10 + d) as f32 + 0.5])
                    .collect()
            })
            .collect();
        for (r, recv) in simulate_all_to_all_mesh(per_rank).into_iter().enumerate() {
            let want: Vec<f32> = (0..world)
                .flat_map(|s| {
                    let base = s * 10 + r;
                    [base as f32, base as f32 + 0.5]
                })
                .collect();
            assert_eq!(recv.len(), world * chunk);
            assert_eq!(recv, want);
        }
    }

    #[test]
    fn all_to_all_mesh_validation() {
        let (tx, _rx) = mpsc::channel();
        let mut link = SimMesh {
            tx: vec![tx],
            rx: vec![None],
        };
        let mut recv = vec![0.0; 4];
        assert!(all_to_all_mesh(&mut link, 0, 0, &[1.0], &mut recv).is_err());
        assert!(all_to_all_mesh(&mut link, 2, 2, &[1.0], &mut recv).is_err());
        assert!(all_to_all_mesh(&mut link, 0, 2, &[1.0, 2.0, 3.0], &mut recv[..3]).is_err());
        assert!(all_to_all_mesh(&mut link, 0, 2, &[1.0, 2.0], &mut recv[..3]).is_err());
        let mut one = vec![0.0, 0.0];
        all_to_all_mesh(&mut link, 0, 1, &[4.0, 5.0], &mut one).unwrap();
        assert_eq!(one, vec![4.0, 5.0]);
    }
}
