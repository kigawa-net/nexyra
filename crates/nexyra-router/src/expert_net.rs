//! ランク間の Expert 配置とトークン転送（リファレンス実装）。
//!
//! [`Routing`] の割り当てを Expert の所有者ランクへ送り、各ランクが自分の
//! Expert だけを計算して結果を返す。[`exchange_tokens`] は推論用で、グラフ
//! （自動微分）には接続しない。トークンの行は `f32` の配列として転送する。
//!
//! 転送は「全ピアへ送信 → 全ピアから受信 → 結果を返送 → 結果を受信」の
//! 4 フェーズ。全ランクが同じ順で呼ぶこと。送信バッファが詰まるほど大きい
//! データでは、ピアごとの非同期送信が必要（将来の WAN 対応）。

use std::collections::BTreeMap;

use nexyra_core::{Error, Result};

use crate::Routing;

/// Expert 番号から所有ランクへの対応。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertPlacement {
    owners: Vec<usize>,
    world: usize,
}

impl ExpertPlacement {
    /// `owners[e]` を Expert `e` の所有ランクとして作る。
    ///
    /// `world == 0`、`owners` が空、または `owners[e] >= world` はエラー。
    pub fn new(owners: Vec<usize>, world: usize) -> Result<Self> {
        if world == 0 {
            return Err(Error::invalid_argument(
                "expert: world must be greater than 0",
            ));
        }
        if owners.is_empty() {
            return Err(Error::invalid_argument("expert: no experts"));
        }
        if let Some(&bad) = owners.iter().find(|&&o| o >= world) {
            return Err(Error::invalid_argument(format!(
                "expert: owner rank {bad} is outside world {world}"
            )));
        }
        Ok(Self { owners, world })
    }

    /// ワールドサイズ。
    pub fn world(&self) -> usize {
        self.world
    }

    /// Expert 数。
    pub fn len(&self) -> usize {
        self.owners.len()
    }

    /// Expert が 1 つも無いか。
    pub fn is_empty(&self) -> bool {
        self.owners.is_empty()
    }

    /// Expert `expert` の所有ランク。
    pub fn owner(&self, expert: usize) -> Result<usize> {
        self.owners
            .get(expert)
            .copied()
            .ok_or_else(|| Error::invalid_argument(format!("expert: unknown expert {expert}")))
    }

    /// `rank` が所有する Expert 番号。
    pub fn experts_of(&self, rank: usize) -> Vec<usize> {
        self.owners
            .iter()
            .enumerate()
            .filter(|&(_, &o)| o == rank)
            .map(|(e, _)| e)
            .collect()
    }
}

/// ランク間のメッセージ転送。
///
/// `send_to` / `recv_from` は相手と対になって呼ばれること。実装は 1 メッセージを
/// 1 フレームとして扱う（空メッセージも送る）。
pub trait TokenLink {
    /// `to` ランクへ `data` を送る。
    fn send_to(&mut self, to: usize, data: &[f32]) -> Result<()>;
    /// `from` ランクから次のメッセージを受け取る。
    fn recv_from(&mut self, from: usize) -> Result<Vec<f32>>;
}

/// TCP 上の [`TokenLink`]。ピアごとに送信用・受信用の接続を 1 本ずつ持つ。
///
/// 各接続は `nexyra_protocol::Connection`。メッセージは `TensorMeta` + チャンクで
/// 送るので 16 MiB を超えるパケットも分割される。
pub struct TcpTokenLink {
    outgoing: Vec<Option<nexyra_protocol::MuxConnection>>,
    incoming: Vec<Option<nexyra_protocol::MuxConnection>>,
    stream: u32,
}

impl TcpTokenLink {
    /// ピアごとの接続から作る。自分のスロットは `None` でよい。
    ///
    /// `outgoing` と `incoming` の長さが違う、または空の場合はエラー。
    pub fn new(
        outgoing: Vec<Option<nexyra_protocol::Connection>>,
        incoming: Vec<Option<nexyra_protocol::Connection>>,
    ) -> Result<Self> {
        if outgoing.is_empty() || outgoing.len() != incoming.len() {
            return Err(Error::invalid_argument(
                "expert: outgoing and incoming must have the same non-zero length",
            ));
        }
        Ok(Self {
            outgoing: outgoing
                .into_iter()
                .map(|c| c.map(nexyra_protocol::MuxConnection::new))
                .collect(),
            incoming: incoming
                .into_iter()
                .map(|c| c.map(nexyra_protocol::MuxConnection::new))
                .collect(),
            stream: 1,
        })
    }

    /// ワールドサイズ。
    pub fn world(&self) -> usize {
        self.outgoing.len()
    }
}

impl TokenLink for TcpTokenLink {
    fn send_to(&mut self, to: usize, data: &[f32]) -> Result<()> {
        let mux = self
            .outgoing
            .get_mut(to)
            .and_then(|c| c.as_mut())
            .ok_or_else(|| Error::invalid_argument(format!("expert: no outgoing link to {to}")))?;
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for value in data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let meta = nexyra_protocol::TensorMeta {
            name: "expert".to_string(),
            dtype: 0,
            shape: vec![data.len() as u64],
            data_len: bytes.len() as u64,
            chunk_size: nexyra_protocol::MAX_PAYLOAD as u32,
        };
        nexyra_protocol::send_tensor(mux, self.stream, &meta, &bytes)
    }

    fn recv_from(&mut self, from: usize) -> Result<Vec<f32>> {
        let mux = self
            .incoming
            .get_mut(from)
            .and_then(|c| c.as_mut())
            .ok_or_else(|| {
                Error::invalid_argument(format!("expert: no incoming link from {from}"))
            })?;
        let (_, bytes) = nexyra_protocol::recv_tensor(mux, self.stream)?;
        if bytes.len() % 4 != 0 {
            return Err(Error::shape(
                "expert: received payload length is not a multiple of 4",
            ));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

/// 転送レコード内のメタデータ数（expert, token, weight）。
const OUT_META: usize = 3;
/// 返送レコード内のメタデータ数（expert, token）。
const BACK_META: usize = 2;

fn as_index(value: f32, what: &str) -> Result<usize> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value > 16_777_216.0 {
        return Err(Error::invalid_argument(format!(
            "expert: invalid {what} index {value}"
        )));
    }
    Ok(value as usize)
}

fn as_weight(value: f32) -> Result<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::invalid_argument("expert: weight is not finite"))
    }
}

/// ルーティング結果に従ってトークンを Expert 所有者へ送り、出力を合成する。
///
/// - `x` は `routing.tokens * hidden` の行優先 `f32`。
/// - `compute(expert, rows, count)` は `count * hidden` の入力を計算し、
///   同じ長さの出力を返すこと。呼び出しは Expert ごとにまとめて行う。
/// - 戻り値は `[tokens, hidden]`。重みは元のランクで掛けて足し合わせる。
/// - すべてのランクが同じ `routing`（同じトークン数）で呼ぶこと。
///
/// 送信・受信の順序は `send_to` を全ピア、`recv_from` を全ピアの順。実装は
/// 相手が受信を開始していなくても送信が完了できる必要がある。
pub fn exchange_tokens<L, F>(
    link: &mut L,
    rank: usize,
    placement: &ExpertPlacement,
    routing: &Routing,
    x: &[f32],
    hidden: usize,
    mut compute: F,
) -> Result<Vec<f32>>
where
    L: TokenLink,
    F: FnMut(usize, &[f32], usize) -> Result<Vec<f32>>,
{
    let world = placement.world();
    if rank >= world {
        return Err(Error::invalid_argument(format!(
            "expert: rank {rank} is outside world {world}"
        )));
    }
    if hidden == 0 {
        return Err(Error::invalid_argument(
            "expert: hidden must be greater than 0",
        ));
    }
    if routing.tokens == 0 {
        return Ok(Vec::new());
    }
    if routing.experts != placement.len() {
        return Err(Error::invalid_argument(format!(
            "expert: routing has {} experts, placement has {}",
            routing.experts,
            placement.len()
        )));
    }
    let want = routing.tokens.checked_mul(hidden).ok_or(Error::Overflow)?;
    if x.len() != want {
        return Err(Error::shape(format!(
            "expert: expected x.len()={want}, got {}",
            x.len()
        )));
    }
    if routing.assignments.len() != routing.tokens {
        return Err(Error::shape(
            "expert: routing.assignments length does not match tokens",
        ));
    }

    // 自分の担当はローカルで、それ以外は所有者ランク宛てのパケットに詰める。
    let mut packets = vec![Vec::new(); world];
    let mut local: BTreeMap<usize, Vec<(usize, f32, usize)>> = BTreeMap::new();
    for (token, scores) in routing.assignments.iter().enumerate() {
        for score in scores {
            let owner = placement.owner(score.expert)?;
            let weight = as_weight(score.weight)?;
            if owner == rank {
                local
                    .entry(score.expert)
                    .or_default()
                    .push((token, weight, token * hidden));
            } else {
                let packet = &mut packets[owner];
                packet.push(score.expert as f32);
                packet.push(token as f32);
                packet.push(weight);
                packet.extend_from_slice(&x[token * hidden..(token + 1) * hidden]);
            }
        }
    }
    for (to, packet) in packets.iter().enumerate() {
        if to != rank {
            link.send_to(to, packet)?;
        }
    }

    // 他ランクから届いた割り当て。Expert ごとにまとめて計算する。
    let mut incoming: BTreeMap<usize, Vec<(usize, usize, Vec<f32>)>> = BTreeMap::new();
    let record = OUT_META + hidden;
    for from in 0..world {
        if from == rank {
            continue;
        }
        let data = link.recv_from(from)?;
        if data.len() % record != 0 {
            return Err(Error::shape(format!(
                "expert: packet from {from} has {} floats, not a multiple of {record}",
                data.len()
            )));
        }
        for chunk in data.chunks_exact(record) {
            let expert = as_index(chunk[0], "expert")?;
            let token = as_index(chunk[1], "token")?;
            as_weight(chunk[2])?;
            if placement.owner(expert)? != rank {
                return Err(Error::invalid_argument(format!(
                    "expert: rank {rank} received expert {expert} that it does not own"
                )));
            }
            if token >= routing.tokens {
                return Err(Error::invalid_argument(format!(
                    "expert: token {token} is outside {}",
                    routing.tokens
                )));
            }
            incoming
                .entry(expert)
                .or_default()
                .push((from, token, chunk[OUT_META..].to_vec()));
        }
    }

    // ローカル Expert を計算し、結果を出力へ足す。
    let mut out = vec![0.0f32; want];
    for (expert, rows) in local {
        let mut batch = Vec::with_capacity(rows.len() * hidden);
        for (_, _, offset) in &rows {
            batch.extend_from_slice(&x[*offset..*offset + hidden]);
        }
        let y = compute(expert, &batch, rows.len())?;
        if y.len() != batch.len() {
            return Err(Error::shape(format!(
                "expert: compute returned {} floats, expected {}",
                y.len(),
                batch.len()
            )));
        }
        for (i, (token, weight, _)) in rows.iter().enumerate() {
            let dst = &mut out[token * hidden..(token + 1) * hidden];
            for (o, v) in dst.iter_mut().zip(&y[i * hidden..(i + 1) * hidden]) {
                *o += weight * v;
            }
        }
    }

    // 他ランクの Expert を計算し、結果を依頼元へ返す。
    let mut back = vec![Vec::new(); world];
    for (expert, rows) in incoming {
        let mut batch = Vec::with_capacity(rows.len() * hidden);
        for (_, _, row) in &rows {
            batch.extend_from_slice(row);
        }
        let y = compute(expert, &batch, rows.len())?;
        if y.len() != batch.len() {
            return Err(Error::shape(format!(
                "expert: compute returned {} floats, expected {}",
                y.len(),
                batch.len()
            )));
        }
        for (i, (from, token, _)) in rows.iter().enumerate() {
            back[*from].push(expert as f32);
            back[*from].push(*token as f32);
            back[*from].extend_from_slice(&y[i * hidden..(i + 1) * hidden]);
        }
    }
    for (to, packet) in back.iter().enumerate() {
        if to != rank {
            link.send_to(to, packet)?;
        }
    }

    // 自分の依頼に対する結果を受けて合成する。
    let back_record = BACK_META + hidden;
    for from in 0..world {
        if from == rank {
            continue;
        }
        let data = link.recv_from(from)?;
        if data.len() % back_record != 0 {
            return Err(Error::shape(format!(
                "expert: result packet from {from} has {} floats, not a multiple of {back_record}",
                data.len()
            )));
        }
        for chunk in data.chunks_exact(back_record) {
            let expert = as_index(chunk[0], "expert")?;
            let token = as_index(chunk[1], "token")?;
            if token >= routing.tokens {
                return Err(Error::invalid_argument(format!(
                    "expert: token {token} is outside {}",
                    routing.tokens
                )));
            }
            let weight = routing.assignments[token]
                .iter()
                .find(|s| s.expert == expert)
                .map(|s| s.weight)
                .ok_or_else(|| {
                    Error::invalid_argument(format!(
                        "expert: result for unknown assignment (token {token}, expert {expert})"
                    ))
                })?;
            let dst = &mut out[token * hidden..(token + 1) * hidden];
            for (o, v) in dst.iter_mut().zip(&chunk[BACK_META..]) {
                *o += weight * v;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::thread;

    use super::*;
    use crate::ExpertScore;
    use std::net::TcpListener;
    use std::time::Duration;

    fn tcp_pair() -> (nexyra_protocol::Connection, nexyra_protocol::Connection) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = thread::spawn(move || {
            nexyra_protocol::Connection::connect(&addr.to_string(), Duration::from_secs(5)).unwrap()
        });
        let (stream, _) = listener.accept().unwrap();
        (
            client.join().unwrap(),
            nexyra_protocol::Connection::new(stream).unwrap(),
        )
    }

    struct SimLink {
        tx: Vec<Sender<Vec<f32>>>,
        rx: Vec<Option<Receiver<Vec<f32>>>>,
    }

    impl TokenLink for SimLink {
        fn send_to(&mut self, to: usize, data: &[f32]) -> Result<()> {
            self.tx[to]
                .send(data.to_vec())
                .map_err(|e| Error::io(format!("expert send: {e}")))
        }

        fn recv_from(&mut self, from: usize) -> Result<Vec<f32>> {
            self.rx[from]
                .as_ref()
                .expect("receiver")
                .recv()
                .map_err(|e| Error::io(format!("expert recv: {e}")))
        }
    }

    /// 全ランク分のメッシュを作る。
    fn mesh(world: usize) -> Vec<SimLink> {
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
        (0..world)
            .map(|rank| SimLink {
                tx: senders[rank]
                    .iter()
                    .map(|s| s.clone().expect("sender"))
                    .collect(),
                rx: receivers[rank]
                    .iter_mut()
                    .enumerate()
                    .map(|(i, r)| if i == rank { None } else { r.take() })
                    .collect(),
            })
            .collect()
    }

    fn routing(tokens: usize) -> Routing {
        let assignments = (0..tokens)
            .map(|t| {
                vec![
                    ExpertScore {
                        expert: (t * 2) % 4,
                        weight: 0.75,
                    },
                    ExpertScore {
                        expert: (t * 2 + 1) % 4,
                        weight: 0.25,
                    },
                ]
            })
            .collect::<Vec<_>>();
        let mut load = vec![0usize; 4];
        for a in &assignments {
            for s in a {
                load[s.expert] += 1;
            }
        }
        Routing {
            tokens,
            experts: 4,
            assignments,
            load,
        }
    }

    fn compute(expert: usize, rows: &[f32], count: usize) -> Result<Vec<f32>> {
        assert_eq!(rows.len() % count, 0);
        Ok(rows.iter().map(|v| (v + expert as f32) * 0.5).collect())
    }

    #[test]
    fn placement_validates() {
        let p = ExpertPlacement::new(vec![0, 1, 2, 1], 3).unwrap();
        assert_eq!(p.world(), 3);
        assert_eq!(p.len(), 4);
        assert_eq!(p.owner(3).unwrap(), 1);
        assert_eq!(p.experts_of(1), vec![1, 3]);
        assert_eq!(p.experts_of(0), vec![0]);
        assert!(ExpertPlacement::new(vec![0], 0).is_err());
        assert!(ExpertPlacement::new(vec![], 2).is_err());
        assert!(ExpertPlacement::new(vec![2], 2).is_err());
        assert!(p.owner(9).is_err());
    }

    #[test]
    fn exchange_matches_local_compute() {
        let world = 3;
        let hidden = 3;
        let tokens = 5;
        let placement = ExpertPlacement::new(vec![0, 1, 2, 1], world).unwrap();
        let routing = routing(tokens);
        let x: Vec<f32> = (0..tokens * hidden).map(|i| i as f32 * 0.5 - 2.0).collect();

        let links = mesh(world).into_iter().enumerate();
        let handles: Vec<_> = links
            .map(|(rank, mut link)| {
                let placement = placement.clone();
                let routing = routing.clone();
                let x = x.clone();
                thread::spawn(move || {
                    exchange_tokens(&mut link, rank, &placement, &routing, &x, hidden, compute)
                        .unwrap()
                })
            })
            .collect();

        let mut want = vec![0.0f32; tokens * hidden];
        for (t, scores) in routing.assignments.iter().enumerate() {
            for score in scores {
                for h in 0..hidden {
                    let row = x[t * hidden + h];
                    want[t * hidden + h] +=
                        score.weight * compute(score.expert, &[row], 1).unwrap()[0];
                }
            }
        }
        for handle in handles {
            let got = handle.join().unwrap();
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-6, "{g} vs {w}");
            }
        }
    }

    #[test]
    fn exchange_over_tcp_two_ranks() {
        let (out0, in1) = tcp_pair();
        let (out1, in0) = tcp_pair();
        let world = 2;
        let hidden = 2;
        let tokens = 4;
        let placement = ExpertPlacement::new(vec![0, 1, 0, 1], world).unwrap();
        let routing = routing(tokens);
        let x: Vec<f32> = (0..tokens * hidden)
            .map(|i| i as f32 * 0.25 - 1.0)
            .collect();

        let mut want = vec![0.0f32; tokens * hidden];
        for (t, scores) in routing.assignments.iter().enumerate() {
            for score in scores {
                for h in 0..hidden {
                    let row = x[t * hidden + h];
                    want[t * hidden + h] +=
                        score.weight * compute(score.expert, &[row], 1).unwrap()[0];
                }
            }
        }

        let run = |rank: usize, mut link: TcpTokenLink| {
            let placement = placement.clone();
            let routing = routing.clone();
            let x = x.clone();
            thread::spawn(move || {
                exchange_tokens(&mut link, rank, &placement, &routing, &x, hidden, compute).unwrap()
            })
        };
        let l0 = TcpTokenLink::new(vec![None, Some(out0)], vec![None, Some(in0)]).unwrap();
        let l1 = TcpTokenLink::new(vec![Some(out1), None], vec![Some(in1), None]).unwrap();
        let h0 = run(0, l0);
        let h1 = run(1, l1);
        for handle in [h0, h1] {
            let got = handle.join().unwrap();
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-6, "{g} vs {w}");
            }
        }
    }

    #[test]
    fn rejects_bad_shapes() {
        let (tx, _rx) = mpsc::channel();
        let mut link = SimLink {
            tx: vec![tx],
            rx: vec![None],
        };
        let placement = ExpertPlacement::new(vec![0], 1).unwrap();
        let routing = routing(2);
        assert!(
            exchange_tokens(&mut link, 0, &placement, &routing, &[0.0; 5], 3, compute).is_err()
        );
        assert!(
            exchange_tokens(&mut link, 1, &placement, &routing, &[0.0; 6], 3, compute).is_err()
        );
        let mut bad = routing.clone();
        bad.experts = 9;
        assert!(exchange_tokens(&mut link, 0, &placement, &bad, &[0.0; 6], 3, compute).is_err());
    }
}
