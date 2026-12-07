//! # nexyra-neural
//!
//! ニューラルモジュール（Attention・FFN・RMSNorm・Embedding・TransformerBlock）。
//!
//! 各モジュールは [`Graph`] 上のパラメータ葉ノード（[`NodeId`]）を保持し、
//! `forward` で演算ノードを追加して出力ノードを返す。パラメータの初期化は
//! 外部 crate を使わない決定的な線形合同法（[`Lcg`]）で行うため、同じ seed なら
//! 常に同じ値になる。入力は rank-2 `[seq, hidden]` を想定する。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use nexyra_autograd::{Graph, NodeId};
use nexyra_compute::Backend;
use nexyra_core::{Error, Result};
use nexyra_tensor::{Shape, Tensor};
use rayon::prelude::*;

pub mod kv;
pub mod quant;

pub use kv::KvColumn;
pub use quant::QuantizedLinear;

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-neural";

/// 正規化の `eps`。
const NORM_EPS: f32 = 1e-5;
/// 因果マスクに使う大きな負値。
const MASK_VALUE: f32 = -1e9;

/// 決定的な線形合同法による乱数生成器（初期化専用。暗号用途ではない）。
#[derive(Debug, Clone)]
pub struct Lcg {
    state: u64,
}

impl Lcg {
    /// seed から生成する。seed は一度混ぜられるので、小さな値でも偏らない。
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self {
            state: z ^ (z >> 31),
        }
    }

    /// 次の値を `[-1, 1)` の一様乱数として返す。
    pub fn next_f32(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // 上位 24 bit を使う。
        let bits = (self.state >> 40) as f32;
        bits / (1u32 << 23) as f32 - 1.0
    }
}

/// 親の seed と通し番号から子の seed を作る。
fn sub_seed(seed: u64, k: u64) -> u64 {
    Lcg::new(seed ^ k.wrapping_mul(0xD6E8_FEB8_6659_FD93)).state
}

/// 学習時の dropout。`x` と同じ形のマスクを掛ける。
///
/// `p` は `[0, 1)`。`p == 0` なら `x` をそのまま返す。推論では呼ばない。
/// マスクは `1/(1-p)` でスケールする（inverted dropout）。
pub fn dropout(
    graph: &mut Graph,
    be: &impl Backend,
    x: NodeId,
    p: f32,
    rng: &mut Lcg,
) -> Result<NodeId> {
    if !(0.0..1.0).contains(&p) {
        return Err(Error::invalid_argument("dropout p must be in [0, 1)"));
    }
    if p == 0.0 {
        return Ok(x);
    }
    let shape = graph.value(x)?.shape().clone();
    let scale = 1.0 / (1.0 - p);
    let mut data = Vec::with_capacity(shape.numel());
    for _ in 0..shape.numel() {
        let r = (rng.next_f32() + 1.0) * 0.5;
        data.push(if r < p { 0.0 } else { scale });
    }
    let mask = graph.leaf(Tensor::from_vec(shape, data)?, false);
    graph.mul(be, x, mask)
}

fn tensor(dims: &[usize], data: Vec<f32>) -> Result<Tensor> {
    Tensor::from_vec(Shape::new(dims.to_vec())?, data)
}

/// `[-scale, scale)` の一様乱数で埋めたパラメータ葉を作る。
fn random_param(graph: &mut Graph, dims: &[usize], scale: f32, seed: u64) -> Result<NodeId> {
    let n: usize = dims.iter().product();
    let mut rng = Lcg::new(seed);
    let data = (0..n).map(|_| rng.next_f32() * scale).collect();
    Ok(graph.leaf(tensor(dims, data)?, true))
}

fn constant_param(graph: &mut Graph, dims: &[usize], value: f32) -> Result<NodeId> {
    let n: usize = dims.iter().product();
    Ok(graph.leaf(tensor(dims, vec![value; n])?, true))
}

/// 全結合層 `y = x W (+ b)`。`weight` は `[in, out]`、`bias` は `[out]`。
#[derive(Debug, Clone)]
pub struct Linear {
    weight: NodeId,
    bias: Option<NodeId>,
    in_features: usize,
    out_features: usize,
}

impl Linear {
    /// バイアス付きで初期化する。重みは `±1/sqrt(in)` の一様乱数、バイアスは 0。
    pub fn init(
        graph: &mut Graph,
        in_features: usize,
        out_features: usize,
        seed: u64,
    ) -> Result<Self> {
        let mut l = Self::init_no_bias(graph, in_features, out_features, seed)?;
        l.bias = Some(constant_param(graph, &[out_features], 0.0)?);
        Ok(l)
    }

    /// バイアスなしで初期化する（Attention のヘッド射影が使う）。
    pub fn init_no_bias(
        graph: &mut Graph,
        in_features: usize,
        out_features: usize,
        seed: u64,
    ) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(Error::invalid_argument(
                "Linear: dimensions must be non-zero",
            ));
        }
        let scale = 1.0 / (in_features as f32).sqrt();
        let weight = random_param(graph, &[in_features, out_features], scale, seed)?;
        Ok(Self {
            weight,
            bias: None,
            in_features,
            out_features,
        })
    }

    /// 入力次元。
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// 出力次元。
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// 重みノード `[in, out]`。
    pub fn weight(&self) -> NodeId {
        self.weight
    }

    /// バイアスノード `[out]`（なしなら `None`）。
    pub fn bias(&self) -> Option<NodeId> {
        self.bias
    }

    /// 学習対象のパラメータノード。
    pub fn params(&self) -> Vec<NodeId> {
        std::iter::once(self.weight).chain(self.bias).collect()
    }

    /// `x[seq, in]` → `[seq, out]`。
    pub fn forward(&self, graph: &mut Graph, be: &impl Backend, x: NodeId) -> Result<NodeId> {
        let y = graph.matmul(be, x, self.weight)?;
        match self.bias {
            Some(b) => graph.broadcast_add(be, y, b),
            None => Ok(y),
        }
    }
}

/// RMSNorm。`weight` は `[hidden]`（初期値 1）。
#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: NodeId,
    eps: f32,
}

impl RmsNorm {
    /// 重み 1 で初期化する。`seed` は他モジュールと init の形を揃えるためのもので使わない。
    pub fn init(graph: &mut Graph, hidden: usize, _seed: u64) -> Result<Self> {
        if hidden == 0 {
            return Err(Error::invalid_argument("RmsNorm: hidden must be non-zero"));
        }
        Ok(Self {
            weight: constant_param(graph, &[hidden], 1.0)?,
            eps: NORM_EPS,
        })
    }

    /// 学習対象のパラメータノード。
    pub fn params(&self) -> Vec<NodeId> {
        vec![self.weight]
    }

    /// 重みノード `[hidden]`。
    pub fn weight(&self) -> NodeId {
        self.weight
    }

    /// `x[seq, hidden]` → 同形状。
    pub fn forward(&self, graph: &mut Graph, be: &impl Backend, x: NodeId) -> Result<NodeId> {
        graph.rms_norm(be, x, self.weight, self.eps)
    }
}

/// 埋め込み表 `table[vocab, hidden]`。
#[derive(Debug, Clone)]
pub struct Embedding {
    table: NodeId,
}

impl Embedding {
    /// `±1/sqrt(hidden)` の一様乱数で初期化する。
    pub fn init(graph: &mut Graph, vocab: usize, hidden: usize, seed: u64) -> Result<Self> {
        if vocab == 0 || hidden == 0 {
            return Err(Error::invalid_argument(
                "Embedding: dimensions must be non-zero",
            ));
        }
        let scale = 1.0 / (hidden as f32).sqrt();
        Ok(Self {
            table: random_param(graph, &[vocab, hidden], scale, seed)?,
        })
    }

    /// 学習対象のパラメータノード。
    pub fn params(&self) -> Vec<NodeId> {
        vec![self.table]
    }

    /// 埋め込み表ノード `[vocab, hidden]`。
    pub fn table(&self) -> NodeId {
        self.table
    }

    /// トークン ID 列 → `[ids.len(), hidden]`。範囲外は `Error::IndexOutOfBounds`。
    pub fn forward(&self, graph: &mut Graph, be: &impl Backend, ids: &[u32]) -> Result<NodeId> {
        graph.gather_rows(be, self.table, ids)
    }
}

/// 2 層 FFN `down(silu(up(x)))`。中間次元は `4 * hidden`。
#[derive(Debug, Clone)]
pub struct FeedForward {
    up: Linear,
    down: Linear,
}

impl FeedForward {
    /// 初期化する。
    pub fn init(graph: &mut Graph, hidden: usize, seed: u64) -> Result<Self> {
        let inner = hidden
            .checked_mul(4)
            .ok_or_else(|| Error::invalid_argument("FeedForward: hidden too large"))?;
        Ok(Self {
            up: Linear::init(graph, hidden, inner, sub_seed(seed, 1))?,
            down: Linear::init(graph, inner, hidden, sub_seed(seed, 2))?,
        })
    }

    /// 学習対象のパラメータノード。
    pub fn params(&self) -> Vec<NodeId> {
        let mut p = self.up.params();
        p.extend(self.down.params());
        p
    }

    /// 中間へ広げる射影。
    pub fn up(&self) -> &Linear {
        &self.up
    }

    /// 隠れ次元へ戻す射影。
    pub fn down(&self) -> &Linear {
        &self.down
    }

    /// `x[seq, hidden]` → 同形状。
    pub fn forward(&self, graph: &mut Graph, be: &impl Backend, x: NodeId) -> Result<NodeId> {
        let h = self.up.forward(graph, be, x)?;
        let h = graph.silu(be, h)?;
        self.down.forward(graph, be, h)
    }
}

/// 1 ヘッド分の射影。
#[derive(Debug, Clone)]
pub struct Head {
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
}

impl Head {
    /// クエリ射影。
    pub fn q(&self) -> &Linear {
        &self.wq
    }

    /// キー射影。
    pub fn k(&self) -> &Linear {
        &self.wk
    }

    /// バリュー射影。
    pub fn v(&self) -> &Linear {
        &self.wv
    }

    /// 出力射影。
    pub fn o(&self) -> &Linear {
        &self.wo
    }
}

/// 1 ヘッド分の KV cache。`k`/`v` は [`KvColumn`]（共有できる連続領域）。
#[derive(Debug, Clone, PartialEq)]
pub struct HeadCache {
    /// 過去のキー。
    pub k: KvColumn,
    /// 過去のバリュー。
    pub v: KvColumn,
    /// キャッシュ済みトークン数。
    pub len: usize,
}

/// 1 層（Attention）分の KV cache。推論専用で、勾配は流れない。
#[derive(Debug, Clone, PartialEq)]
pub struct LayerCache {
    /// ヘッドごとのキャッシュ。
    pub heads: Vec<HeadCache>,
    /// キャッシュ済みトークン数（全ヘッド共通）。
    pub len: usize,
}

/// マルチヘッド自己注意。ヘッドごとに `Wq/Wk/Wv/Wo` を別々に持つ（concat を使わない）。
///
/// 各ヘッドの出力 `ctx_h Wo_h`（`[seq, hidden]`）を加算し、最後に出力バイアスを足す。
#[derive(Debug, Clone)]
pub struct Attention {
    heads: Vec<Head>,
    out_bias: NodeId,
    num_heads: usize,
    head_dim: usize,
    causal: bool,
}

impl Attention {
    /// 初期化する。`hidden` は `num_heads` で割り切れること。
    ///
    /// `causal` が真なら未来のトークンを見ない（上三角に `-1e9` のマスクを足す）。
    pub fn init(
        graph: &mut Graph,
        hidden: usize,
        num_heads: usize,
        causal: bool,
        seed: u64,
    ) -> Result<Self> {
        if hidden == 0 || num_heads == 0 || hidden % num_heads != 0 {
            return Err(Error::invalid_argument(format!(
                "Attention: hidden {hidden} must be a non-zero multiple of num_heads {num_heads}"
            )));
        }
        let head_dim = hidden / num_heads;
        let mut heads = Vec::with_capacity(num_heads);
        for h in 0..num_heads as u64 {
            let s = sub_seed(seed, 10 + h);
            heads.push(Head {
                wq: Linear::init_no_bias(graph, hidden, head_dim, sub_seed(s, 1))?,
                wk: Linear::init_no_bias(graph, hidden, head_dim, sub_seed(s, 2))?,
                wv: Linear::init_no_bias(graph, hidden, head_dim, sub_seed(s, 3))?,
                wo: Linear::init_no_bias(graph, head_dim, hidden, sub_seed(s, 4))?,
            });
        }
        Ok(Self {
            heads,
            out_bias: constant_param(graph, &[hidden], 0.0)?,
            num_heads,
            head_dim,
            causal,
        })
    }

    /// ヘッド数。
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// 1 ヘッドの次元。
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// ヘッド一覧。
    pub fn heads(&self) -> &[Head] {
        &self.heads
    }

    /// 出力バイアスノード `[hidden]`。
    pub fn out_bias(&self) -> NodeId {
        self.out_bias
    }

    /// 因果マスクを使うか。
    pub fn causal(&self) -> bool {
        self.causal
    }

    /// 学習対象のパラメータノード。
    pub fn params(&self) -> Vec<NodeId> {
        let mut p: Vec<NodeId> = self
            .heads
            .iter()
            .flat_map(|h| [&h.wq, &h.wk, &h.wv, &h.wo])
            .flat_map(Linear::params)
            .collect();
        p.push(self.out_bias);
        p
    }

    /// `x[seq, hidden]` → 同形状。
    pub fn forward(&self, graph: &mut Graph, be: &impl Backend, x: NodeId) -> Result<NodeId> {
        let seq = match graph.value(x)?.shape().dims() {
            &[s, _] => s,
            d => {
                return Err(Error::shape(format!(
                    "Attention: expected [seq, hidden], got {d:?}"
                )))
            }
        };
        self.forward_masked(graph, be, x, 1, seq)
    }

    /// batch 対応の forward。`x[batch*seq, hidden]`（flattened）→ 同形状。
    ///
    /// scores は `[B*S, B*S]`。ブロック対角マスクで、サンプル b のクエリは
    /// サンプル b のキーだけを見る（`causal` なら各サンプル内で下三角）。
    /// メモリは O(B²S²)。`batch == 1` のとき [`Self::forward`] と同じ計算。
    pub fn forward_batched(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
        batch: usize,
        seq: usize,
    ) -> Result<NodeId> {
        if batch == 0 || seq == 0 {
            return Err(Error::invalid_argument(format!(
                "Attention: batch {batch} and seq {seq} must be non-zero"
            )));
        }
        match graph.value(x)?.shape().dims() {
            &[n, _] if n == batch * seq => {}
            d => {
                return Err(Error::shape(format!(
                    "Attention: expected [{}, hidden] for batch {batch} x seq {seq}, got {d:?}",
                    batch * seq
                )))
            }
        }
        self.forward_masked(graph, be, x, batch, seq)
    }

    /// 系列ごとの長さを指定したバッチ forward。`x` は `[batch * max_len, hidden]` で、
    /// 各系列は `max_len` 行に 0 パディングされている前提。
    ///
    /// マスクは「同じ系列・系列長未満・（causal なら）自分以前」だけを通す。
    /// パディング行の出力は不定なので、呼び出し側は有効長だけを使うこと。
    pub fn forward_batched_lengths(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
        batch: usize,
        max_len: usize,
        lengths: &[usize],
    ) -> Result<NodeId> {
        if batch == 0 || max_len == 0 || lengths.len() != batch {
            return Err(Error::invalid_argument(format!(
                "Attention: batch {batch}, max_len {max_len}, lengths {}",
                lengths.len()
            )));
        }
        if let Some(&bad) = lengths.iter().find(|&&l| l == 0 || l > max_len) {
            return Err(Error::invalid_argument(format!(
                "Attention: length {bad} is outside 1..={max_len}"
            )));
        }
        let n = batch * max_len;
        match graph.value(x)?.shape().dims() {
            &[rows, _] if rows == n => {}
            d => {
                return Err(Error::shape(format!(
                    "Attention: expected [{n}, hidden], got {d:?}"
                )))
            }
        }
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            let si = i / max_len;
            let li = lengths[si];
            for j in 0..n {
                let sj = j / max_len;
                let lj = lengths[sj];
                let visible = si == sj
                    && i % max_len < li
                    && j % max_len < lj
                    && (!self.causal || j % max_len <= i % max_len);
                if !visible {
                    m[i * n + j] = MASK_VALUE;
                }
            }
        }
        let mask = graph.leaf(tensor(&[n, n], m)?, false);
        self.forward_core(graph, be, x, n, Some(mask))
    }

    fn forward_masked(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
        batch: usize,
        seq: usize,
    ) -> Result<NodeId> {
        let n = batch * seq;
        let mask = if self.causal || batch > 1 {
            let mut m = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let same = i / seq == j / seq;
                    let visible = same && (!self.causal || j % seq <= i % seq);
                    if !visible {
                        m[i * n + j] = MASK_VALUE;
                    }
                }
            }
            Some(graph.leaf(tensor(&[n, n], m)?, false))
        } else {
            None
        };
        self.forward_core(graph, be, x, n, mask)
    }

    fn forward_core(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
        n: usize,
        mask: Option<NodeId>,
    ) -> Result<NodeId> {
        let inv_sqrt = 1.0 / (self.head_dim as f32).sqrt();
        let mut acc: Option<NodeId> = None;
        for head in &self.heads {
            let q = head.wq.forward(graph, be, x)?;
            let k = head.wk.forward(graph, be, x)?;
            let v = head.wv.forward(graph, be, x)?;
            let kt = graph.transpose(be, k)?;
            let scores = graph.matmul(be, q, kt)?;
            let mut scores = graph.scale(be, scores, inv_sqrt)?;
            if let Some(m) = mask {
                scores = graph.add(be, scores, m)?;
            }
            let probs = graph.softmax(be, scores, n, n)?;
            let ctx = graph.matmul(be, probs, v)?;
            let out = head.wo.forward(graph, be, ctx)?;
            acc = Some(match acc {
                None => out,
                Some(prev) => graph.add(be, prev, out)?,
            });
        }
        let sum = acc.ok_or_else(|| Error::invalid_argument("Attention: no heads"))?;
        graph.broadcast_add(be, sum, self.out_bias)
    }

    /// 空の KV cache を作る。
    pub fn new_cache(&self) -> LayerCache {
        LayerCache {
            heads: (0..self.num_heads)
                .map(|_| HeadCache {
                    k: KvColumn::new(self.head_dim),
                    v: KvColumn::new(self.head_dim),
                    len: 0,
                })
                .collect(),
            len: 0,
        }
    }

    /// KV cache を使った推論専用ステップ。`x_new[t, hidden]` → `[t, hidden]`。
    ///
    /// `start_pos` は `cache.len` と一致する必要がある（不一致は `InvalidArgument`）。
    /// 各ヘッドで「キャッシュ + 新規」の K/V を定数 leaf（`requires_grad = false`）として
    /// 組み立てるため、**過去の K/V へ勾配は流れない**（学習には使えない）。
    /// マスクは絶対位置で、クエリ `start_pos + i` はキー `0..=start_pos + i` だけを見る。
    /// 計算後に新規の K/V をキャッシュへ追記する（失敗時はキャッシュを変更しない）。
    /// 毎ステップ `head_dim × (start_pos + t)` 個の f32 のコピーが発生する。batch 非対応。
    pub fn forward_step(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x_new: NodeId,
        cache: &mut LayerCache,
        start_pos: usize,
    ) -> Result<NodeId> {
        let t = match graph.value(x_new)?.shape().dims() {
            &[t, _] => t,
            d => {
                return Err(Error::shape(format!(
                    "Attention: expected [t, hidden], got {d:?}"
                )))
            }
        };
        if start_pos != cache.len || cache.heads.len() != self.num_heads {
            return Err(Error::invalid_argument(format!(
                "Attention: start_pos {start_pos} must equal cache.len {} (heads {}/{})",
                cache.len,
                cache.heads.len(),
                self.num_heads
            )));
        }
        let total = start_pos + t;
        let hd = self.head_dim;
        let mask = if self.causal {
            let mut m = vec![0.0; t * total];
            for i in 0..t {
                for j in start_pos + i + 1..total {
                    m[i * total + j] = MASK_VALUE;
                }
            }
            Some(graph.leaf(tensor(&[t, total], m)?, false))
        } else {
            None
        };
        let inv_sqrt = 1.0 / (hd as f32).sqrt();
        let mut acc: Option<NodeId> = None;
        let mut appended: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(self.num_heads);
        for (head, hc) in self.heads.iter().zip(&cache.heads) {
            if hc.len != start_pos || hc.k.len() != start_pos || hc.v.len() != start_pos {
                return Err(Error::invalid_argument(
                    "Attention: inconsistent head cache",
                ));
            }
            let q = head.wq.forward(graph, be, x_new)?;
            let k = head.wk.forward(graph, be, x_new)?;
            let v = head.wv.forward(graph, be, x_new)?;
            let k_new = graph.value(k)?.to_vec();
            let v_new = graph.value(v)?.to_vec();
            // グラフの葉は所有権を取るので、列全体を複製して渡す。
            let mut k_all = hc.k.gather();
            k_all.extend_from_slice(&k_new);
            let mut v_all = hc.v.gather();
            v_all.extend_from_slice(&v_new);
            let k_all = graph.leaf(tensor(&[total, hd], k_all)?, false);
            let v_all = graph.leaf(tensor(&[total, hd], v_all)?, false);
            let kt = graph.transpose(be, k_all)?;
            let scores = graph.matmul(be, q, kt)?;
            let mut scores = graph.scale(be, scores, inv_sqrt)?;
            if let Some(m) = mask {
                scores = graph.add(be, scores, m)?;
            }
            let probs = graph.softmax(be, scores, t, total)?;
            let ctx = graph.matmul(be, probs, v_all)?;
            let out = head.wo.forward(graph, be, ctx)?;
            acc = Some(match acc {
                None => out,
                Some(prev) => graph.add(be, prev, out)?,
            });
            appended.push((k_new, v_new));
        }
        let sum = acc.ok_or_else(|| Error::invalid_argument("Attention: no heads"))?;
        let out = graph.broadcast_add(be, sum, self.out_bias)?;
        for (hc, (k, v)) in cache.heads.iter_mut().zip(appended) {
            hc.k.extend_from_slice(&k);
            hc.v.extend_from_slice(&v);
            hc.len += t;
        }
        cache.len += t;
        Ok(out)
    }

    /// 系列ごとの KV cache を使い、各系列 1 トークンずつをまとめて処理する。
    ///
    /// `x_new` は `[batch, hidden]`、`caches[s]` は系列 `s` のキャッシュで
    /// `caches[s].len == start_positions[s]` を満たすこと。射影は全系列まとめて
    /// 計算し、注意だけ系列ごとに過去の K/V を連結して計算する。
    pub fn forward_step_batch(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x_new: NodeId,
        caches: &mut [LayerCache],
        start_positions: &[usize],
    ) -> Result<NodeId> {
        let batch = caches.len();
        if batch == 0 || start_positions.len() != batch {
            return Err(Error::invalid_argument(format!(
                "Attention: batch {batch} and start_positions {} must match and be non-zero",
                start_positions.len()
            )));
        }
        match graph.value(x_new)?.shape().dims() {
            &[rows, _] if rows == batch => {}
            d => {
                return Err(Error::shape(format!(
                    "Attention: expected [{batch}, hidden], got {d:?}"
                )))
            }
        }
        for (cache, &start) in caches.iter().zip(start_positions) {
            if cache.len != start || cache.heads.len() != self.num_heads {
                return Err(Error::invalid_argument(format!(
                    "Attention: start_pos {start} must equal cache.len {} (heads {}/{})",
                    cache.len,
                    cache.heads.len(),
                    self.num_heads
                )));
            }
        }
        let hd = self.head_dim;
        let inv_sqrt = 1.0 / (hd as f32).sqrt();
        let saved: Vec<Vec<(usize, usize, usize)>> = caches
            .iter()
            .map(|cache| {
                cache
                    .heads
                    .iter()
                    .map(|head| (head.len, head.k.len(), head.v.len()))
                    .collect()
            })
            .collect();
        let result = (|| -> Result<NodeId> {
            // 1. 射影と KV cache への追記（グラフ演算なので直列）。
            let num_heads = self.heads.len();
            let mut qs = Vec::with_capacity(num_heads);
            for (head_index, head) in self.heads.iter().enumerate() {
                let q = head.wq.forward(graph, be, x_new)?;
                let k = head.wk.forward(graph, be, x_new)?;
                let v = head.wv.forward(graph, be, x_new)?;
                let qv = graph.value(q)?.to_vec();
                let kv = graph.value(k)?.to_vec();
                let vv = graph.value(v)?.to_vec();
                for s in 0..batch {
                    let start = start_positions[s];
                    let head_cache = &mut caches[s].heads[head_index];
                    if head_cache.len != start
                        || head_cache.k.len() != start
                        || head_cache.v.len() != start
                    {
                        return Err(Error::invalid_argument(
                            "Attention: inconsistent head cache",
                        ));
                    }
                    head_cache.k.extend_from_slice(&kv[s * hd..(s + 1) * hd]);
                    head_cache.v.extend_from_slice(&vv[s * hd..(s + 1) * hd]);
                    head_cache.len += 1;
                }
                qs.push(qv);
            }

            // 2. スコアと注意（ヘッド × 系列で独立）。系列が 2 つ以上ある
            //    ときだけ並列にする。batch 1 では並列化の手間が費用を上回る。
            let score_one = |head_index: usize, s: usize, out: &mut [f32]| {
                let head_cache = &caches[s].heads[head_index];
                let total = head_cache.len;
                let qv = &qs[head_index][s * hd..(s + 1) * hd];
                let mut probs = vec![0.0f32; total];
                let mut max = f32::NEG_INFINITY;
                // 読み出しは連続領域（`as_slice`）をインデックスでなめる。
                // 行を取り出すイテレータを経由すると最適化が止まる。
                let k_all = head_cache.k.as_slice();
                for (j, prob) in probs.iter_mut().enumerate() {
                    let row = &k_all[j * hd..(j + 1) * hd];
                    let mut dot = 0.0f32;
                    for (qv_d, k_d) in qv.iter().zip(row) {
                        dot += qv_d * k_d;
                    }
                    let score = dot * inv_sqrt;
                    *prob = score;
                    if score > max {
                        max = score;
                    }
                }
                let mut sum = 0.0f32;
                for p in &mut probs {
                    *p = (*p - max).exp();
                    sum += *p;
                }
                if sum > 0.0 {
                    for p in &mut probs {
                        *p /= sum;
                    }
                }
                let v_all = head_cache.v.as_slice();
                for (d, slot) in out.iter_mut().enumerate() {
                    let mut value = 0.0f32;
                    for (j, &prob) in probs.iter().enumerate() {
                        value += prob * v_all[j * hd + d];
                    }
                    *slot = value;
                }
            };
            let mut ctx = vec![0.0f32; num_heads * batch * hd];
            if batch > 1 {
                ctx.par_chunks_mut(hd)
                    .enumerate()
                    .for_each(|(index, out)| score_one(index / batch, index % batch, out));
            } else {
                for (index, out) in ctx.chunks_mut(hd).enumerate() {
                    score_one(index / batch, index % batch, out);
                }
            }

            // 3. 出力投影とヘッドの合算（グラフ演算なので直列）。
            let mut acc: Option<NodeId> = None;
            for (head_index, head) in self.heads.iter().enumerate() {
                let rows = ctx[head_index * batch * hd..(head_index + 1) * batch * hd].to_vec();
                let ctx_node = graph.leaf(tensor(&[batch, hd], rows)?, false);
                let out = head.wo.forward(graph, be, ctx_node)?;
                acc = Some(match acc {
                    None => out,
                    Some(prev) => graph.add(be, prev, out)?,
                });
            }
            let sum = acc.ok_or_else(|| Error::invalid_argument("Attention: no heads"))?;
            graph.broadcast_add(be, sum, self.out_bias)
        })();
        match result {
            Ok(out) => {
                for (cache, &start) in caches.iter_mut().zip(start_positions) {
                    cache.len = start + 1;
                }
                Ok(out)
            }
            Err(e) => {
                for (cache, (lens, &start)) in
                    caches.iter_mut().zip(saved.iter().zip(start_positions))
                {
                    cache.len = start;
                    for (head, &(len, k_len, v_len)) in cache.heads.iter_mut().zip(lens) {
                        head.len = len;
                        head.k.truncate(k_len);
                        head.v.truncate(v_len);
                    }
                }
                Err(e)
            }
        }
    }
}

/// pre-norm の Transformer ブロック。
///
/// `x = x + attn(norm1(x))`、続いて `x = x + ff(norm2(x))`。
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    norm1: RmsNorm,
    attn: Attention,
    norm2: RmsNorm,
    ff: FeedForward,
}

impl TransformerBlock {
    /// 初期化する。`hidden` は `num_heads` で割り切れること。
    pub fn init(
        graph: &mut Graph,
        hidden: usize,
        num_heads: usize,
        causal: bool,
        seed: u64,
    ) -> Result<Self> {
        Ok(Self {
            norm1: RmsNorm::init(graph, hidden, sub_seed(seed, 1))?,
            attn: Attention::init(graph, hidden, num_heads, causal, sub_seed(seed, 2))?,
            norm2: RmsNorm::init(graph, hidden, sub_seed(seed, 3))?,
            ff: FeedForward::init(graph, hidden, sub_seed(seed, 4))?,
        })
    }

    /// 学習対象のパラメータノード。
    pub fn params(&self) -> Vec<NodeId> {
        let mut p = self.norm1.params();
        p.extend(self.attn.params());
        p.extend(self.norm2.params());
        p.extend(self.ff.params());
        p
    }

    /// 前段の RMSNorm。
    pub fn norm1(&self) -> &RmsNorm {
        &self.norm1
    }

    /// 自己注意。
    pub fn attn(&self) -> &Attention {
        &self.attn
    }

    /// 後段の RMSNorm。
    pub fn norm2(&self) -> &RmsNorm {
        &self.norm2
    }

    /// FFN。
    pub fn ff(&self) -> &FeedForward {
        &self.ff
    }

    /// `x[seq, hidden]` → 同形状。
    pub fn forward(&self, graph: &mut Graph, be: &impl Backend, x: NodeId) -> Result<NodeId> {
        let n1 = self.norm1.forward(graph, be, x)?;
        let a = self.attn.forward(graph, be, n1)?;
        let x = graph.add(be, x, a)?;
        let n2 = self.norm2.forward(graph, be, x)?;
        let f = self.ff.forward(graph, be, n2)?;
        graph.add(be, x, f)
    }

    /// batch 対応の forward。`x[batch*seq, hidden]`（flattened）→ 同形状。
    /// Attention のみ系列境界を意識し（[`Attention::forward_batched`]）、
    /// RMSNorm / FFN は行単位。
    pub fn forward_batched(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
        batch: usize,
        seq: usize,
    ) -> Result<NodeId> {
        let n1 = self.norm1.forward(graph, be, x)?;
        let a = self.attn.forward_batched(graph, be, n1, batch, seq)?;
        let x = graph.add(be, x, a)?;
        let n2 = self.norm2.forward(graph, be, x)?;
        let f = self.ff.forward(graph, be, n2)?;
        graph.add(be, x, f)
    }

    /// 学習用の batch forward。Attention と FFN の出力に dropout を掛ける。
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batched_train(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
        batch: usize,
        seq: usize,
        p: f32,
        rng: &mut Lcg,
    ) -> Result<NodeId> {
        let n1 = self.norm1.forward(graph, be, x)?;
        let a = self.attn.forward_batched(graph, be, n1, batch, seq)?;
        let a = dropout(graph, be, a, p, rng)?;
        let x = graph.add(be, x, a)?;
        let n2 = self.norm2.forward(graph, be, x)?;
        let f = self.ff.forward(graph, be, n2)?;
        let f = dropout(graph, be, f, p, rng)?;
        graph.add(be, x, f)
    }

    /// 系列ごとの長さを指定したバッチ forward。`x` は `[batch * max_len, hidden]`。
    pub fn forward_batched_lengths(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
        batch: usize,
        max_len: usize,
        lengths: &[usize],
    ) -> Result<NodeId> {
        let n1 = self.norm1.forward(graph, be, x)?;
        let a = self
            .attn
            .forward_batched_lengths(graph, be, n1, batch, max_len, lengths)?;
        let x = graph.add(be, x, a)?;
        let n2 = self.norm2.forward(graph, be, x)?;
        let f = self.ff.forward(graph, be, n2)?;
        graph.add(be, x, f)
    }

    /// 系列ごとの KV cache を使ったバッチステップ。`x_new[batch, hidden]` → 同形状。
    pub fn forward_step_batch(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x_new: NodeId,
        caches: &mut [LayerCache],
        start_positions: &[usize],
    ) -> Result<NodeId> {
        let n1 = self.norm1.forward(graph, be, x_new)?;
        let a = self
            .attn
            .forward_step_batch(graph, be, n1, caches, start_positions)?;
        let x = graph.add(be, x_new, a)?;
        let n2 = self.norm2.forward(graph, be, x)?;
        let f = self.ff.forward(graph, be, n2)?;
        graph.add(be, x, f)
    }

    /// 空の KV cache を作る。
    pub fn new_cache(&self) -> LayerCache {
        self.attn.new_cache()
    }

    /// KV cache を使った推論専用ステップ（詳細は [`Attention::forward_step`]）。
    /// pre-norm 残差は [`Self::forward`] と同じ。`x_new[t, hidden]` → 同形状。
    pub fn forward_step(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x_new: NodeId,
        cache: &mut LayerCache,
        start_pos: usize,
    ) -> Result<NodeId> {
        let n1 = self.norm1.forward(graph, be, x_new)?;
        let a = self.attn.forward_step(graph, be, n1, cache, start_pos)?;
        let x = graph.add(be, x_new, a)?;
        let n2 = self.norm2.forward(graph, be, x)?;
        let f = self.ff.forward(graph, be, n2)?;
        graph.add(be, x, f)
    }
}

#[cfg(test)]
mod tests;
