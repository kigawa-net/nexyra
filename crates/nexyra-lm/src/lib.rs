//! # nexyra-lm
//!
//! 言語モデル本体（backbone・LM head）。
//!
//! token Embedding → 因果 [`TransformerBlock`] × N → 最終 RMSNorm → LM head、という
//! decoder-only の Transformer。入力は 1 系列（batch 次元なし）で、出力 logits は
//! `[seq, vocab_size]`。設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use nexyra_autograd::{Graph, NodeId};
use nexyra_compute::Backend;
use nexyra_core::{Error, Result};

pub mod quant;

use nexyra_neural::{Embedding, LayerCache, Lcg, Linear, TransformerBlock};
use nexyra_tensor::{Shape, Tensor};
pub use quant::{QuantizedCache, QuantizedTransformerLm};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-lm";

/// 言語モデルの設定。
#[derive(Debug, Clone, PartialEq)]
pub struct LmConfig {
    /// 語彙サイズ。
    pub vocab_size: usize,
    /// 隠れ次元。`num_heads` で割り切れること。
    pub hidden_size: usize,
    /// Transformer ブロック数。
    pub num_layers: usize,
    /// アテンションのヘッド数。
    pub num_heads: usize,
    /// 受け付ける最大系列長。
    pub max_seq_len: usize,
    /// 最終 RMSNorm の `eps`（ブロック内の正規化は neural 側の固定値を使う）。
    pub rms_eps: f32,
    /// 真なら LM head の重みに Embedding 表を共有する。
    pub tie_embeddings: bool,
}

impl LmConfig {
    /// テスト・試作用の小さなプリセット（hidden 32, layers 2, heads 4, seq 64）。
    pub fn tiny(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            max_seq_len: 64,
            rms_eps: 1e-5,
            tie_embeddings: false,
        }
    }

    /// 設定の妥当性を検査する。不正なら `Error::InvalidArgument`。
    pub fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::invalid_argument(format!("LmConfig: {m}")));
        if self.vocab_size == 0 {
            return bad("vocab_size must be non-zero");
        }
        if self.hidden_size == 0 {
            return bad("hidden_size must be non-zero");
        }
        if self.num_layers == 0 {
            return bad("num_layers must be non-zero");
        }
        if self.num_heads == 0 {
            return bad("num_heads must be non-zero");
        }
        if self.hidden_size % self.num_heads != 0 {
            return bad("hidden_size must be a multiple of num_heads");
        }
        if self.max_seq_len == 0 {
            return bad("max_seq_len must be non-zero");
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return bad("rms_eps must be positive and finite");
        }
        Ok(())
    }
}

/// 親 seed と通し番号から子 seed を作る。
fn sub_seed(seed: u64, k: u64) -> u64 {
    let mut rng = Lcg::new(seed ^ k.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let hi = (rng.next_f32().to_bits() as u64) << 32;
    hi | rng.next_f32().to_bits() as u64
}

/// 言語モデル全体の KV cache（推論専用。層ごとの [`LayerCache`] を持つ）。
#[derive(Debug, Clone, PartialEq)]
pub struct LmCache {
    /// 層ごとのキャッシュ。
    pub layers: Vec<LayerCache>,
    /// キャッシュ済みトークン数。
    pub len: usize,
}

impl LmCache {
    /// キャッシュ済みトークン数。
    pub fn len(&self) -> usize {
        self.len
    }

    /// キャッシュが空か。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// キャッシュを空に戻す。
    pub fn reset(&mut self) {
        self.len = 0;
        for l in &mut self.layers {
            l.len = 0;
            for h in &mut l.heads {
                h.k.clear();
                h.v.clear();
                h.len = 0;
            }
        }
    }

    /// 先頭 `len` トークンだけを残す（prefix 共有用）。
    ///
    /// 各ヘッドの K/V を `len` トークン分に切り詰める。`len` が現在の長さ以上なら
    /// 何もしない。
    pub fn truncate(&mut self, len: usize) {
        let new = len.min(self.len);
        for layer in &mut self.layers {
            for head in &mut layer.heads {
                let keep = new.min(head.len);
                head.k.truncate(keep);
                head.v.truncate(keep);
                head.len = keep;
            }
            layer.len = new;
        }
        self.len = new;
    }
}

/// 完了したプロンプトの KV cache を、トークン列をキーに保持する prefix キャッシュ。
///
/// 新しいプロンプトと保存済みのトークン列の**共通 prefix**（最長共通接頭辞）を
/// 見つけ、その分の cache を再利用して残りだけを prefill する。プロンプト全体が
/// 一致しなくても、先頭が同じなら部分的に再利用できる。容量はエントリ数と
/// バイト数の両方で制限でき、あふれた分は古い順に追い出す。長い prefix ほど
/// メモリを食うので、既定では `BatchRunner` 側で必要なときだけ有効にする。
#[derive(Debug, Default)]
pub struct PrefixCache {
    entries: Vec<PrefixEntry>,
    max_entries: usize,
    /// K/V の保持バイト数の上限。0 はバイト数では制限しない。
    max_bytes: usize,
    /// 現在の保持バイト数。
    bytes: usize,
    hits: u64,
    misses: u64,
    reused_tokens: u64,
}

/// 1 系列分の KV cache が保持するバイト数（K/V の f32 要素数 × 4）。
fn cache_bytes(cache: &LmCache) -> usize {
    cache
        .layers
        .iter()
        .flat_map(|layer| &layer.heads)
        .map(|head| (head.k.floats() + head.v.floats()) * std::mem::size_of::<f32>())
        .sum()
}

#[derive(Debug)]
struct PrefixEntry {
    key: Vec<u32>,
    cache: LmCache,
}

/// 2 つのトークン列の最長共通接頭辞の長さ。
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl PrefixCache {
    /// 最大 `max_entries` 件を保持する。0 なら常にミスし、何も保存しない。
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            max_bytes: 0,
            bytes: 0,
            hits: 0,
            misses: 0,
            reused_tokens: 0,
        }
    }

    /// エントリ数に加えて、K/V の合計バイト数も `max_bytes` までに制限する。
    ///
    /// 0 はバイト数では制限しない。長いプロンプトを多く保持してメモリが膨らむ
    /// のを防ぐにはこちらを使う。
    pub fn with_bytes_budget(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_bytes,
            ..Self::new(max_entries)
        }
    }

    /// 保持しているエントリ数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// エントリが無いか。
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 保持できるエントリ数の上限。
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// K/V の保持バイト数の上限（0 は無制限）。
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// 現在保持している K/V のバイト数。
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// prefix を再利用できた回数。
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// prefix が見つからなかった回数。
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// 一致したプロンプトトークン数の合計（prefix キャッシュで覆われた分）。
    pub fn reused_tokens(&self) -> u64 {
        self.reused_tokens
    }

    /// `prompt` と最長の共通 prefix を持つ cache の共有を返す。
    ///
    /// 保存済みのトークン列と先頭から一致する長さ（最長共通接頭辞）まで cache を
    /// 切り詰めて返す。プロンプト全体が一致していなくても、共通部分があれば
    /// 再利用する。共通部分が無ければ `None`。
    ///
    /// **エントリは残す**。返す cache は [`LmCache`] の clone だが、K/V は
    /// [`nexyra_neural::KvColumn`]（`Arc` で包んだ連続領域）なので実質浅い。
    /// 共有中の最初の 1 回の追記だけが列全体を複製する（コピーオンライト）ため、
    /// 同じ prefix を持つ同時リクエストが何本あっても prefill は 1 回で足りる。
    pub fn clone_longest(&mut self, prompt: &[u32]) -> Option<LmCache> {
        let mut best: Option<(usize, usize)> = None;
        for (i, entry) in self.entries.iter().enumerate() {
            let lcp = common_prefix_len(prompt, &entry.key);
            if lcp > 0 && best.map_or(true, |(_, best_lcp)| lcp > best_lcp) {
                best = Some((i, lcp));
            }
        }
        let Some((i, lcp)) = best else {
            self.misses += 1;
            return None;
        };
        let mut cache = self.entries[i].cache.clone();
        cache.truncate(lcp);
        self.hits += 1;
        self.reused_tokens = self.reused_tokens.saturating_add(lcp as u64);
        Some(cache)
    }

    /// `key` の cache を保存し、追い出された cache を返す。
    ///
    /// 保存しなかった場合（上限 0・空キー）や同じキーの置き換えでは、不要になった
    /// cache を `Some` で返すので、呼び出し側は [`KvCachePool`] などへ戻す。
    pub fn insert(&mut self, key: Vec<u32>, mut cache: LmCache) -> Option<LmCache> {
        if self.max_entries == 0 || key.is_empty() {
            return Some(cache);
        }
        cache.truncate(key.len());
        let bytes = cache_bytes(&cache);
        if self.max_bytes != 0 && bytes > self.max_bytes {
            // 1 件で予算を使い切るような長い cache は保存しない。
            return Some(cache);
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let old = self.entries.remove(pos);
            self.bytes = self.bytes.saturating_sub(cache_bytes(&old.cache));
            self.bytes += bytes;
            self.entries.push(PrefixEntry { key, cache });
            return Some(old.cache);
        }
        self.entries.push(PrefixEntry { key, cache });
        self.bytes += bytes;
        // エントリ数とバイト数の両方が収まるまで、古い順に追い出す。
        let mut evicted = None;
        while self.entries.len() > self.max_entries
            || (self.max_bytes != 0 && self.bytes > self.max_bytes)
        {
            if self.entries.is_empty() {
                break;
            }
            let old = self.entries.remove(0);
            self.bytes = self.bytes.saturating_sub(cache_bytes(&old.cache));
            if evicted.is_none() {
                evicted = Some(old.cache);
            }
        }
        evicted
    }

    /// すべてのエントリを捨てる。
    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
}

/// バッチ推論用の KV cache（系列ごとに [`LayerCache`] を持つ）。
#[derive(Debug, Clone, PartialEq)]
pub struct LmBatchCache {
    /// `layers[layer][sequence]`。
    pub layers: Vec<Vec<LayerCache>>,
    /// 系列ごとのキャッシュ済みトークン数。
    pub lens: Vec<usize>,
}

impl LmBatchCache {
    /// バッチ内の系列数。
    pub fn batch(&self) -> usize {
        self.lens.len()
    }

    /// 系列が無いか。
    pub fn is_empty(&self) -> bool {
        self.lens.is_empty()
    }

    /// 系列ごとのキャッシュ長。
    pub fn positions(&self) -> &[usize] {
        &self.lens
    }

    /// 1 系列分の層キャッシュを末尾に追加する。
    pub fn push(&mut self, layers: Vec<LayerCache>, len: usize) -> nexyra_core::Result<()> {
        if layers.len() != self.layers.len() {
            return Err(nexyra_core::Error::invalid_argument(format!(
                "LmBatchCache: expected {} layers, got {}",
                self.layers.len(),
                layers.len()
            )));
        }
        for (dst, src) in self.layers.iter_mut().zip(layers) {
            dst.push(src);
        }
        self.lens.push(len);
        Ok(())
    }

    /// `keep` の位置だけを残し、系列を前に詰める（完了系列の除去用）。
    ///
    /// 残す系列は移動するだけで、KV cache のコピーはしない。
    pub fn retain(&mut self, keep: &[usize]) {
        self.keep_and_collect_removed(keep);
    }

    /// `keep` の位置だけを残して詰め、取り除いた系列を [`LmCache`] として返す。
    ///
    /// 返り値は元の系列順で、完了した系列の KV cache をプールへ戻すのに使う。
    /// 残す系列の KV cache は移動するだけでコピーしない。
    pub fn keep_and_collect_removed(&mut self, keep: &[usize]) -> Vec<LmCache> {
        let old_layers = std::mem::take(&mut self.layers);
        let old_lens = std::mem::take(&mut self.lens);
        let batch = old_lens.len();
        let num_layers = old_layers.len();
        let mut keep_mask = vec![false; batch];
        for &i in keep {
            keep_mask[i] = true;
        }

        // layer-major から series-major へ移し替える。
        let mut per_sequence: Vec<Vec<Option<LayerCache>>> = (0..batch)
            .map(|_| {
                let mut layers = Vec::with_capacity(num_layers);
                layers.resize_with(num_layers, || None);
                layers
            })
            .collect();
        for (l, layer) in old_layers.into_iter().enumerate() {
            for (s, cache) in layer.into_iter().enumerate() {
                per_sequence[s][l] = Some(cache);
            }
        }

        let mut kept: Vec<Vec<LayerCache>> = (0..num_layers)
            .map(|_| Vec::with_capacity(keep.len()))
            .collect();
        let mut removed = Vec::new();
        for (s, layers) in per_sequence.into_iter().enumerate() {
            let layers: Vec<LayerCache> = layers
                .into_iter()
                .map(|cache| cache.expect("layer cache present"))
                .collect();
            if keep_mask[s] {
                for (l, cache) in layers.into_iter().enumerate() {
                    kept[l].push(cache);
                }
            } else {
                removed.push(LmCache {
                    layers,
                    len: old_lens[s],
                });
            }
        }
        self.layers = kept;
        self.lens = keep.iter().map(|&i| old_lens[i]).collect();
        removed
    }

    /// 全系列のキャッシュを空に戻す。
    pub fn reset(&mut self) {
        self.lens.fill(0);
        for layer in &mut self.layers {
            for cache in layer {
                cache.len = 0;
                for head in &mut cache.heads {
                    head.k.clear();
                    head.v.clear();
                    head.len = 0;
                }
            }
        }
    }
}

/// 完了した系列の KV cache を再利用するプール。
///
/// ブロック単位ではなく系列単位で層キャッシュの組（`Vec<LayerCache>`）を丸ごと
/// 再利用する。`give` で戻されたキャッシュは K/V を `clear` するので、確保済みの
/// 容量だけが残る。`max_free` を超えた分は破棄する。
#[derive(Debug, Default)]
pub struct KvCachePool {
    free: Vec<Vec<LayerCache>>,
    max_free: usize,
    hits: u64,
    misses: u64,
}

impl KvCachePool {
    /// 最大 `max_free` 系列分を保持するプールを作る。0 なら再利用しない。
    pub fn new(max_free: usize) -> Self {
        Self {
            free: Vec::new(),
            max_free,
            hits: 0,
            misses: 0,
        }
    }

    /// 保持できる系列数の上限。
    pub fn max_free(&self) -> usize {
        self.max_free
    }

    /// いま保持している系列数。
    pub fn free_len(&self) -> usize {
        self.free.len()
    }

    /// 再利用できた回数（`take` が空きを返した回数）。
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// 新規確保した回数（`take` が空だった回数）。
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// 1 系列分の層キャッシュを確保する。空きがあればそれを再利用する。
    pub fn take(&mut self, lm: &TransformerLm) -> Vec<LayerCache> {
        match self.free.pop() {
            Some(layers) => {
                self.hits += 1;
                layers
            }
            None => {
                self.misses += 1;
                lm.new_cache().layers
            }
        }
    }

    /// 使い終わった系列の層キャッシュを空にしてプールへ戻す。
    ///
    /// 同じモデルのキャッシュだけを戻すこと（層数・ヘッド数が違うと `take` の
    /// 再利用先でエラーになる）。上限を超えた分はそのまま捨てる。
    pub fn give(&mut self, mut layers: Vec<LayerCache>) {
        if self.free.len() >= self.max_free {
            return;
        }
        for layer in &mut layers {
            layer.len = 0;
            for head in &mut layer.heads {
                head.k.clear();
                head.v.clear();
                head.len = 0;
            }
        }
        self.free.push(layers);
    }

    /// 保持しているキャッシュをすべて捨てる。
    pub fn clear(&mut self) {
        self.free.clear();
    }
}

/// decoder-only Transformer 言語モデル。
///
/// 位置エンコーディングは学習対象の絶対位置テーブル (`pos_table`) で、
/// トークン埋め込みに加算する。ゼロ初期化なので、テーブルが無い旧チェックポイント
/// から warm-start しても初期挙動は変わらない（[`crate::nexyra_train`] の読み込みは
/// 欠損パラメータを許容する）。
#[derive(Debug, Clone)]
pub struct TransformerLm {
    config: LmConfig,
    embedding: Embedding,
    /// `[max_seq_len, hidden]`。ゼロ初期化の学習対象テーブル。
    pos_table: NodeId,
    blocks: Vec<TransformerBlock>,
    final_norm: NodeId,
    /// `tie_embeddings` が偽のときのみ `Some`。
    head: Option<Linear>,
}

impl TransformerLm {
    /// 設定を検証し、パラメータを `graph` 上に確保する。同じ `seed` なら同じ初期値。
    pub fn init(graph: &mut Graph, config: LmConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let h = config.hidden_size;
        let embedding = Embedding::init(graph, config.vocab_size, h, sub_seed(seed, 1))?;
        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers as u64 {
            blocks.push(TransformerBlock::init(
                graph,
                h,
                config.num_heads,
                true,
                sub_seed(seed, 100 + i),
            )?);
        }
        let norm = Tensor::from_vec(Shape::new(vec![h])?, vec![1.0; h])?;
        let final_norm = graph.leaf(norm, true);
        let pos_len = config.max_seq_len * h;
        let pos = Tensor::from_vec(Shape::new(vec![config.max_seq_len, h])?, vec![0.0; pos_len])?;
        let pos_table = graph.leaf(pos, true);
        let head = if config.tie_embeddings {
            None
        } else {
            Some(Linear::init_no_bias(
                graph,
                h,
                config.vocab_size,
                sub_seed(seed, 2),
            )?)
        };
        Ok(Self {
            config,
            embedding,
            pos_table,
            blocks,
            final_norm,
            head,
        })
    }

    /// 設定。
    pub fn config(&self) -> &LmConfig {
        &self.config
    }

    fn embedding_table(&self) -> NodeId {
        self.embedding.params()[0]
    }

    /// 位置 `pos_ids`（系列内の 0 始まり位置）のテーブル行を `x` に加算する。
    fn add_pos(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
        pos_ids: &[u32],
    ) -> Result<NodeId> {
        let rows = graph.gather_rows(be, self.pos_table, pos_ids)?;
        graph.add(be, x, rows)
    }

    /// `0..len` を `batch` 回繰り返した位置 ID。
    fn pos_ids_batched(batch: usize, len: usize) -> Vec<u32> {
        (0..batch).flat_map(|_| 0..len as u32).collect()
    }

    /// `tokens` → logits `[tokens.len(), vocab_size]`。
    ///
    /// 長さは `1..=max_seq_len`、各 token ID（`u32`）は `< vocab_size`（違反は `Error`）。
    /// 語彙サイズは `u32` に収まる前提。
    pub fn forward(&self, graph: &mut Graph, be: &impl Backend, tokens: &[u32]) -> Result<NodeId> {
        if tokens.is_empty() || tokens.len() > self.config.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "TransformerLm: sequence length {} must be in 1..={}",
                tokens.len(),
                self.config.max_seq_len
            )));
        }
        if let Some(&t) = tokens
            .iter()
            .find(|&&t| t as usize >= self.config.vocab_size)
        {
            return Err(Error::IndexOutOfBounds {
                index: t as usize,
                len: self.config.vocab_size,
            });
        }
        let x = self.embedding.forward(graph, be, tokens)?;
        let pos_ids: Vec<u32> = (0..tokens.len() as u32).collect();
        let mut x = self.add_pos(graph, be, x, &pos_ids)?;
        for b in &self.blocks {
            x = b.forward(graph, be, x)?;
        }
        let x = graph.rms_norm(be, x, self.final_norm, self.config.rms_eps)?;
        match &self.head {
            Some(head) => head.forward(graph, be, x),
            None => {
                let wt = graph.transpose(be, self.embedding_table())?;
                graph.matmul(be, x, wt)
            }
        }
    }

    /// batch 対応の forward。`tokens` は長さ `batch*seq` の flattened 配列
    /// （サンプル b は `tokens[b*seq..(b+1)*seq]`）。logits は `[batch*seq, vocab_size]`。
    ///
    /// `seq <= max_seq_len`、各 token は `< vocab_size`、`tokens.len() == batch*seq`
    /// （違反は `Error`）。アテンションはサンプル間でブロック対角に分離される
    /// （メモリ O(B²S²)）。`batch == 1` は [`Self::forward`] と同じ結果。
    pub fn forward_batch(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        tokens: &[u32],
        batch: usize,
        seq: usize,
    ) -> Result<NodeId> {
        if batch == 0 || seq == 0 || seq > self.config.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "TransformerLm: batch {batch} must be > 0 and seq {seq} in 1..={}",
                self.config.max_seq_len
            )));
        }
        if tokens.len() != batch * seq {
            return Err(Error::invalid_argument(format!(
                "TransformerLm: {} tokens for batch {batch} x seq {seq}",
                tokens.len()
            )));
        }
        if let Some(&t) = tokens
            .iter()
            .find(|&&t| t as usize >= self.config.vocab_size)
        {
            return Err(Error::IndexOutOfBounds {
                index: t as usize,
                len: self.config.vocab_size,
            });
        }
        let x = self.embedding.forward(graph, be, tokens)?;
        let pos_ids = Self::pos_ids_batched(batch, seq);
        let mut x = self.add_pos(graph, be, x, &pos_ids)?;
        for b in &self.blocks {
            x = b.forward_batched(graph, be, x, batch, seq)?;
        }
        let x = graph.rms_norm(be, x, self.final_norm, self.config.rms_eps)?;
        match &self.head {
            Some(head) => head.forward(graph, be, x),
            None => {
                let wt = graph.transpose(be, self.embedding_table())?;
                graph.matmul(be, x, wt)
            }
        }
    }

    /// 学習用の batch forward。`forward_batch` と同じ検証・形状で、各ブロックの
    /// Attention / FFN 出力に dropout を掛ける。`seed` からステップごとのマスクを作る。
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_train(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        tokens: &[u32],
        batch: usize,
        seq: usize,
        dropout_p: f32,
        seed: u64,
    ) -> Result<NodeId> {
        if batch == 0 || seq == 0 || seq > self.config.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "TransformerLm: batch {batch} must be > 0 and seq {seq} in 1..={}",
                self.config.max_seq_len
            )));
        }
        if tokens.len() != batch * seq {
            return Err(Error::invalid_argument(format!(
                "TransformerLm: {} tokens for batch {batch} x seq {seq}",
                tokens.len()
            )));
        }
        if let Some(&t) = tokens
            .iter()
            .find(|&&t| t as usize >= self.config.vocab_size)
        {
            return Err(Error::IndexOutOfBounds {
                index: t as usize,
                len: self.config.vocab_size,
            });
        }
        let mut rng = Lcg::new(seed);
        let x = self.embedding.forward(graph, be, tokens)?;
        let pos_ids = Self::pos_ids_batched(batch, seq);
        let mut x = self.add_pos(graph, be, x, &pos_ids)?;
        for b in &self.blocks {
            x = b.forward_batched_train(graph, be, x, batch, seq, dropout_p, &mut rng)?;
        }
        let x = graph.rms_norm(be, x, self.final_norm, self.config.rms_eps)?;
        match &self.head {
            Some(head) => head.forward(graph, be, x),
            None => {
                let wt = graph.transpose(be, self.embedding_table())?;
                graph.matmul(be, x, wt)
            }
        }
    }

    /// 系列ごとの長さが異なるバッチ forward。
    ///
    /// 各系列を最長に合わせて 0 でパディングし、logits `[batch * max_len, vocab]` を
    /// 返す。有効な行は各系列の先頭 `seqs[s].len()` 行だけ。`(logits, max_len)` を返す。
    /// 空の系列、または最長が `max_seq_len` を超える場合はエラー。
    pub fn forward_batch_varlen(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        seqs: &[&[u32]],
    ) -> Result<(NodeId, usize)> {
        if seqs.is_empty() {
            return Err(Error::invalid_argument(
                "TransformerLm: batch must be non-empty",
            ));
        }
        let batch = seqs.len();
        let lengths: Vec<usize> = seqs.iter().map(|s| s.len()).collect();
        if lengths.contains(&0) {
            return Err(Error::invalid_argument(
                "TransformerLm: every sequence must be non-empty",
            ));
        }
        let max_len = *lengths.iter().max().expect("non-empty");
        if max_len > self.config.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "TransformerLm: max length {max_len} exceeds {}",
                self.config.max_seq_len
            )));
        }
        let mut tokens = Vec::with_capacity(batch * max_len);
        for seq in seqs {
            tokens.extend_from_slice(seq);
            tokens.resize(tokens.len() + (max_len - seq.len()), 0);
        }
        if let Some(&t) = tokens
            .iter()
            .find(|&&t| t as usize >= self.config.vocab_size)
        {
            return Err(Error::IndexOutOfBounds {
                index: t as usize,
                len: self.config.vocab_size,
            });
        }
        let x = self.embedding.forward(graph, be, &tokens)?;
        let pos_ids = Self::pos_ids_batched(batch, max_len);
        let mut x = self.add_pos(graph, be, x, &pos_ids)?;
        for b in &self.blocks {
            x = b.forward_batched_lengths(graph, be, x, batch, max_len, &lengths)?;
        }
        let x = graph.rms_norm(be, x, self.final_norm, self.config.rms_eps)?;
        let out = match &self.head {
            Some(head) => head.forward(graph, be, x)?,
            None => {
                let wt = graph.transpose(be, self.embedding_table())?;
                graph.matmul(be, x, wt)?
            }
        };
        Ok((out, max_len))
    }

    /// 空の KV cache を作る。
    pub fn new_cache(&self) -> LmCache {
        LmCache {
            layers: self.blocks.iter().map(|b| b.new_cache()).collect(),
            len: 0,
        }
    }

    /// KV cache を使った推論専用の forward。`tokens`（1 個以上）だけを処理し、
    /// logits `[tokens.len(), vocab_size]` を返す。位置はキャッシュ長から続く。
    ///
    /// `cache.len + tokens.len() <= max_seq_len`、各 token は `< vocab_size`
    /// （違反は `Error`、キャッシュは変更されない）。層ごとのキャッシュは直接更新し、
    /// 途中でエラーになった場合は追加分を切り詰めて元に戻す（毎ステップの全体コピーをしない）。
    /// 過去の K/V へ勾配は流れない。batch 非対応。
    pub fn forward_step(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        tokens: &[u32],
        cache: &mut LmCache,
    ) -> Result<NodeId> {
        if tokens.is_empty() || cache.len + tokens.len() > self.config.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "TransformerLm: step of {} tokens after {} cached must be non-empty and total <= {}",
                tokens.len(),
                cache.len,
                self.config.max_seq_len
            )));
        }
        if cache.layers.len() != self.blocks.len()
            || cache.layers.iter().any(|l| l.len != cache.len)
        {
            return Err(Error::invalid_argument("TransformerLm: inconsistent cache"));
        }
        if let Some(&t) = tokens
            .iter()
            .find(|&&t| t as usize >= self.config.vocab_size)
        {
            return Err(Error::IndexOutOfBounds {
                index: t as usize,
                len: self.config.vocab_size,
            });
        }
        let start = cache.len;
        // 失敗時に切り詰めるための、ヘッドごとの K/V 長（f32 のコピーはしない）。
        let saved: Vec<Vec<(usize, usize)>> = cache
            .layers
            .iter()
            .map(|l| l.heads.iter().map(|h| (h.k.len(), h.v.len())).collect())
            .collect();
        let x = self.embedding.forward(graph, be, tokens)?;
        let pos_ids: Vec<u32> = (start as u32..(start + tokens.len()) as u32).collect();
        let mut x = self.add_pos(graph, be, x, &pos_ids)?;
        let result = (|| -> Result<NodeId> {
            for (b, lc) in self.blocks.iter().zip(cache.layers.iter_mut()) {
                x = b.forward_step(graph, be, x, lc, start)?;
            }
            let x = graph.rms_norm(be, x, self.final_norm, self.config.rms_eps)?;
            match &self.head {
                Some(head) => head.forward(graph, be, x),
                None => {
                    let wt = graph.transpose(be, self.embedding_table())?;
                    graph.matmul(be, x, wt)
                }
            }
        })();
        match result {
            Ok(out) => {
                cache.len += tokens.len();
                Ok(out)
            }
            Err(e) => {
                for (layer, lens) in cache.layers.iter_mut().zip(&saved) {
                    layer.len = start;
                    for (head, &(k_len, v_len)) in layer.heads.iter_mut().zip(lens) {
                        head.k.truncate(k_len);
                        head.v.truncate(v_len);
                        head.len = start;
                    }
                }
                Err(e)
            }
        }
    }

    /// バッチ KV cache を使い、各系列 1 トークンずつをまとめて処理する。
    ///
    /// `tokens` は系列数と同じ長さで、各要素がその系列の次のトークン。
    /// 位置は `cache.lens[s]` から続く。`max_seq_len` を超える場合はエラーで、
    /// キャッシュは変更されない。
    pub fn forward_step_batch(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        tokens: &[u32],
        cache: &mut LmBatchCache,
    ) -> Result<NodeId> {
        let batch = tokens.len();
        if batch == 0
            || cache.lens.len() != batch
            || cache.layers.len() != self.blocks.len()
            || cache.layers.iter().any(|layer| layer.len() != batch)
        {
            return Err(Error::invalid_argument(format!(
                "TransformerLm: batch {batch} and cache (batch {}, layers {}) do not match",
                cache.lens.len(),
                cache.layers.len()
            )));
        }
        if cache
            .lens
            .iter()
            .any(|&len| len + 1 > self.config.max_seq_len)
        {
            return Err(Error::invalid_argument(format!(
                "TransformerLm: step after cache must total <= {}",
                self.config.max_seq_len
            )));
        }
        for (sequence, &len) in cache.lens.iter().enumerate() {
            if cache.layers.iter().any(|layer| layer[sequence].len != len) {
                return Err(Error::invalid_argument(
                    "TransformerLm: inconsistent batch cache",
                ));
            }
        }
        if let Some(&t) = tokens
            .iter()
            .find(|&&t| t as usize >= self.config.vocab_size)
        {
            return Err(Error::IndexOutOfBounds {
                index: t as usize,
                len: self.config.vocab_size,
            });
        }

        let start = cache.lens.clone();
        let saved: Vec<Vec<Vec<(usize, usize, usize)>>> = cache
            .layers
            .iter()
            .map(|layer| {
                layer
                    .iter()
                    .map(|c| {
                        c.heads
                            .iter()
                            .map(|h| (h.len, h.k.len(), h.v.len()))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let x = self.embedding.forward(graph, be, tokens)?;
        let pos_ids: Vec<u32> = start.iter().map(|&s| s as u32).collect();
        let mut x = self.add_pos(graph, be, x, &pos_ids)?;
        let result = (|| -> Result<NodeId> {
            for (b, lc) in self.blocks.iter().zip(cache.layers.iter_mut()) {
                x = b.forward_step_batch(graph, be, x, lc, &start)?;
            }
            let x = graph.rms_norm(be, x, self.final_norm, self.config.rms_eps)?;
            match &self.head {
                Some(head) => head.forward(graph, be, x),
                None => {
                    let wt = graph.transpose(be, self.embedding_table())?;
                    graph.matmul(be, x, wt)
                }
            }
        })();
        match result {
            Ok(out) => {
                for len in &mut cache.lens {
                    *len += 1;
                }
                Ok(out)
            }
            Err(e) => {
                for (layer, saved_layer) in cache.layers.iter_mut().zip(&saved) {
                    for (sequence, (c, heads)) in layer.iter_mut().zip(saved_layer).enumerate() {
                        c.len = start[sequence];
                        for (head, &(len, k_len, v_len)) in c.heads.iter_mut().zip(heads) {
                            head.len = len;
                            head.k.truncate(k_len);
                            head.v.truncate(v_len);
                        }
                    }
                }
                Err(e)
            }
        }
    }

    /// 空のバッチ KV cache を作る。
    pub fn new_batch_cache(&self, batch: usize) -> LmBatchCache {
        LmBatchCache {
            layers: self
                .blocks
                .iter()
                .map(|b| (0..batch).map(|_| b.new_cache()).collect())
                .collect(),
            lens: vec![0; batch],
        }
    }

    /// 全学習対象パラメータ（重複なし）。
    pub fn params(&self) -> Vec<NodeId> {
        let mut p = self.embedding.params();
        p.push(self.pos_table);
        for b in &self.blocks {
            p.extend(b.params());
        }
        p.push(self.final_norm);
        if let Some(head) = &self.head {
            p.extend(head.params());
        }
        p
    }

    /// 名前付きパラメータ（チェックポイント保存用）。順序は [`Self::params`] と同じ。
    ///
    /// tie 時は `head` を含まない（`embedding` が兼ねる）。
    pub fn named_params(&self, _graph: &Graph) -> Vec<(String, NodeId)> {
        let mut out = vec![("embedding".to_string(), self.embedding_table())];
        out.push(("pos_table".to_string(), self.pos_table));
        for (i, b) in self.blocks.iter().enumerate() {
            let mut names = vec![format!("blocks.{i}.norm1")];
            for h in 0..self.config.num_heads {
                for w in ["wq", "wk", "wv", "wo"] {
                    names.push(format!("blocks.{i}.attn.heads.{h}.{w}"));
                }
            }
            names.push(format!("blocks.{i}.attn.out_bias"));
            names.push(format!("blocks.{i}.norm2"));
            for n in ["up.weight", "up.bias", "down.weight", "down.bias"] {
                names.push(format!("blocks.{i}.ff.{n}"));
            }
            let ids = b.params();
            debug_assert_eq!(names.len(), ids.len());
            out.extend(names.into_iter().zip(ids));
        }
        out.push(("final_norm".to_string(), self.final_norm));
        if let Some(head) = &self.head {
            out.push(("head".to_string(), head.weight()));
        }
        out
    }
}

#[cfg(test)]
mod tests;
