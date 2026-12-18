//! 量子化した TransformerLm の推論。
//!
//! 学習済みの [`TransformerLm`] から重みを取り出し、射影を
//! [`nexyra_neural::QuantizedLinear`]（INT8）に置き換えた推論専用のモデル。
//! RMSNorm・softmax・残差は `f32` のまま計算する。勾配は扱わない。

use nexyra_autograd::Graph;
use nexyra_compute::{CpuQuantizedMatmul, QuantizedMatmul};
use nexyra_core::{Error, Result};
use nexyra_neural::{Attention, Linear, QuantizedLinear, RmsNorm};

use crate::{LmConfig, TransformerLm};

/// 重みを INT8 に量子化した Transformer 言語モデル。
#[derive(Debug, Clone)]
pub struct QuantizedTransformerLm {
    config: LmConfig,
    embedding: Vec<f32>,
    /// `[max_seq_len, hidden]`。学習済みの位置テーブル（旧形式ではゼロ）。
    pos: Vec<f32>,
    blocks: Vec<QuantizedBlock>,
    final_norm: Vec<f32>,
    head: Option<QuantizedLinear>,
}

#[derive(Debug, Clone)]
struct QuantizedBlock {
    norm1: Vec<f32>,
    attn: QuantizedAttention,
    norm2: Vec<f32>,
    ff: QuantizedFeedForward,
}

#[derive(Debug, Clone)]
struct QuantizedAttention {
    heads: Vec<QuantizedHead>,
    out_bias: Vec<f32>,
    head_dim: usize,
    causal: bool,
}

#[derive(Debug, Clone)]
struct QuantizedHead {
    q: QuantizedLinear,
    k: QuantizedLinear,
    v: QuantizedLinear,
    o: QuantizedLinear,
}

#[derive(Debug, Clone)]
struct QuantizedFeedForward {
    up: QuantizedLinear,
    down: QuantizedLinear,
}

/// 量子化モデルの KV cache（推論専用）。
///
/// 射影は量子化するが、cache する K/V は量子化線形層が出した `f32` のまま。
/// [`QuantizedTransformerLm::forward_step_with`] で系列を伸ばすたびに追記する。
#[derive(Debug, Clone, PartialEq, Default)]
pub struct QuantizedCache {
    layers: Vec<QuantizedLayerCache>,
    len: usize,
}

impl QuantizedCache {
    /// キャッシュ済みトークン数。
    pub fn len(&self) -> usize {
        self.len
    }

    /// 空か。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// キャッシュを空に戻す。確保済みの領域は残す。
    pub fn reset(&mut self) {
        self.len = 0;
        for layer in &mut self.layers {
            for head in &mut layer.heads {
                head.k.clear();
                head.v.clear();
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
struct QuantizedLayerCache {
    heads: Vec<QuantizedHeadCache>,
}

#[derive(Debug, Clone, PartialEq, Default)]
struct QuantizedHeadCache {
    /// `[cached_len, head_dim]`。
    k: Vec<f32>,
    /// `[cached_len, head_dim]`。
    v: Vec<f32>,
}

impl TransformerLm {
    /// 重みを `graph` から読み、INT8 の推論モデルを作る。
    pub fn quantize(&self, graph: &Graph) -> Result<QuantizedTransformerLm> {
        self.quantize_with(graph, false)
    }

    /// 重みを `graph` から読み、INT4 の推論モデルを作る。
    pub fn quantize_i4(&self, graph: &Graph) -> Result<QuantizedTransformerLm> {
        self.quantize_with(graph, true)
    }

    fn quantize_with(&self, graph: &Graph, int4: bool) -> Result<QuantizedTransformerLm> {
        let embedding = graph.value(self.embedding.table())?.to_vec();
        let pos = graph.value(self.pos_table)?.to_vec();
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            blocks.push(QuantizedBlock {
                norm1: norm_weight(graph, block.norm1())?,
                attn: quantize_attention(graph, block.attn(), int4)?,
                norm2: norm_weight(graph, block.norm2())?,
                ff: QuantizedFeedForward {
                    up: quantize_linear(graph, block.ff().up(), int4)?,
                    down: quantize_linear(graph, block.ff().down(), int4)?,
                },
            });
        }
        let final_norm = graph.value(self.final_norm)?.to_vec();
        let head = match &self.head {
            Some(l) => Some(quantize_linear(graph, l, int4)?),
            None => None,
        };
        Ok(QuantizedTransformerLm {
            config: self.config.clone(),
            embedding,
            pos,
            blocks,
            final_norm,
            head,
        })
    }
}

fn norm_weight(graph: &Graph, norm: &RmsNorm) -> Result<Vec<f32>> {
    Ok(graph.value(norm.weight())?.to_vec())
}

fn quantize_linear(graph: &Graph, linear: &Linear, int4: bool) -> Result<QuantizedLinear> {
    let weight = graph.value(linear.weight())?.to_vec();
    let bias = match linear.bias() {
        Some(node) => Some(graph.value(node)?.to_vec()),
        None => None,
    };
    let (in_features, out_features) = (linear.in_features(), linear.out_features());
    if int4 {
        QuantizedLinear::from_slice_i4(&weight, in_features, out_features, bias.as_deref())
    } else {
        QuantizedLinear::from_slice(&weight, in_features, out_features, bias.as_deref())
    }
}

fn quantize_attention(graph: &Graph, attn: &Attention, int4: bool) -> Result<QuantizedAttention> {
    let mut heads = Vec::with_capacity(attn.heads().len());
    for head in attn.heads() {
        heads.push(QuantizedHead {
            q: quantize_linear(graph, head.q(), int4)?,
            k: quantize_linear(graph, head.k(), int4)?,
            v: quantize_linear(graph, head.v(), int4)?,
            o: quantize_linear(graph, head.o(), int4)?,
        });
    }
    Ok(QuantizedAttention {
        heads,
        out_bias: graph.value(attn.out_bias())?.to_vec(),
        head_dim: attn.head_dim(),
        causal: attn.causal(),
    })
}

impl QuantizedTransformerLm {
    /// 設定。
    pub fn config(&self) -> &LmConfig {
        &self.config
    }

    /// `tokens` → logits `[tokens.len(), vocab_size]`。推論のみ。
    pub fn forward(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_with(tokens, &CpuQuantizedMatmul)
    }

    /// 指定したバックエンドで [`QuantizedTransformerLm::forward`] を実行する。
    ///
    /// `exec` は [`nexyra_compute::QuantizedMatmul`] を実装した CPU / GPU バックエンド。
    pub fn forward_with(&self, tokens: &[u32], exec: &dyn QuantizedMatmul) -> Result<Vec<f32>> {
        if tokens.is_empty() || tokens.len() > self.config.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "QuantizedTransformerLm: sequence length {} must be in 1..={}",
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
        let seq = tokens.len();
        let hidden = self.config.hidden_size;
        let eps = self.config.rms_eps;
        let mut x = Vec::with_capacity(seq * hidden);
        for (i, &t) in tokens.iter().enumerate() {
            let start = t as usize * hidden;
            let p = i * hidden;
            for j in 0..hidden {
                x.push(self.embedding[start + j] + self.pos[p + j]);
            }
        }
        for block in &self.blocks {
            let n1 = rms_norm(&x, &block.norm1, seq, hidden, eps);
            let a = attention_forward(&block.attn, &n1, seq, hidden, exec)?;
            for (v, a) in x.iter_mut().zip(a.iter()) {
                *v += a;
            }
            let n2 = rms_norm(&x, &block.norm2, seq, hidden, eps);
            let f = ff_forward(&block.ff, &n2, seq, exec)?;
            for (v, f) in x.iter_mut().zip(f.iter()) {
                *v += f;
            }
        }
        let x = rms_norm(&x, &self.final_norm, seq, hidden, eps);
        match &self.head {
            Some(head) => head.forward_with(&x, seq, exec),
            None => matmul_bt(&x, &self.embedding, seq, hidden, self.config.vocab_size),
        }
    }

    /// このモデル用の空の KV cache を作る。
    pub fn new_cache(&self) -> QuantizedCache {
        QuantizedCache {
            layers: self
                .blocks
                .iter()
                .map(|block| QuantizedLayerCache {
                    heads: block
                        .attn
                        .heads
                        .iter()
                        .map(|_| QuantizedHeadCache::default())
                        .collect(),
                })
                .collect(),
            len: 0,
        }
    }

    /// `cache` に `tokens` を追記し、その tokens の logits `[tokens.len(), vocab_size]` を返す。
    ///
    /// 因果アテンションのみ対応する。失敗したときは cache を呼び出し前の長さに戻す。
    pub fn forward_step_with(
        &self,
        tokens: &[u32],
        cache: &mut QuantizedCache,
        exec: &dyn QuantizedMatmul,
    ) -> Result<Vec<f32>> {
        let start = cache.len;
        if tokens.is_empty() || start + tokens.len() > self.config.max_seq_len {
            return Err(Error::invalid_argument(format!(
                "QuantizedTransformerLm: step of {} tokens after {} cached must be non-empty and total <= {}",
                tokens.len(),
                start,
                self.config.max_seq_len
            )));
        }
        if cache.layers.len() != self.blocks.len()
            || cache
                .layers
                .iter()
                .zip(&self.blocks)
                .any(|(layer, block)| layer.heads.len() != block.attn.heads.len())
        {
            return Err(Error::invalid_argument(
                "QuantizedTransformerLm: inconsistent cache",
            ));
        }
        if self.blocks.iter().any(|block| !block.attn.causal) {
            return Err(Error::Unsupported(
                "QuantizedTransformerLm: cache requires causal attention",
            ));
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

        let seq = tokens.len();
        let hidden = self.config.hidden_size;
        let eps = self.config.rms_eps;
        let mut x = Vec::with_capacity(seq * hidden);
        for (i, &t) in tokens.iter().enumerate() {
            let at = t as usize * hidden;
            let p = (start + i) * hidden;
            for j in 0..hidden {
                x.push(self.embedding[at + j] + self.pos[p + j]);
            }
        }
        let saved: Vec<Vec<(usize, usize)>> = cache
            .layers
            .iter()
            .map(|layer| {
                layer
                    .heads
                    .iter()
                    .map(|head| (head.k.len(), head.v.len()))
                    .collect()
            })
            .collect();
        let result = (|| -> Result<Vec<f32>> {
            for (block, layer) in self.blocks.iter().zip(cache.layers.iter_mut()) {
                let n1 = rms_norm(&x, &block.norm1, seq, hidden, eps);
                let a = attention_step(&block.attn, &n1, seq, start, hidden, layer, exec)?;
                for (v, a) in x.iter_mut().zip(a.iter()) {
                    *v += a;
                }
                let n2 = rms_norm(&x, &block.norm2, seq, hidden, eps);
                let f = ff_forward(&block.ff, &n2, seq, exec)?;
                for (v, f) in x.iter_mut().zip(f.iter()) {
                    *v += f;
                }
            }
            let x = rms_norm(&x, &self.final_norm, seq, hidden, eps);
            match &self.head {
                Some(head) => head.forward_with(&x, seq, exec),
                None => matmul_bt(&x, &self.embedding, seq, hidden, self.config.vocab_size),
            }
        })();
        match result {
            Ok(out) => {
                cache.len += seq;
                Ok(out)
            }
            Err(e) => {
                for (layer, lens) in cache.layers.iter_mut().zip(&saved) {
                    for (head, &(k_len, v_len)) in layer.heads.iter_mut().zip(lens) {
                        head.k.truncate(k_len);
                        head.v.truncate(v_len);
                    }
                }
                Err(e)
            }
        }
    }
}

fn rms_norm(x: &[f32], weight: &[f32], rows: usize, cols: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for c in 0..cols {
            out[r * cols + c] = row[c] * inv * weight[c];
        }
    }
    out
}

fn attention_forward(
    attn: &QuantizedAttention,
    x: &[f32],
    seq: usize,
    hidden: usize,
    exec: &dyn QuantizedMatmul,
) -> Result<Vec<f32>> {
    let hd = attn.head_dim;
    let inv_sqrt = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0; seq * hidden];
    for head in &attn.heads {
        let q = head.q.forward_with(x, seq, exec)?;
        let k = head.k.forward_with(x, seq, exec)?;
        let v = head.v.forward_with(x, seq, exec)?;
        let mut scores = vec![0.0f32; seq * seq];
        for i in 0..seq {
            for j in 0..seq {
                if attn.causal && j > i {
                    scores[i * seq + j] = f32::NEG_INFINITY;
                    continue;
                }
                let mut acc = 0.0f32;
                for d in 0..hd {
                    acc += q[i * hd + d] * k[j * hd + d];
                }
                scores[i * seq + j] = acc * inv_sqrt;
            }
        }
        softmax_rows(&mut scores, seq);
        let mut ctx = vec![0.0f32; seq * hd];
        for i in 0..seq {
            for d in 0..hd {
                let mut acc = 0.0f32;
                for j in 0..seq {
                    acc += scores[i * seq + j] * v[j * hd + d];
                }
                ctx[i * hd + d] = acc;
            }
        }
        let o = head.o.forward_with(&ctx, seq, exec)?;
        for (dst, src) in out.iter_mut().zip(o.iter()) {
            *dst += src;
        }
    }
    for (i, v) in out.iter_mut().enumerate() {
        *v += attn.out_bias[i % hidden];
    }
    Ok(out)
}

fn attention_step(
    attn: &QuantizedAttention,
    x: &[f32],
    steps: usize,
    start: usize,
    hidden: usize,
    cache: &mut QuantizedLayerCache,
    exec: &dyn QuantizedMatmul,
) -> Result<Vec<f32>> {
    let hd = attn.head_dim;
    let inv_sqrt = 1.0 / (hd as f32).sqrt();
    let total = start + steps;
    let mut out = vec![0.0f32; steps * hidden];
    for (head, cached) in attn.heads.iter().zip(cache.heads.iter_mut()) {
        let q = head.q.forward_with(x, steps, exec)?;
        let k = head.k.forward_with(x, steps, exec)?;
        let v = head.v.forward_with(x, steps, exec)?;
        cached.k.extend_from_slice(&k);
        cached.v.extend_from_slice(&v);
        let mut scores = vec![f32::NEG_INFINITY; steps * total];
        for i in 0..steps {
            let key_len = if attn.causal { start + i + 1 } else { total };
            for j in 0..key_len {
                let mut acc = 0.0f32;
                for d in 0..hd {
                    acc += q[i * hd + d] * cached.k[j * hd + d];
                }
                scores[i * total + j] = acc * inv_sqrt;
            }
        }
        softmax_rows(&mut scores, total);
        let mut ctx = vec![0.0f32; steps * hd];
        for i in 0..steps {
            for d in 0..hd {
                let mut acc = 0.0f32;
                for j in 0..total {
                    acc += scores[i * total + j] * cached.v[j * hd + d];
                }
                ctx[i * hd + d] = acc;
            }
        }
        let o = head.o.forward_with(&ctx, steps, exec)?;
        for (dst, src) in out.iter_mut().zip(o.iter()) {
            *dst += src;
        }
    }
    for (i, v) in out.iter_mut().enumerate() {
        *v += attn.out_bias[i % hidden];
    }
    Ok(out)
}

fn softmax_rows(scores: &mut [f32], rows: usize) {
    for row in scores.chunks_mut(rows) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        if sum > 0.0 {
            for v in row.iter_mut() {
                *v /= sum;
            }
        }
    }
}

fn ff_forward(
    ff: &QuantizedFeedForward,
    x: &[f32],
    seq: usize,
    exec: &dyn QuantizedMatmul,
) -> Result<Vec<f32>> {
    let mut h = ff.up.forward_with(x, seq, exec)?;
    for v in h.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
    ff.down.forward_with(&h, seq, exec)
}

/// `a[m, k]` と `b[n, k]` の転置積 `[m, n]`。
fn matmul_bt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for c in 0..k {
                acc += a[i * k + c] * b[j * k + c];
            }
            out[i * n + j] = acc;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexyra_backend_cpu::CpuBackend;
    use nexyra_backend_vulkan::VulkanBackend;

    fn build(tie: bool) -> (Graph, TransformerLm, LmConfig) {
        let mut graph = Graph::new();
        let mut config = LmConfig::tiny(8);
        config.tie_embeddings = tie;
        let model = TransformerLm::init(&mut graph, config.clone(), 42).unwrap();
        (graph, model, config)
    }

    fn logits(model: &TransformerLm, graph: &mut Graph, tokens: &[u32]) -> Vec<f32> {
        let be = CpuBackend::new();
        let node = model.forward(graph, &be, tokens).unwrap();
        graph.value(node).unwrap().to_vec()
    }

    #[test]
    fn quantized_logits_are_close_to_f32() {
        let (mut graph, model, config) = build(false);
        let tokens = [1u32, 3, 2, 5];
        let want = logits(&model, &mut graph, &tokens);
        let q = model.quantize(&graph).unwrap();
        let got = q.forward(&tokens).unwrap();
        assert_eq!(got.len(), tokens.len() * config.vocab_size);
        let max_diff = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 0.3, "max diff {max_diff}");
        assert_eq!(q.config().vocab_size, config.vocab_size);
    }

    #[test]
    fn quantized_forward_with_cpu_matches_forward() {
        let (graph, model, _config) = build(false);
        let tokens = [1u32, 3, 2, 5];
        let q = model.quantize(&graph).unwrap();
        let be = CpuBackend::new();
        assert_eq!(
            q.forward(&tokens).unwrap(),
            q.forward_with(&tokens, &be).unwrap()
        );
    }

    #[test]
    fn quantized_forward_with_vulkan_matches_cpu() {
        if !VulkanBackend::is_available() {
            return;
        }
        let (graph, model, _config) = build(false);
        let tokens = [1u32, 3, 2, 5];
        let q = model.quantize(&graph).unwrap();
        let cpu = q.forward(&tokens).unwrap();
        let gpu = q
            .forward_with(&tokens, &VulkanBackend::new().unwrap())
            .unwrap();
        assert_eq!(cpu.len(), gpu.len());
        let max_diff = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max diff {max_diff}");
    }

    #[test]
    fn quantized_forward_step_matches_full_forward() {
        let (graph, model, _config) = build(false);
        let tokens = [1u32, 3, 2, 5, 7, 4];
        let be = CpuBackend::new();
        for q in [
            model.quantize(&graph).unwrap(),
            model.quantize_i4(&graph).unwrap(),
        ] {
            let full = q.forward_with(&tokens, &be).unwrap();
            let vocab = q.config().vocab_size;
            let mut cache = q.new_cache();
            assert!(cache.is_empty());
            // 前半をまとめて、残りを 1 トークンずつ伸ばす。
            let mut logits = q.forward_step_with(&tokens[..2], &mut cache, &be).unwrap();
            assert_eq!(cache.len(), 2);
            for &token in &tokens[2..] {
                logits = q.forward_step_with(&[token], &mut cache, &be).unwrap();
            }
            assert_eq!(cache.len(), tokens.len());
            let last = &full[(tokens.len() - 1) * vocab..];
            let max_diff = logits
                .iter()
                .zip(last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "max diff {max_diff}");
            cache.reset();
            assert!(cache.is_empty());
        }
    }

    #[test]
    fn quantized_forward_step_rejects_bad_input_and_keeps_cache() {
        let (graph, model, config) = build(false);
        let q = model.quantize(&graph).unwrap();
        let be = CpuBackend::new();
        let mut cache = q.new_cache();
        q.forward_step_with(&[1, 2], &mut cache, &be).unwrap();
        assert_eq!(cache.len(), 2);
        assert!(q.forward_step_with(&[], &mut cache, &be).is_err());
        assert!(q
            .forward_step_with(&[config.vocab_size as u32], &mut cache, &be)
            .is_err());
        let too_long = vec![1u32; config.max_seq_len];
        assert!(q.forward_step_with(&too_long, &mut cache, &be).is_err());
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn quantized_tied_embeddings_work() {
        let (mut graph, model, config) = build(true);
        let tokens = [0u32, 7];
        let want = logits(&model, &mut graph, &tokens);
        let q = model.quantize(&graph).unwrap();
        let got = q.forward(&tokens).unwrap();
        assert_eq!(got.len(), tokens.len() * config.vocab_size);
        let max_diff = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 0.3, "max diff {max_diff}");
    }

    #[test]
    fn rejects_bad_tokens() {
        let (graph, model, config) = build(false);
        let q = model.quantize(&graph).unwrap();
        assert!(q.forward(&[]).is_err());
        assert!(q.forward(&vec![1; config.max_seq_len + 1]).is_err());
        assert!(q.forward(&[config.vocab_size as u32]).is_err());
    }
}
