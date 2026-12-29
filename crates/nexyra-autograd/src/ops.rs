//! Transformer 用の演算（scale / broadcast_add / softmax / 正規化 / gather / SiLU / 交差エントロピー）。

use nexyra_compute::Backend;
use nexyra_core::{Error, Result};
use nexyra_tensor::Tensor;
use rayon::prelude::*;

use super::{as_slice, dims_of, make, require_rank2, t_scale, Aux, Graph, NodeId, Op};

/// これ以上の要素数なら行並列にする（スレッド起動の損益分岐）。
const PARALLEL_MIN_ELEMS: usize = 32_768;

fn require_vec(what: &str, t: &Tensor, len: usize) -> Result<()> {
    match t.shape().dims() {
        &[n] if n == len => Ok(()),
        d => Err(Error::shape(format!(
            "{what}: expected shape [{len}], got {d:?}"
        ))),
    }
}

impl Graph {
    /// 全要素を `s` 倍する。`dx = g * s`。
    pub fn scale(&mut self, _backend: &impl Backend, a: NodeId, s: f32) -> Result<NodeId> {
        let value = t_scale(&self.node(a)?.value, s)?;
        let rg = self.any_grad(&[a]);
        let id = self.push(Op::Scale, vec![a], value, rg);
        self.aux.insert(id, Aux::Scalar(s));
        Ok(id)
    }

    /// 末尾次元へのブロードキャスト加算。`a[..., cols]` に `bias[cols]` を足す。
    ///
    /// `a` は rank 1 以上、`bias` は `[cols]`。
    pub fn broadcast_add(
        &mut self,
        _backend: &impl Backend,
        a: NodeId,
        bias: NodeId,
    ) -> Result<NodeId> {
        let (va, vb) = (&self.node(a)?.value, &self.node(bias)?.value);
        let cols =
            va.shape().dims().last().copied().ok_or_else(|| {
                Error::shape("broadcast_add: lhs must have rank >= 1".to_string())
            })?;
        require_vec("broadcast_add bias", vb, cols)?;
        let b = as_slice(vb);
        let mut out = va.to_vec();
        for row in out.chunks_mut(cols) {
            for (o, bj) in row.iter_mut().zip(b.iter()) {
                *o += bj;
            }
        }
        let value = make(va.shape().dims(), out)?;
        let rg = self.any_grad(&[a, bias]);
        Ok(self.push(Op::BroadcastAdd, vec![a, bias], value, rg))
    }

    /// 行ごとの softmax。`a` の要素数は `rows * cols` で、形状は保たれる。
    pub fn softmax(
        &mut self,
        backend: &impl Backend,
        a: NodeId,
        rows: usize,
        cols: usize,
    ) -> Result<NodeId> {
        let va = &self.node(a)?.value;
        if rows == 0 || cols == 0 || va.numel() != rows * cols {
            return Err(Error::shape(format!(
                "softmax: shape {:?} does not match {rows}x{cols}",
                va.shape().dims()
            )));
        }
        let mut out = vec![0.0; va.numel()];
        backend.softmax(&as_slice(va), &mut out, rows, cols)?;
        let value = make(va.shape().dims(), out)?;
        let rg = self.any_grad(&[a]);
        let id = self.push(Op::Softmax, vec![a], value, rg);
        self.aux.insert(id, Aux::Cols(cols));
        Ok(id)
    }

    /// RMSNorm。`y = x * inv * w`、`inv = 1 / sqrt(mean(x^2) + eps)`。
    ///
    /// `x` は rank-2 `[rows, cols]`、`weight` は `[cols]`。
    pub fn rms_norm(
        &mut self,
        backend: &impl Backend,
        x: NodeId,
        weight: NodeId,
        eps: f32,
    ) -> Result<NodeId> {
        let (vx, vw) = (&self.node(x)?.value, &self.node(weight)?.value);
        let (rows, cols) = require_rank2("rms_norm x", vx)?;
        require_vec("rms_norm weight", vw, cols)?;
        let mut out = vec![0.0; vx.numel()];
        backend.rms_norm(&as_slice(vx), &as_slice(vw), &mut out, rows, cols, eps)?;
        let value = make(&[rows, cols], out)?;
        let rg = self.any_grad(&[x, weight]);
        let id = self.push(Op::RmsNorm, vec![x, weight], value, rg);
        self.aux.insert(id, Aux::Scalar(eps));
        Ok(id)
    }

    /// LayerNorm。`y = (x - mean) * inv * w + b`、`inv = 1 / sqrt(var + eps)`。
    ///
    /// `x` は rank-2 `[rows, cols]`、`weight` と `bias` は `[cols]`。
    pub fn layer_norm(
        &mut self,
        backend: &impl Backend,
        x: NodeId,
        weight: NodeId,
        bias: NodeId,
        eps: f32,
    ) -> Result<NodeId> {
        let (vx, vw, vb) = (
            &self.node(x)?.value,
            &self.node(weight)?.value,
            &self.node(bias)?.value,
        );
        let (rows, cols) = require_rank2("layer_norm x", vx)?;
        require_vec("layer_norm weight", vw, cols)?;
        require_vec("layer_norm bias", vb, cols)?;
        let mut out = vec![0.0; vx.numel()];
        backend.layer_norm(
            &as_slice(vx),
            &as_slice(vw),
            &as_slice(vb),
            &mut out,
            rows,
            cols,
            eps,
        )?;
        let value = make(&[rows, cols], out)?;
        let rg = self.any_grad(&[x, weight, bias]);
        let id = self.push(Op::LayerNorm, vec![x, weight, bias], value, rg);
        self.aux.insert(id, Aux::Scalar(eps));
        Ok(id)
    }

    /// `table[vocab, hidden]` から `indices` の行を集め、`[indices.len(), hidden]` を返す。
    ///
    /// `indices` は token ID（`u32`、語彙は `u32` に収まる前提）。範囲外の添字は
    /// `Error::IndexOutOfBounds`（`index` は `u32 as usize`）。逆伝播は各行への scatter-add。
    pub fn gather_rows(
        &mut self,
        _backend: &impl Backend,
        table: NodeId,
        indices: &[u32],
    ) -> Result<NodeId> {
        let vt = &self.node(table)?.value;
        let (vocab, hidden) = require_rank2("gather_rows table", vt)?;
        if indices.is_empty() {
            return Err(Error::shape("gather_rows: indices must not be empty"));
        }
        let data = as_slice(vt);
        let mut out = Vec::with_capacity(indices.len() * hidden);
        let mut idx = Vec::with_capacity(indices.len());
        for &i in indices {
            let i = i as usize;
            if i >= vocab {
                return Err(Error::IndexOutOfBounds {
                    index: i,
                    len: vocab,
                });
            }
            out.extend_from_slice(&data[i * hidden..(i + 1) * hidden]);
            idx.push(i);
        }
        let value = make(&[indices.len(), hidden], out)?;
        let rg = self.any_grad(&[table]);
        let id = self.push(Op::GatherRows, vec![table], value, rg);
        self.aux.insert(id, Aux::Indices(idx));
        Ok(id)
    }

    /// `src` の行を `base` の `indices` 行へ加算する（scatter-add）。
    ///
    /// `base` は `[rows, cols]`、`src` は `[indices.len(), cols]`。
    /// 同じ行を複数回指定すると加算が重なる。逆伝播は
    /// `base` へはそのまま、`src` へは `indices` 行の gather。
    pub fn scatter_add_rows(
        &mut self,
        _backend: &impl Backend,
        base: NodeId,
        indices: &[u32],
        src: NodeId,
    ) -> Result<NodeId> {
        let (vb, vs) = (&self.node(base)?.value, &self.node(src)?.value);
        let (rows, cols) = require_rank2("scatter_add_rows base", vb)?;
        let (n, src_cols) = require_rank2("scatter_add_rows src", vs)?;
        if src_cols != cols {
            return Err(Error::shape(format!(
                "scatter_add_rows: base has {cols} cols, src has {src_cols}"
            )));
        }
        if n != indices.len() {
            return Err(Error::shape(format!(
                "scatter_add_rows: src has {n} rows, expected {}",
                indices.len()
            )));
        }
        let s = vs.to_vec();
        let mut out = vb.to_vec();
        let mut idx = Vec::with_capacity(indices.len());
        for (k, &i) in indices.iter().enumerate() {
            let i = i as usize;
            if i >= rows {
                return Err(Error::IndexOutOfBounds {
                    index: i,
                    len: rows,
                });
            }
            for (d, v) in out[i * cols..(i + 1) * cols]
                .iter_mut()
                .zip(&s[k * cols..(k + 1) * cols])
            {
                *d += v;
            }
            idx.push(i);
        }
        let value = make(&[rows, cols], out)?;
        let rg = self.any_grad(&[base, src]);
        let id = self.push(Op::ScatterAddRows, vec![base, src], value, rg);
        self.aux.insert(id, Aux::Indices(idx));
        Ok(id)
    }

    /// SiLU（`x * sigmoid(x)`）。
    pub fn silu(&mut self, backend: &impl Backend, a: NodeId) -> Result<NodeId> {
        let va = &self.node(a)?.value;
        let mut out = vec![0.0; va.numel()];
        backend.silu(&as_slice(va), &mut out)?;
        let value = make(va.shape().dims(), out)?;
        let rg = self.any_grad(&[a]);
        Ok(self.push(Op::Silu, vec![a], value, rg))
    }

    /// 平均の負の対数尤度（`logsumexp` で数値安定）。結果はスカラー形状 `[]`。
    ///
    /// `logits` は `[rows, cols]`、`targets.len()` は `rows` と一致すること（不一致は
    /// `Error::Shape`）。範囲外の target は `Error::IndexOutOfBounds`。
    /// target は token ID と同じ `u32` で受け取る。
    pub fn cross_entropy(
        &mut self,
        _backend: &impl Backend,
        logits: NodeId,
        targets: &[u32],
    ) -> Result<NodeId> {
        let vl = &self.node(logits)?.value;
        let (rows, cols) = require_rank2("cross_entropy logits", vl)?;
        if rows == 0 || targets.len() != rows {
            return Err(Error::shape(format!(
                "cross_entropy: {} targets for {rows} rows",
                targets.len()
            )));
        }
        let data = vl.to_vec();
        if let Some(&t) = targets.iter().find(|&&t| t as usize >= cols) {
            return Err(Error::IndexOutOfBounds {
                index: t as usize,
                len: cols,
            });
        }
        let row_loss = |row: &[f32], t: usize| {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max + row.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
            lse - row[t]
        };
        // 行ごとの損失を集めてから行順に足す（並列でも加算順序は同じ）。
        let losses: Vec<f32> = if rayon::current_num_threads() > 1
            && rows.saturating_mul(cols) >= PARALLEL_MIN_ELEMS
        {
            data.par_chunks(cols)
                .zip(targets.par_iter())
                .map(|(row, &t)| row_loss(row, t as usize))
                .collect()
        } else {
            data.chunks(cols)
                .zip(targets)
                .map(|(row, &t)| row_loss(row, t as usize))
                .collect()
        };
        let total: f32 = losses.iter().sum();
        let value = make(&[], vec![total / rows as f32])?;
        let rg = self.any_grad(&[logits]);
        let id = self.push(Op::CrossEntropy, vec![logits], value, rg);
        self.aux.insert(
            id,
            Aux::Indices(targets.iter().map(|&t| t as usize).collect()),
        );
        Ok(id)
    }

    /// 本ファイルの演算の逆伝播。
    pub(super) fn transformer_grads(
        &self,
        op: Op,
        id: NodeId,
        g: &Tensor,
    ) -> Result<Vec<(NodeId, Tensor)>> {
        let node = &self.nodes[id.0];
        let val = |i: usize| &self.nodes[node.inputs[i].0].value;
        let inp = |i: usize| node.inputs[i];
        let gd = g.to_vec();
        let scalar = || match self.aux.get(&id) {
            Some(Aux::Scalar(v)) => Ok(*v),
            _ => Err(Error::Unsupported("missing scalar parameter")),
        };
        let indices = || match self.aux.get(&id) {
            Some(Aux::Indices(v)) => Ok(v.as_slice()),
            _ => Err(Error::Unsupported("missing index parameter")),
        };
        Ok(match op {
            Op::Scale => vec![(inp(0), t_scale(g, scalar()?)?)],
            Op::BroadcastAdd => {
                let cols = val(1).numel();
                let mut db = vec![0.0; cols];
                for row in gd.chunks(cols) {
                    for (d, v) in db.iter_mut().zip(row) {
                        *d += v;
                    }
                }
                vec![(inp(0), g.clone()), (inp(1), make(&[cols], db)?)]
            }
            Op::Softmax => {
                let y = node.value.to_vec();
                let Some(Aux::Cols(cols)) = self.aux.get(&id) else {
                    return Err(Error::Unsupported("missing softmax column count"));
                };
                let cols = *cols;
                let mut dx = vec![0.0; y.len()];
                let run = |dr: &mut [f32], yr: &[f32], gr: &[f32]| {
                    let dot: f32 = yr.iter().zip(gr).map(|(a, b)| a * b).sum();
                    for ((d, yv), gv) in dr.iter_mut().zip(yr).zip(gr) {
                        *d = yv * (gv - dot);
                    }
                };
                if rayon::current_num_threads() > 1 && y.len() >= PARALLEL_MIN_ELEMS {
                    dx.par_chunks_mut(cols)
                        .zip(y.par_chunks(cols))
                        .zip(gd.par_chunks(cols))
                        .for_each(|((dr, yr), gr)| run(dr, yr, gr));
                } else {
                    for ((dr, yr), gr) in
                        dx.chunks_mut(cols).zip(y.chunks(cols)).zip(gd.chunks(cols))
                    {
                        run(dr, yr, gr);
                    }
                }
                vec![(inp(0), make(&dims_of(&node.value), dx)?)]
            }
            Op::RmsNorm => {
                let eps = scalar()?;
                let (rows, cols) = require_rank2("rms_norm", val(0))?;
                let (x, w) = (val(0).to_vec(), val(1).to_vec());
                let mut dx = vec![0.0; rows * cols];
                let mut dw = vec![0.0; cols];
                if rayon::current_num_threads() > 1
                    && rows > 1
                    && rows.saturating_mul(cols) >= PARALLEL_MIN_ELEMS
                {
                    dx.par_chunks_mut(cols).enumerate().for_each(|(r, drow)| {
                        let xr = &x[r * cols..(r + 1) * cols];
                        let gr = &gd[r * cols..(r + 1) * cols];
                        let ms = xr.iter().map(|v| v * v).sum::<f32>() / cols as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        let s: f32 = (0..cols).map(|i| gr[i] * w[i] * xr[i]).sum();
                        let k = inv * inv * inv / cols as f32 * s;
                        for j in 0..cols {
                            drow[j] = inv * w[j] * gr[j] - k * xr[j];
                        }
                    });
                    // dw は行順に足して加算順序を保つ。
                    for r in 0..rows {
                        let xr = &x[r * cols..(r + 1) * cols];
                        let gr = &gd[r * cols..(r + 1) * cols];
                        let ms = xr.iter().map(|v| v * v).sum::<f32>() / cols as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        for j in 0..cols {
                            dw[j] += gr[j] * xr[j] * inv;
                        }
                    }
                } else {
                    for r in 0..rows {
                        let xr = &x[r * cols..(r + 1) * cols];
                        let gr = &gd[r * cols..(r + 1) * cols];
                        let ms = xr.iter().map(|v| v * v).sum::<f32>() / cols as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        let s: f32 = (0..cols).map(|i| gr[i] * w[i] * xr[i]).sum();
                        let k = inv * inv * inv / cols as f32 * s;
                        for j in 0..cols {
                            dw[j] += gr[j] * xr[j] * inv;
                            dx[r * cols + j] = inv * w[j] * gr[j] - k * xr[j];
                        }
                    }
                }
                vec![
                    (inp(0), make(&[rows, cols], dx)?),
                    (inp(1), make(&[cols], dw)?),
                ]
            }
            Op::LayerNorm => {
                let eps = scalar()?;
                let (rows, cols) = require_rank2("layer_norm", val(0))?;
                let (x, w) = (val(0).to_vec(), val(1).to_vec());
                let mut dx = vec![0.0; rows * cols];
                let mut dw = vec![0.0; cols];
                let mut db = vec![0.0; cols];
                let n = cols as f32;
                for r in 0..rows {
                    let xr = &x[r * cols..(r + 1) * cols];
                    let gr = &gd[r * cols..(r + 1) * cols];
                    let mean = xr.iter().sum::<f32>() / n;
                    let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
                    let inv = 1.0 / (var + eps).sqrt();
                    let xhat: Vec<f32> = xr.iter().map(|v| (v - mean) * inv).collect();
                    let sum_gw: f32 = (0..cols).map(|i| gr[i] * w[i]).sum();
                    let sum_gwx: f32 = (0..cols).map(|i| gr[i] * w[i] * xhat[i]).sum();
                    for j in 0..cols {
                        db[j] += gr[j];
                        dw[j] += gr[j] * xhat[j];
                        dx[r * cols + j] =
                            inv / n * (n * gr[j] * w[j] - sum_gw - xhat[j] * sum_gwx);
                    }
                }
                vec![
                    (inp(0), make(&[rows, cols], dx)?),
                    (inp(1), make(&[cols], dw)?),
                    (inp(2), make(&[cols], db)?),
                ]
            }
            Op::GatherRows => {
                let (vocab, hidden) = require_rank2("gather_rows", val(0))?;
                let mut dt = vec![0.0; vocab * hidden];
                for (row, &i) in gd.chunks(hidden).zip(indices()?) {
                    for (d, v) in dt[i * hidden..(i + 1) * hidden].iter_mut().zip(row) {
                        *d += v;
                    }
                }
                vec![(inp(0), make(&[vocab, hidden], dt)?)]
            }
            Op::ScatterAddRows => {
                let (rows, hidden) = require_rank2("scatter_add_rows", val(0))?;
                let idx = indices()?;
                let mut ds = vec![0.0; idx.len() * hidden];
                for (k, &i) in idx.iter().enumerate() {
                    ds[k * hidden..(k + 1) * hidden]
                        .copy_from_slice(&gd[i * hidden..(i + 1) * hidden]);
                }
                vec![
                    (inp(0), make(&[rows, hidden], gd.clone())?),
                    (inp(1), make(&[idx.len(), hidden], ds)?),
                ]
            }
            Op::Silu => {
                let x = val(0).to_vec();
                let elem = |(&x, &gv): (&f32, &f32)| {
                    let s = 1.0 / (1.0 + (-x).exp());
                    gv * (s + x * s * (1.0 - s))
                };
                let dx: Vec<f32> =
                    if rayon::current_num_threads() > 1 && x.len() >= PARALLEL_MIN_ELEMS {
                        x.par_iter().zip(gd.par_iter()).map(elem).collect()
                    } else {
                        x.iter().zip(&gd).map(elem).collect()
                    };
                vec![(inp(0), make(&dims_of(val(0)), dx)?)]
            }
            Op::CrossEntropy => {
                let (rows, cols) = require_rank2("cross_entropy", val(0))?;
                let x = val(0).to_vec();
                let scale = gd[0] / rows as f32;
                let mut dl = vec![0.0; rows * cols];
                let run = |dr: &mut [f32], xr: &[f32], &t: &usize| {
                    let max = xr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = xr.iter().map(|v| (v - max).exp()).sum();
                    for (j, (d, v)) in dr.iter_mut().zip(xr).enumerate() {
                        let p = (v - max).exp() / sum;
                        *d = (p - if j == t { 1.0 } else { 0.0 }) * scale;
                    }
                };
                if rayon::current_num_threads() > 1
                    && rows.saturating_mul(cols) >= PARALLEL_MIN_ELEMS
                {
                    dl.par_chunks_mut(cols)
                        .zip(x.par_chunks(cols))
                        .zip(indices()?.par_iter())
                        .for_each(|((dr, xr), t)| run(dr, xr, t));
                } else {
                    for ((dr, xr), &t) in dl.chunks_mut(cols).zip(x.chunks(cols)).zip(indices()?) {
                        run(dr, xr, &t);
                    }
                }
                vec![(inp(0), make(&[rows, cols], dl)?)]
            }
            _ => Vec::new(),
        })
    }
}
