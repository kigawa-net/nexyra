//! # nexyra-autograd
//!
//! 逆方向自動微分と勾配の蓄積。
//!
//! [`Graph`] はノードのアリーナで、演算を呼ぶたびに forward を即時計算して
//! 結果をノードに保持する（define-by-run）。[`Graph::backward`] は根から
//! トポロジカル順に逆伝播し、同じノードへ複数経路から届いた勾配を加算する。
//!
//! 要素ごとの演算（add / sub / mul）は同一形状のみ受け付け、ブロードキャストはしない。
//! 数値はすべて `f32`。設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::borrow::Cow;
use std::collections::HashMap;

use nexyra_compute::Backend;
use nexyra_core::{Error, Result};
use nexyra_tensor::{Shape, Tensor};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-autograd";

/// [`Graph`] 内のノードを指す識別子。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(usize);

impl NodeId {
    /// アリーナ内の添字。
    pub const fn index(self) -> usize {
        self.0
    }
}

/// ノードの演算種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// 入力・パラメータ（入力ノードなし）。
    Leaf,
    /// 要素ごとの加算。
    Add,
    /// 要素ごとの減算。
    Sub,
    /// 要素ごとの乗算。
    Mul,
    /// rank-2 の行列積。
    MatMul,
    /// rank-2 の転置。
    Transpose,
    /// ReLU。
    Relu,
    /// 全要素の和（スカラー形状 `[]`）。
    SumAll,
    /// 平均二乗誤差（スカラー形状 `[]`）。入力は `[pred, target]`。
    MseLoss,
    /// 全要素の定数倍。
    Scale,
    /// 末尾次元へのブロードキャスト加算。入力は `[a, bias]`。
    BroadcastAdd,
    /// 行ごとの softmax。
    Softmax,
    /// RMSNorm。入力は `[x, weight]`。
    RmsNorm,
    /// LayerNorm。入力は `[x, weight, bias]`。
    LayerNorm,
    /// 行の収集（埋め込み引き）。
    GatherRows,
    /// 行の加算（scatter-add）。入力は `[base, src]`。
    ScatterAddRows,
    /// SiLU（`x * sigmoid(x)`）。
    Silu,
    /// 平均交差エントロピー（スカラー形状 `[]`）。
    CrossEntropy,
}

/// 演算ごとの補助パラメータ（`Op` を `Copy + Eq` に保つため別管理）。
#[derive(Debug, Clone)]
enum Aux {
    Scalar(f32),
    Cols(usize),
    Indices(Vec<usize>),
}

/// 計算グラフのノード。
#[derive(Debug, Clone)]
pub struct Node {
    op: Op,
    inputs: Vec<NodeId>,
    value: Tensor,
    requires_grad: bool,
    grad: Option<Tensor>,
}

impl Node {
    /// 演算種別。
    pub fn op(&self) -> Op {
        self.op
    }

    /// 入力ノード。
    pub fn inputs(&self) -> &[NodeId] {
        &self.inputs
    }

    /// forward の結果。
    pub fn value(&self) -> &Tensor {
        &self.value
    }

    /// 勾配を要求するか。
    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    /// 直近の `backward` で得た勾配。
    pub fn grad(&self) -> Option<&Tensor> {
        self.grad.as_ref()
    }
}

fn make(dims: &[usize], data: Vec<f32>) -> Result<Tensor> {
    Tensor::from_vec(Shape::new(dims.to_vec())?, data)
}

fn dims_of(t: &Tensor) -> Vec<usize> {
    t.shape().dims().to_vec()
}

fn require_rank2(what: &str, t: &Tensor) -> Result<(usize, usize)> {
    match t.shape().dims() {
        &[r, c] => Ok((r, c)),
        d => Err(Error::shape(format!(
            "{what}: expected rank-2 tensor, got shape {d:?}"
        ))),
    }
}

fn require_same(what: &str, a: &Tensor, b: &Tensor) -> Result<()> {
    if a.shape() == b.shape() {
        Ok(())
    } else {
        Err(Error::shape(format!(
            "{what}: shape mismatch {:?} vs {:?}",
            a.shape().dims(),
            b.shape().dims()
        )))
    }
}

/// 連続テンソルはコピーせず借用し、非連続のときだけ詰め直す。
///
/// 重みのような大きな連続テンソルを毎回 `to_vec()` で複製すると、batch 推論の
/// ように同じ重みを使い回す場面で無視できないコピー費用になる。
pub(crate) fn as_slice(t: &Tensor) -> Cow<'_, [f32]> {
    match t.data() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(t.to_vec()),
    }
}

fn binary(be: &impl Backend, op: Op, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (x, y) = (as_slice(a), as_slice(b));
    let mut out = vec![0.0; x.len()];
    match op {
        Op::Add => be.add(&x, &y, &mut out)?,
        Op::Sub => be.sub(&x, &y, &mut out)?,
        Op::Mul => be.mul(&x, &y, &mut out)?,
        _ => return Err(Error::Unsupported("not an elementwise binary op")),
    }
    make(a.shape().dims(), out)
}

fn t_add(be: &impl Backend, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(be, Op::Add, a, b)
}
fn t_sub(be: &impl Backend, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(be, Op::Sub, a, b)
}
fn t_mul(be: &impl Backend, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(be, Op::Mul, a, b)
}

fn t_matmul(be: &impl Backend, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (m, k) = require_rank2("matmul lhs", a)?;
    let (k2, n) = require_rank2("matmul rhs", b)?;
    if k != k2 {
        return Err(Error::shape(format!(
            "matmul: inner dimensions differ ({m}x{k} * {k2}x{n})"
        )));
    }
    let mut out = vec![0.0; m * n];
    be.matmul(&as_slice(a), &as_slice(b), &mut out, m, k, n)?;
    make(&[m, n], out)
}

fn t_transpose(be: &impl Backend, a: &Tensor) -> Result<Tensor> {
    let (r, c) = require_rank2("transpose", a)?;
    let mut out = vec![0.0; r * c];
    be.transpose(&as_slice(a), &mut out, r, c)?;
    make(&[c, r], out)
}

/// 全要素を `s` 倍する。
fn t_scale(a: &Tensor, s: f32) -> Result<Tensor> {
    make(
        a.shape().dims(),
        a.to_vec().into_iter().map(|v| v * s).collect(),
    )
}

/// 計算グラフ（ノードのアリーナ）。
///
/// ノードは追加順に `NodeId` が振られ、入力は常に自分より小さい `NodeId` を持つ。
#[derive(Debug, Clone, Default)]
pub struct Graph {
    nodes: Vec<Node>,
    aux: HashMap<NodeId, Aux>,
}

impl Graph {
    /// 空のグラフ。
    pub fn new() -> Self {
        Self::default()
    }

    /// ノード数。
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// ノードが無いか。
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn node(&self, id: NodeId) -> Result<&Node> {
        self.nodes.get(id.0).ok_or(Error::IndexOutOfBounds {
            index: id.0,
            len: self.nodes.len(),
        })
    }

    /// ノードを取得する。
    pub fn get(&self, id: NodeId) -> Result<&Node> {
        self.node(id)
    }

    fn push(&mut self, op: Op, inputs: Vec<NodeId>, value: Tensor, requires_grad: bool) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            op,
            inputs,
            value,
            requires_grad,
            grad: None,
        });
        id
    }

    /// 入力ノードの `requires_grad` のいずれかが真なら真。
    fn any_grad(&self, inputs: &[NodeId]) -> bool {
        inputs.iter().any(|i| self.nodes[i.0].requires_grad)
    }

    /// 葉ノード（入力・パラメータ）を追加する。
    pub fn leaf(&mut self, value: Tensor, requires_grad: bool) -> NodeId {
        self.push(Op::Leaf, Vec::new(), value, requires_grad)
    }

    /// 要素ごとの加算。形状は一致していること。
    pub fn add(&mut self, backend: &impl Backend, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.elementwise(backend, Op::Add, "add", a, b)
    }

    /// 要素ごとの減算 `a - b`。形状は一致していること。
    pub fn sub(&mut self, backend: &impl Backend, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.elementwise(backend, Op::Sub, "sub", a, b)
    }

    /// 要素ごとの乗算。形状は一致していること。
    pub fn mul(&mut self, backend: &impl Backend, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.elementwise(backend, Op::Mul, "mul", a, b)
    }

    fn elementwise(
        &mut self,
        backend: &impl Backend,
        op: Op,
        what: &str,
        a: NodeId,
        b: NodeId,
    ) -> Result<NodeId> {
        let (va, vb) = (&self.node(a)?.value, &self.node(b)?.value);
        require_same(what, va, vb)?;
        let value = binary(backend, op, va, vb)?;
        let rg = self.any_grad(&[a, b]);
        Ok(self.push(op, vec![a, b], value, rg))
    }

    /// rank-2 の行列積 `a[m,k] * b[k,n]`。
    pub fn matmul(&mut self, backend: &impl Backend, a: NodeId, b: NodeId) -> Result<NodeId> {
        let value = t_matmul(backend, &self.node(a)?.value, &self.node(b)?.value)?;
        let rg = self.any_grad(&[a, b]);
        Ok(self.push(Op::MatMul, vec![a, b], value, rg))
    }

    /// rank-2 の転置。
    pub fn transpose(&mut self, backend: &impl Backend, a: NodeId) -> Result<NodeId> {
        let value = t_transpose(backend, &self.node(a)?.value)?;
        let rg = self.any_grad(&[a]);
        Ok(self.push(Op::Transpose, vec![a], value, rg))
    }

    /// ReLU。
    pub fn relu(&mut self, backend: &impl Backend, a: NodeId) -> Result<NodeId> {
        let va = &self.node(a)?.value;
        let x = va.to_vec();
        let mut out = vec![0.0; x.len()];
        backend.relu(&x, &mut out)?;
        let value = make(va.shape().dims(), out)?;
        let rg = self.any_grad(&[a]);
        Ok(self.push(Op::Relu, vec![a], value, rg))
    }

    /// 全要素の和。結果はスカラー形状 `[]`。
    pub fn sum_all(&mut self, backend: &impl Backend, a: NodeId) -> Result<NodeId> {
        let s = backend.sum(&self.node(a)?.value.to_vec())?;
        let value = make(&[], vec![s])?;
        let rg = self.any_grad(&[a]);
        Ok(self.push(Op::SumAll, vec![a], value, rg))
    }

    /// 平均二乗誤差 `mean((pred - target)^2)`。結果はスカラー形状 `[]`。
    ///
    /// 空テンソルは形状エラー。
    pub fn mse_loss(
        &mut self,
        backend: &impl Backend,
        pred: NodeId,
        target: NodeId,
    ) -> Result<NodeId> {
        let (p, t) = (&self.node(pred)?.value, &self.node(target)?.value);
        require_same("mse_loss", p, t)?;
        let diff = t_sub(backend, p, t)?;
        let sq = t_mul(backend, &diff, &diff)?;
        let mean = backend.mean(&sq.to_vec())?;
        let value = make(&[], vec![mean])?;
        let rg = self.any_grad(&[pred, target]);
        Ok(self.push(Op::MseLoss, vec![pred, target], value, rg))
    }

    /// ノードの値。
    pub fn value(&self, id: NodeId) -> Result<&Tensor> {
        Ok(&self.node(id)?.value)
    }

    /// ノードの勾配。未計算・範囲外の場合は `None`。
    pub fn grad(&self, id: NodeId) -> Option<&Tensor> {
        self.nodes.get(id.0).and_then(|n| n.grad.as_ref())
    }

    /// ノードの勾配を取り出して消す。無い・範囲外なら `None`。
    pub fn take_grad(&mut self, id: NodeId) -> Option<Tensor> {
        self.nodes.get_mut(id.0).and_then(|n| n.grad.take())
    }

    /// ノードの勾配を書き換える（勾配クリップ用）。`None` で消す。
    ///
    /// `Some` の形状はノードの値と同じでなければならず、違えば形状エラー。
    /// 範囲外の `id` はエラー。
    pub fn set_grad(&mut self, id: NodeId, grad: Option<Tensor>) -> Result<()> {
        if let Some(g) = &grad {
            require_same("set_grad", &self.node(id)?.value, g)?;
        } else {
            self.node(id)?;
        }
        self.nodes[id.0].grad = grad;
        Ok(())
    }

    /// 勾配を持つノードの id（昇順）。
    pub fn grad_ids(&self) -> Vec<NodeId> {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.grad.is_some())
            .map(|(i, _)| NodeId(i))
            .collect()
    }

    /// 葉ノードの値を差し替える（最適化器が使う）。形状は変えられない。
    ///
    /// 葉以外のノードは forward の結果と食い違うため `Error::Unsupported`。
    pub fn set_value(&mut self, id: NodeId, value: Tensor) -> Result<()> {
        let node = self.node(id)?;
        if node.op != Op::Leaf {
            return Err(Error::Unsupported("set_value on a non-leaf node"));
        }
        require_same("set_value", &node.value, &value)?;
        self.nodes[id.0].value = value;
        Ok(())
    }

    /// 全ノードの勾配を消す。
    pub fn zero_grad(&mut self) {
        for n in &mut self.nodes {
            n.grad = None;
        }
    }

    /// 先頭 `len` ノード（通常はパラメータと入力の葉）だけを残し、勾配を消す。
    ///
    /// 学習ループで毎ステップ演算ノードを作り直す際にアリーナの肥大を防ぐ。
    /// `len` がノード数以上なら勾配を消すだけ。
    pub fn truncate(&mut self, len: usize) {
        self.nodes.truncate(len);
        self.aux.retain(|id, _| id.0 < len);
        self.zero_grad();
    }

    /// `root` から到達できるノードを、依存順（入力が先）に並べて返す。
    pub fn topo_order(&self, root: NodeId) -> Result<Vec<NodeId>> {
        self.node(root)?;
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![root];
        seen[root.0] = true;
        while let Some(id) = stack.pop() {
            for &i in &self.nodes[id.0].inputs {
                if !seen[i.0] {
                    seen[i.0] = true;
                    stack.push(i);
                }
            }
        }
        // 入力の NodeId は常に自分より小さいので、昇順が依存順になる。
        Ok(seen
            .iter()
            .enumerate()
            .filter(|(_, &s)| s)
            .map(|(i, _)| NodeId(i))
            .collect())
    }

    /// `root` を起点に逆伝播する。
    ///
    /// 既存の勾配は最初に消し、`root` へ全要素 1 の勾配を与える。
    /// 同じノードへ複数経路から届く勾配は加算される。`requires_grad = false`
    /// のノードはスキップされ、勾配は付かない。`root` が `requires_grad = false`
    /// の場合は `Error::Unsupported`。
    pub fn backward(&mut self, backend: &impl Backend, root: NodeId) -> Result<()> {
        if !self.node(root)?.requires_grad {
            return Err(Error::Unsupported("backward from a node without grad"));
        }
        let order = self.topo_order(root)?;
        self.zero_grad();
        let rv = &self.nodes[root.0].value;
        self.nodes[root.0].grad = Some(make(rv.shape().dims(), vec![1.0; rv.numel()])?);

        for &id in order.iter().rev() {
            let node = &self.nodes[id.0];
            if !node.requires_grad {
                continue;
            }
            let Some(g) = node.grad.as_ref() else {
                continue;
            };
            let contribs = self.local_grads(backend, id, g)?;
            for (input, grad) in contribs {
                if !self.nodes[input.0].requires_grad {
                    continue;
                }
                let acc = match self.nodes[input.0].grad.take() {
                    None => grad,
                    Some(prev) => t_add(backend, &prev, &grad)?,
                };
                self.nodes[input.0].grad = Some(acc);
            }
        }
        Ok(())
    }

    /// ノード `id` の出力勾配 `g` から、各入力へ流す勾配を計算する。
    fn local_grads(
        &self,
        be: &impl Backend,
        id: NodeId,
        g: &Tensor,
    ) -> Result<Vec<(NodeId, Tensor)>> {
        let node = &self.nodes[id.0];
        let val = |i: usize| &self.nodes[node.inputs[i].0].value;
        let inp = |i: usize| node.inputs[i];
        Ok(match node.op {
            Op::Leaf => Vec::new(),
            Op::Add => vec![(inp(0), g.clone()), (inp(1), g.clone())],
            Op::Sub => vec![(inp(0), g.clone()), (inp(1), t_scale(g, -1.0)?)],
            Op::Mul => vec![
                (inp(0), t_mul(be, g, val(1))?),
                (inp(1), t_mul(be, g, val(0))?),
            ],
            Op::MatMul => {
                // C = A B: dA = g B^T, dB = A^T g
                let bt = t_transpose(be, val(1))?;
                let at = t_transpose(be, val(0))?;
                vec![
                    (inp(0), t_matmul(be, g, &bt)?),
                    (inp(1), t_matmul(be, &at, g)?),
                ]
            }
            Op::Transpose => vec![(inp(0), t_transpose(be, g)?)],
            Op::Relu => {
                let mask: Vec<f32> = val(0)
                    .to_vec()
                    .into_iter()
                    .map(|x| if x > 0.0 { 1.0 } else { 0.0 })
                    .collect();
                let mask = make(g.shape().dims(), mask)?;
                vec![(inp(0), t_mul(be, g, &mask)?)]
            }
            Op::SumAll => {
                let s = g.to_vec()[0];
                let x = val(0);
                vec![(inp(0), make(&dims_of(x), vec![s; x.numel()])?)]
            }
            Op::MseLoss => {
                let (p, t) = (val(0), val(1));
                let s = g.to_vec()[0] * 2.0 / p.numel() as f32;
                let dp = t_scale(&t_sub(be, p, t)?, s)?;
                let dt = t_scale(&dp, -1.0)?;
                vec![(inp(0), dp), (inp(1), dt)]
            }
            op => self.transformer_grads(op, id, g)?,
        })
    }
}

mod ops;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ops;
