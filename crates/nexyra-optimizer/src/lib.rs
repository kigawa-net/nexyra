//! # nexyra-optimizer
//!
//! SGD・AdamW などの最適化器。
//!
//! パラメータの値と勾配は [`Graph`] の `value` / `grad` / `set_value` 経由で
//! 読み書きする。勾配が無い（未計算の）パラメータは更新をスキップする。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::HashMap;

use nexyra_autograd::{Graph, NodeId};
use nexyra_core::{Error, Result};
use nexyra_tensor::Tensor;

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-optimizer";

/// 最適化器。
pub trait Optimizer {
    /// `params` の各パラメータを、`graph` に保持された勾配で 1 ステップ更新する。
    ///
    /// 勾配の無いパラメータはスキップする。
    fn step(&mut self, graph: &mut Graph, params: &[NodeId]) -> Result<()>;
}

fn invalid(msg: &str) -> Error {
    // `nexyra_core::Error` に引数エラーの種別が無いため、形状エラーで代用する。
    Error::shape(format!("invalid hyperparameter: {msg}"))
}

/// 値と勾配を取り出す。勾配が無ければ `None`。長さが違えば形状エラー。
fn fetch(graph: &Graph, id: NodeId) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
    let value = graph.value(id)?.to_vec();
    let Some(grad) = graph.grad(id) else {
        return Ok(None);
    };
    let grad = grad.to_vec();
    if grad.len() != value.len() {
        return Err(Error::shape(format!(
            "grad has {} elements but value has {}",
            grad.len(),
            value.len()
        )));
    }
    Ok(Some((value, grad)))
}

fn store(graph: &mut Graph, id: NodeId, data: Vec<f32>) -> Result<()> {
    let shape = graph.value(id)?.shape().clone();
    graph.set_value(id, Tensor::from_vec(shape, data)?)
}

/// 確率的勾配降下法（任意で momentum 付き）。
///
/// `v = momentum * v + g`、`x -= lr * v`。`momentum = 0` なら素の SGD。
#[derive(Debug, Clone)]
pub struct Sgd {
    lr: f32,
    momentum: f32,
    velocity: HashMap<NodeId, Vec<f32>>,
}

impl Sgd {
    /// momentum なしの SGD。`lr` は有限であること。
    pub fn new(lr: f32) -> Result<Self> {
        Self::with_momentum(lr, 0.0)
    }

    /// momentum 付きの SGD。`momentum` は `[0, 1)`。
    pub fn with_momentum(lr: f32, momentum: f32) -> Result<Self> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(invalid("lr must be finite and >= 0"));
        }
        if !(0.0..1.0).contains(&momentum) {
            return Err(invalid("momentum must be in [0, 1)"));
        }
        Ok(Self {
            lr,
            momentum,
            velocity: HashMap::new(),
        })
    }

    /// 学習率。
    pub fn lr(&self) -> f32 {
        self.lr
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, graph: &mut Graph, params: &[NodeId]) -> Result<()> {
        for &id in params {
            let Some((mut x, g)) = fetch(graph, id)? else {
                continue;
            };
            if self.momentum == 0.0 {
                for (xi, gi) in x.iter_mut().zip(&g) {
                    *xi -= self.lr * gi;
                }
            } else {
                let v = self
                    .velocity
                    .entry(id)
                    .or_insert_with(|| vec![0.0; x.len()]);
                for ((xi, gi), vi) in x.iter_mut().zip(&g).zip(v.iter_mut()) {
                    *vi = self.momentum * *vi + gi;
                    *xi -= self.lr * *vi;
                }
            }
            store(graph, id, x)?;
        }
        Ok(())
    }
}

/// AdamW（decoupled weight decay）。状態は `NodeId` ごとに保持する。
///
/// 1 ステップあたり（`t` はそのパラメータの更新回数）:
/// `x *= 1 - lr * wd`、`m = b1 m + (1-b1) g`、`v = b2 v + (1-b2) g^2`、
/// `x -= lr * (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)`。
#[derive(Debug, Clone)]
pub struct AdamW {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    state: HashMap<NodeId, AdamState>,
}

#[derive(Debug, Clone)]
struct AdamState {
    t: i32,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamW {
    /// ハイパーパラメータを指定して作る。
    ///
    /// `lr >= 0`、`beta1`・`beta2` は `[0, 1)`、`eps > 0`、`weight_decay >= 0`、
    /// いずれも有限であること。満たさなければエラー。
    pub fn new(lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> Result<Self> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(invalid("lr must be finite and >= 0"));
        }
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err(invalid("betas must be in [0, 1)"));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(invalid("eps must be finite and > 0"));
        }
        if !weight_decay.is_finite() || weight_decay < 0.0 {
            return Err(invalid("weight_decay must be finite and >= 0"));
        }
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            state: HashMap::new(),
        })
    }

    /// 既定値（beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01）で作る。
    pub fn with_lr(lr: f32) -> Result<Self> {
        Self::new(lr, 0.9, 0.999, 1e-8, 0.01)
    }

    /// 学習率。
    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// `id` の更新回数（状態が無ければ 0）。
    pub fn steps_taken(&self, id: NodeId) -> u32 {
        self.state.get(&id).map_or(0, |s| s.t as u32)
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, graph: &mut Graph, params: &[NodeId]) -> Result<()> {
        for &id in params {
            let Some((mut x, g)) = fetch(graph, id)? else {
                continue;
            };
            let st = self.state.entry(id).or_insert_with(|| AdamState {
                t: 0,
                m: vec![0.0; x.len()],
                v: vec![0.0; x.len()],
            });
            st.t = st.t.saturating_add(1);
            let bc1 = 1.0 - self.beta1.powi(st.t);
            let bc2 = 1.0 - self.beta2.powi(st.t);
            for i in 0..x.len() {
                st.m[i] = self.beta1 * st.m[i] + (1.0 - self.beta1) * g[i];
                st.v[i] = self.beta2 * st.v[i] + (1.0 - self.beta2) * g[i] * g[i];
                let m_hat = st.m[i] / bc1;
                let v_hat = st.v[i] / bc2;
                x[i] *= 1.0 - self.lr * self.weight_decay;
                x[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
            }
            store(graph, id, x)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use nexyra_backend_cpu::CpuBackend;
    use nexyra_tensor::Shape;

    use super::*;

    fn scalar(v: f32) -> Tensor {
        Tensor::from_vec(Shape::new(Vec::new()).unwrap(), vec![v]).unwrap()
    }

    /// `(x - center)^2` を `steps` 回最小化した後の x を返す。
    fn minimize(opt: &mut dyn Optimizer, x0: f32, center: f32, steps: usize) -> f32 {
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let x = g.leaf(scalar(x0), true);
        let c = g.leaf(scalar(center), false);
        for _ in 0..steps {
            g.truncate(2);
            let d = g.sub(&be, x, c).unwrap();
            let f = g.mul(&be, d, d).unwrap();
            g.backward(&be, f).unwrap();
            opt.step(&mut g, &[x]).unwrap();
        }
        g.value(x).unwrap().to_vec()[0]
    }

    #[test]
    fn sgd_converges_on_square() {
        let mut opt = Sgd::new(0.1).unwrap();
        assert!(minimize(&mut opt, 5.0, 0.0, 100).abs() < 1e-3);
    }

    #[test]
    fn sgd_momentum_converges() {
        let mut opt = Sgd::with_momentum(0.05, 0.9).unwrap();
        assert!(minimize(&mut opt, 5.0, 0.0, 300).abs() < 1e-2);
    }

    #[test]
    fn adamw_converges_on_square() {
        let mut opt = AdamW::new(0.1, 0.9, 0.999, 1e-8, 0.0).unwrap();
        assert!(minimize(&mut opt, 5.0, 0.0, 400).abs() < 1e-2);
    }

    #[test]
    fn learning_rate_effect() {
        let slow = minimize(&mut Sgd::new(0.01).unwrap(), 5.0, 0.0, 20);
        let fast = minimize(&mut Sgd::new(0.1).unwrap(), 5.0, 0.0, 20);
        assert!(fast.abs() < slow.abs());
        // 解析解: x_n = x0 * (1 - 2 lr)^n
        assert!((slow - 5.0 * 0.98f32.powi(20)).abs() < 1e-3);
    }

    #[test]
    fn weight_decay_pulls_towards_zero() {
        // (x - 1)^2 の最小値は 1。weight decay があると 1 より小さい点に落ち着く。
        let none = minimize(
            &mut AdamW::new(0.05, 0.9, 0.999, 1e-8, 0.0).unwrap(),
            3.0,
            1.0,
            1500,
        );
        let decay = minimize(
            &mut AdamW::new(0.05, 0.9, 0.999, 1e-8, 0.5).unwrap(),
            3.0,
            1.0,
            1500,
        );
        assert!((none - 1.0).abs() < 1e-2, "none = {none}");
        assert!(decay < none - 0.05, "decay = {decay}, none = {none}");
        assert!(decay > 0.0);
    }

    #[test]
    fn adamw_decay_is_decoupled_and_exact_with_zero_grad() {
        // 勾配 0 なら Adam 項は 0 で、x は (1 - lr*wd) 倍だけ縮む。
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let x = g.leaf(scalar(2.0), true);
        let zero = g.leaf(scalar(0.0), false);
        let m = g.mul(&be, x, zero).unwrap();
        g.backward(&be, m).unwrap();
        let mut opt = AdamW::new(0.1, 0.9, 0.999, 1e-8, 0.5).unwrap();
        opt.step(&mut g, &[x]).unwrap();
        let got = g.value(x).unwrap().to_vec()[0];
        assert!((got - 2.0 * (1.0 - 0.1 * 0.5)).abs() < 1e-6, "got {got}");
    }

    #[test]
    fn adamw_first_step_uses_bias_correction() {
        // t=1 では m_hat = g, v_hat = g^2 なので更新量は lr * g / (|g| + eps) ≈ lr。
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let x = g.leaf(scalar(1.0), true);
        let f = g.mul(&be, x, x).unwrap(); // g = 2
        g.backward(&be, f).unwrap();
        let mut opt = AdamW::new(0.1, 0.9, 0.999, 1e-8, 0.0).unwrap();
        opt.step(&mut g, &[x]).unwrap();
        let got = g.value(x).unwrap().to_vec()[0];
        assert!((got - 0.9).abs() < 1e-5, "got {got}");
        assert_eq!(opt.steps_taken(x), 1);
    }

    #[test]
    fn params_without_grad_are_skipped() {
        let mut g = Graph::new();
        let x = g.leaf(scalar(1.0), true);
        let mut sgd = Sgd::new(0.1).unwrap();
        let mut adam = AdamW::with_lr(0.1).unwrap();
        sgd.step(&mut g, &[x]).unwrap();
        adam.step(&mut g, &[x]).unwrap();
        assert_eq!(g.value(x).unwrap().to_vec(), vec![1.0]);
        assert_eq!(adam.steps_taken(x), 0);
    }

    #[test]
    fn invalid_hyperparameters_rejected() {
        assert!(Sgd::new(f32::NAN).is_err());
        assert!(Sgd::with_momentum(0.1, 1.0).is_err());
        assert!(AdamW::new(0.1, 1.0, 0.9, 1e-8, 0.0).is_err());
        assert!(AdamW::new(0.1, 0.9, 0.9, 0.0, 0.0).is_err());
        assert!(AdamW::new(0.1, 0.9, 0.9, 1e-8, -1.0).is_err());
    }
}
