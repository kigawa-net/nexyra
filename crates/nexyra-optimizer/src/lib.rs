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
use rayon::prelude::*;

/// これ以上の要素数なら 1 パラメータ内を並列に更新する。
const PARALLEL_MIN_ELEMS: usize = 32_768;

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-optimizer";

/// 最適化器。
pub trait Optimizer {
    /// `params` の各パラメータを、`graph` に保持された勾配で 1 ステップ更新する。
    ///
    /// 勾配の無いパラメータはスキップする。
    fn step(&mut self, graph: &mut Graph, params: &[NodeId]) -> Result<()>;

    /// 学習率を差し替える。有限かつ `>= 0` でなければ `InvalidArgument`。
    fn set_lr(&mut self, lr: f32) -> Result<()>;
}

fn check_lr(lr: f32) -> Result<()> {
    if lr.is_finite() && lr >= 0.0 {
        Ok(())
    } else {
        Err(invalid("lr must be finite and >= 0"))
    }
}

/// 学習率スケジュール。[`LrSchedule::learning_rate`] でステップごとの値を得る。
#[derive(Debug, Clone, PartialEq)]
pub enum LrSchedule {
    /// 常に `base_lr`。
    Constant,
    /// 線形ウォームアップ後に一定。
    ///
    /// `step < warmup_steps` の間は `base_lr * (step + 1) / warmup_steps`
    /// （最後のウォームアップステップ `warmup_steps - 1` で `base_lr` に到達）、以降は `base_lr`。
    /// 実際に使うピーク値は `learning_rate` の引数 `base_lr` で、`base_lr` フィールドは
    /// 設定の自己記述用（`learning_rate` では参照しない）。
    LinearWarmup {
        /// ウォームアップのステップ数（0 ならウォームアップなし）。
        warmup_steps: usize,
        /// ピーク学習率（記録用。計算には引数の `base_lr` を使う）。
        base_lr: f32,
    },
    /// 線形ウォームアップ後にコサイン減衰。
    ///
    /// `step < warmup_steps` は [`LrSchedule::LinearWarmup`] と同じ。以降は
    /// `progress = (step - warmup_steps) / (total_steps - 1 - warmup_steps)`（`[0, 1]` に clamp）として
    /// `min_lr + (base_lr - min_lr) * 0.5 * (1 + cos(pi * progress))`。
    /// よって `step = warmup_steps` で `base_lr`、最終ステップ `total_steps - 1` で `min_lr`。
    /// 分母が 0（`warmup_steps >= total_steps - 1`）の場合は減衰区間が無いものとして
    /// `progress = 0`（`base_lr`）。`total_steps = 0` も同様に減衰なし。
    Cosine {
        /// ウォームアップのステップ数（0 ならウォームアップなし）。
        warmup_steps: usize,
        /// 最終学習率。
        min_lr: f32,
    },
}

impl LrSchedule {
    /// 0 始まりの `step`（全 `total_steps` ステップ中）に適用する学習率。
    pub fn learning_rate(&self, base_lr: f32, step: usize, total_steps: usize) -> f32 {
        let warmup = |w: usize| base_lr * (step + 1) as f32 / w as f32;
        match *self {
            Self::Constant => base_lr,
            Self::LinearWarmup { warmup_steps, .. } => {
                if step < warmup_steps {
                    warmup(warmup_steps)
                } else {
                    base_lr
                }
            }
            Self::Cosine {
                warmup_steps,
                min_lr,
            } => {
                if step < warmup_steps {
                    return warmup(warmup_steps);
                }
                let denom = total_steps.saturating_sub(1).saturating_sub(warmup_steps);
                let progress = if denom == 0 {
                    0.0
                } else {
                    ((step - warmup_steps) as f32 / denom as f32).min(1.0)
                };
                min_lr + (base_lr - min_lr) * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos())
            }
        }
    }

    /// 設定値（`min_lr` / `base_lr`）が有限かつ `>= 0` か検証する。
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Constant => Ok(()),
            Self::LinearWarmup { base_lr, .. } => check_lr(base_lr),
            Self::Cosine { min_lr, .. } => check_lr(min_lr),
        }
    }
}

/// 勾配の全体 L2 ノルムが `max_norm` を超えたら、全勾配を `max_norm / norm` 倍する。
///
/// 戻り値はクリップ前のノルム（二乗和は f64 で集計）。勾配の無いパラメータは無視。
/// `max_norm` が有限の正数でなければ `InvalidArgument`。ノルムが非有限でも `InvalidArgument`
/// （勾配は変更しない）。
pub fn clip_grad_norm(graph: &mut Graph, params: &[NodeId], max_norm: f32) -> Result<f32> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err(invalid("max_norm must be finite and > 0"));
    }
    let mut sum = 0.0f64;
    for &id in params {
        if let Some(g) = graph.grad(id) {
            sum += g
                .to_vec()
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>();
        }
    }
    let norm = sum.sqrt();
    if !norm.is_finite() || norm > f64::from(f32::MAX) {
        return Err(Error::invalid_argument("gradient norm is not finite"));
    }
    if norm > f64::from(max_norm) {
        let scale = (f64::from(max_norm) / norm) as f32;
        map_grads(graph, params, |x| x * scale)?;
    }
    Ok(norm as f32)
}

/// 各勾配要素を `[-max_value, max_value]` に clamp する。勾配の無いパラメータは無視。
///
/// `max_value` が有限の正数でなければ `InvalidArgument`。
pub fn clip_grad_value(graph: &mut Graph, params: &[NodeId], max_value: f32) -> Result<()> {
    if !max_value.is_finite() || max_value <= 0.0 {
        return Err(invalid("max_value must be finite and > 0"));
    }
    map_grads(graph, params, |x| x.clamp(-max_value, max_value))
}

fn map_grads(graph: &mut Graph, params: &[NodeId], f: impl Fn(f32) -> f32) -> Result<()> {
    for &id in params {
        let Some(g) = graph.take_grad(id) else {
            continue;
        };
        let data: Vec<f32> = g.to_vec().into_iter().map(&f).collect();
        graph.set_grad(id, Some(Tensor::from_vec(g.shape().clone(), data)?))?;
    }
    Ok(())
}

fn invalid(msg: &str) -> Error {
    Error::invalid_argument(format!("invalid hyperparameter: {msg}"))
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
    fn set_lr(&mut self, lr: f32) -> Result<()> {
        check_lr(lr)?;
        self.lr = lr;
        Ok(())
    }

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
    fn set_lr(&mut self, lr: f32) -> Result<()> {
        check_lr(lr)?;
        self.lr = lr;
        Ok(())
    }

    fn step(&mut self, graph: &mut Graph, params: &[NodeId]) -> Result<()> {
        let (beta1, beta2, eps, lr, weight_decay) =
            (self.beta1, self.beta2, self.eps, self.lr, self.weight_decay);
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
            let bc1 = 1.0 - beta1.powi(st.t);
            let bc2 = 1.0 - beta2.powi(st.t);
            let update = |x: &mut f32, &g: &f32, m: &mut f32, v: &mut f32| {
                *m = beta1 * *m + (1.0 - beta1) * g;
                *v = beta2 * *v + (1.0 - beta2) * g * g;
                let m_hat = *m / bc1;
                let v_hat = *v / bc2;
                *x *= 1.0 - lr * weight_decay;
                *x -= lr * m_hat / (v_hat.sqrt() + eps);
            };
            if rayon::current_num_threads() > 1 && x.len() >= PARALLEL_MIN_ELEMS {
                x.par_iter_mut()
                    .zip(g.par_iter())
                    .zip(st.m.par_iter_mut())
                    .zip(st.v.par_iter_mut())
                    .for_each(|(((x, &g), m), v)| update(x, &g, m, v));
            } else {
                for i in 0..x.len() {
                    update(&mut x[i], &g[i], &mut st.m[i], &mut st.v[i]);
                }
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

    fn grad_leaf(g: &mut Graph, _be: &CpuBackend, x0: &[f32]) -> NodeId {
        let shape = Shape::new(vec![x0.len()]).unwrap();
        g.leaf(Tensor::from_vec(shape, x0.to_vec()).unwrap(), true)
    }

    fn with_grad(g: &mut Graph, x: NodeId, grad: &[f32]) {
        let shape = g.value(x).unwrap().shape().clone();
        g.set_grad(x, Some(Tensor::from_vec(shape, grad.to_vec()).unwrap()))
            .unwrap();
    }

    fn grad_of(g: &Graph, x: NodeId) -> Vec<f32> {
        g.grad(x).unwrap().to_vec()
    }

    #[test]
    fn clip_norm_noop_below_threshold() {
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let a = grad_leaf(&mut g, &be, &[0.0, 0.0]);
        let b = grad_leaf(&mut g, &be, &[0.0]);
        with_grad(&mut g, a, &[3.0, 0.0]);
        with_grad(&mut g, b, &[4.0]);
        let n = clip_grad_norm(&mut g, &[a, b], 10.0).unwrap();
        assert!((n - 5.0).abs() < 1e-6);
        assert_eq!(grad_of(&g, a), vec![3.0, 0.0]);
        assert_eq!(grad_of(&g, b), vec![4.0]);
    }

    #[test]
    fn clip_norm_scales_uniformly() {
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let a = grad_leaf(&mut g, &be, &[0.0, 0.0]);
        let b = grad_leaf(&mut g, &be, &[0.0]);
        with_grad(&mut g, a, &[3.0, 0.0]);
        with_grad(&mut g, b, &[4.0]);
        let n = clip_grad_norm(&mut g, &[a, b], 1.0).unwrap();
        assert!((n - 5.0).abs() < 1e-6, "returns pre-clip norm");
        let (ga, gb) = (grad_of(&g, a), grad_of(&g, b));
        let after = (ga[0] * ga[0] + ga[1] * ga[1] + gb[0] * gb[0]).sqrt();
        assert!((after - 1.0).abs() < 1e-5, "after = {after}");
        // 比 3:4 が保たれる
        assert!((ga[0] / gb[0] - 0.75).abs() < 1e-5);
        assert_eq!(ga[1], 0.0);
    }

    #[test]
    fn clip_norm_errors_and_ignores_missing_grad() {
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let a = grad_leaf(&mut g, &be, &[0.0]);
        let b = grad_leaf(&mut g, &be, &[0.0]);
        with_grad(&mut g, a, &[2.0]);
        // b は勾配なし: 無視される
        assert!((clip_grad_norm(&mut g, &[a, b], 100.0).unwrap() - 2.0).abs() < 1e-6);
        assert!(g.grad(b).is_none());
        // 勾配が全く無ければノルム 0
        assert_eq!(clip_grad_norm(&mut g, &[b], 1.0).unwrap(), 0.0);
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(clip_grad_norm(&mut g, &[a], bad).is_err());
            assert!(clip_grad_value(&mut g, &[a], bad).is_err());
        }
        with_grad(&mut g, a, &[f32::NAN]);
        assert!(clip_grad_norm(&mut g, &[a], 1.0).is_err());
    }

    #[test]
    fn clip_value_clamps() {
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let a = grad_leaf(&mut g, &be, &[0.0; 4]);
        with_grad(&mut g, a, &[-5.0, -0.5, 0.5, 5.0]);
        clip_grad_value(&mut g, &[a], 1.0).unwrap();
        assert_eq!(grad_of(&g, a), vec![-1.0, -0.5, 0.5, 1.0]);
    }

    #[test]
    fn schedule_constant_and_warmup() {
        assert_eq!(LrSchedule::Constant.learning_rate(0.1, 7, 10), 0.1);
        let s = LrSchedule::LinearWarmup {
            warmup_steps: 4,
            base_lr: 0.1,
        };
        assert!((s.learning_rate(0.1, 0, 10) - 0.025).abs() < 1e-7);
        assert!((s.learning_rate(0.1, 3, 10) - 0.1).abs() < 1e-7);
        assert_eq!(s.learning_rate(0.1, 4, 10), 0.1);
        assert_eq!(s.learning_rate(0.1, 9, 10), 0.1);
    }

    #[test]
    fn schedule_cosine_endpoints() {
        let s = LrSchedule::Cosine {
            warmup_steps: 2,
            min_lr: 0.01,
        };
        let lr = |step| s.learning_rate(0.1, step, 11);
        assert!((lr(0) - 0.05).abs() < 1e-7);
        assert!((lr(1) - 0.1).abs() < 1e-7);
        assert!((lr(2) - 0.1).abs() < 1e-7, "decay starts at base_lr");
        // 中間: step 6 → progress 0.5 → (base+min)/2
        assert!((lr(6) - 0.055).abs() < 1e-6, "mid = {}", lr(6));
        assert!((lr(10) - 0.01).abs() < 1e-6, "end = {}", lr(10));
        assert!((lr(50) - 0.01).abs() < 1e-6, "clamped beyond end");
        for st in 2..10 {
            assert!(lr(st + 1) <= lr(st) + 1e-7, "monotone decay");
        }
    }

    #[test]
    fn schedule_cosine_degenerate() {
        let s = LrSchedule::Cosine {
            warmup_steps: 0,
            min_lr: 0.0,
        };
        assert!((s.learning_rate(0.1, 0, 5) - 0.1).abs() < 1e-7);
        assert!(s.learning_rate(0.1, 4, 5).abs() < 1e-7);
        // total_steps = 0 / 1: 減衰なし（base_lr）
        assert_eq!(s.learning_rate(0.1, 0, 0), 0.1);
        assert_eq!(s.learning_rate(0.1, 0, 1), 0.1);
        // warmup が全体以上: 常にウォームアップ
        let w = LrSchedule::Cosine {
            warmup_steps: 10,
            min_lr: 0.0,
        };
        assert!(w.learning_rate(0.1, 4, 5) < 0.1);
        assert!(LrSchedule::Cosine {
            warmup_steps: 0,
            min_lr: -1.0
        }
        .validate()
        .is_err());
        assert!(s.validate().is_ok());
    }

    #[test]
    fn set_lr_changes_and_validates() {
        let mut sgd = Sgd::new(0.1).unwrap();
        sgd.set_lr(0.5).unwrap();
        assert_eq!(sgd.lr(), 0.5);
        assert!(sgd.set_lr(-1.0).is_err());
        assert!(sgd.set_lr(f32::NAN).is_err());
        let mut adam = AdamW::with_lr(0.1).unwrap();
        adam.set_lr(0.0).unwrap();
        assert_eq!(adam.lr(), 0.0);
        assert!(adam.set_lr(f32::INFINITY).is_err());
    }
}
