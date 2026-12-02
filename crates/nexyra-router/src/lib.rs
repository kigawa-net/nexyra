//! # nexyra-router
//!
//! Neural Router のルーティング計算。
//!
//! 各トークンのゲート logits から softmax を取り、上位 `top_k` の Expert を選ぶ。
//! 選ばれた重みは再正規化する。学習済みのゲート（Linear）との接続は上位層の責務で、
//! ここでは数値計算と負荷分散損失だけを提供する。
//!
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use nexyra_compute::Backend;
use nexyra_core::{Error, Result};
use nexyra_graph::{Graph, NodeId};
use nexyra_neural::Linear;
use nexyra_tensor::{Shape, Tensor};

pub mod expert_net;
pub mod moe;

pub use expert_net::{exchange_tokens, ExpertPlacement, TokenLink};
pub use moe::Moe;

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-router";

/// Router の設定。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterConfig {
    /// Expert の数。
    pub experts: usize,
    /// 1 トークンあたりに選ぶ Expert の数。
    pub top_k: usize,
}

impl RouterConfig {
    /// 設定を作り、検証する。
    pub fn new(experts: usize, top_k: usize) -> Result<Self> {
        let config = Self { experts, top_k };
        config.validate()?;
        Ok(config)
    }

    /// `experts > 0` かつ `1 <= top_k <= experts` を要求する。
    pub fn validate(&self) -> Result<()> {
        if self.experts == 0 {
            return Err(Error::invalid_argument(
                "router: experts must be greater than 0",
            ));
        }
        if self.top_k == 0 || self.top_k > self.experts {
            return Err(Error::invalid_argument(
                "router: top_k must be in 1..=experts",
            ));
        }
        Ok(())
    }
}

/// 学習済みのゲート（`Linear`）を持つ Router。
///
/// `logits` はゲートの出力 `[tokens, experts]`。`routing` はその値を読み取って
/// [`route`] を適用し、ルーティング結果と logits ノードを返す。
#[derive(Debug, Clone)]
pub struct Router {
    gate: Linear,
    config: RouterConfig,
}

impl Router {
    /// `hidden` 次元の入力から `experts` 個の logits を出すゲートを初期化する。
    pub fn init(graph: &mut Graph, hidden: usize, config: RouterConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        if hidden == 0 {
            return Err(Error::invalid_argument(
                "router: hidden must be greater than 0",
            ));
        }
        let gate = Linear::init_no_bias(graph, hidden, config.experts, seed)?;
        Ok(Self { gate, config })
    }

    /// 設定。
    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    /// ゲート。
    pub fn gate(&self) -> &Linear {
        &self.gate
    }

    /// 学習対象のパラメータ（ゲートの重み）。
    pub fn params(&self) -> Vec<NodeId> {
        self.gate.params()
    }

    /// `x[tokens, hidden]` からゲート logits `[tokens, experts]` を計算する。
    pub fn logits(&self, graph: &mut Graph, be: &impl Backend, x: NodeId) -> Result<NodeId> {
        self.gate.forward(graph, be, x)
    }

    /// ゲート logits を計算し、トークンごとの top-k を返す。
    ///
    /// `x` は `[tokens, hidden]` で、`hidden` は初期化時の次元と一致すること。
    pub fn routing(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
    ) -> Result<(Routing, NodeId)> {
        let input = graph.value(x)?;
        let dims = input.shape().dims();
        if dims.len() != 2 || dims[1] != self.gate.in_features() {
            return Err(Error::shape(format!(
                "router: expected [tokens, {}], got {dims:?}",
                self.gate.in_features()
            )));
        }
        let tokens = dims[0];
        if tokens == 0 {
            return Err(Error::invalid_argument(
                "router: tokens must be greater than 0",
            ));
        }
        let logits = self.logits(graph, be, x)?;
        let routing = route(&graph.value(logits)?.to_vec(), tokens, &self.config)?;
        Ok((routing, logits))
    }

    /// ゲート学習用の負荷分散補助損失（微分可能）。
    ///
    /// `experts * mean_tokens(sum_i p_i * f_i)` を返す。`p` はゲートの softmax、
    /// `f` は [`Routing::load`] の割合（定数）。`logits` は `[tokens, experts]` で、
    /// `routing` と一致していること。戻り値はスカラー形状のノード。
    pub fn aux_loss(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        logits: NodeId,
        routing: &Routing,
    ) -> Result<NodeId> {
        load_balance_loss(graph, be, logits, routing)
    }
}

/// ゲート logits とルーティングから負荷分散補助損失を作る。
///
/// `experts * mean_tokens(sum_i p_i * f_i)`。`p` は softmax（微分可能）、
/// `f` は割り当て数の割合（定数）。ゲートに勾配が流れる。
pub fn load_balance_loss(
    graph: &mut Graph,
    be: &impl Backend,
    logits: NodeId,
    routing: &Routing,
) -> Result<NodeId> {
    let value = graph.value(logits)?;
    let dims = value.shape().dims();
    if dims.len() != 2 || dims[0] != routing.tokens || dims[1] != routing.experts {
        return Err(Error::shape(format!(
            "router: logits {dims:?} do not match routing {}x{}",
            routing.tokens, routing.experts
        )));
    }
    let tokens = dims[0];
    let experts = dims[1];
    let total: usize = routing.load.iter().sum();
    if total == 0 {
        return Err(Error::invalid_argument("router: empty routing load"));
    }
    let mut f = Vec::with_capacity(tokens * experts);
    for _ in 0..tokens {
        for &n in &routing.load {
            f.push(n as f32 / total as f32);
        }
    }
    let f = graph.leaf(
        Tensor::from_vec(Shape::new(vec![tokens, experts])?, f)?,
        false,
    );
    let probs = graph.softmax(be, logits, tokens, experts)?;
    let weighted = graph.mul(be, probs, f)?;
    let sum = graph.sum_all(be, weighted)?;
    graph.scale(be, sum, experts as f32 / tokens as f32)
}

/// 1 トークンに対する Expert の割り当て。
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertScore {
    /// Expert の番号。
    pub expert: usize,
    /// 再正規化後の重み（選ばれた Expert の合計が 1）。
    pub weight: f32,
}

/// ルーティング結果。
#[derive(Debug, Clone, PartialEq)]
pub struct Routing {
    /// トークン数。
    pub tokens: usize,
    /// Expert 数。
    pub experts: usize,
    /// トークンごとの割り当て（重みの降順）。
    pub assignments: Vec<Vec<ExpertScore>>,
    /// Expert ごとの割り当て数（top-k の合計）。
    pub load: Vec<usize>,
}

impl Routing {
    /// 負荷分散損失。一様なら 1、1 つの Expert に集中すると `experts` に近づく。
    ///
    /// `experts * sum_i (load_i / total)^2`。`total` は割り当ての総数。
    pub fn load_balance_loss(&self) -> f32 {
        let total: usize = self.load.iter().sum();
        if total == 0 {
            return 0.0;
        }
        let total = total as f32;
        let sum: f32 = self
            .load
            .iter()
            .map(|&n| {
                let f = n as f32 / total;
                f * f
            })
            .sum();
        self.experts as f32 * sum
    }
}

fn softmax_row(row: &[f32]) -> Result<Vec<f32>> {
    if row.iter().any(|v| v.is_nan()) {
        return Err(Error::invalid_argument("router: logits contain NaN"));
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Err(Error::invalid_argument(
            "router: logits have no finite value",
        ));
    }
    let mut exp = Vec::with_capacity(row.len());
    let mut sum = 0.0f32;
    for &v in row {
        let e = (v - max).exp();
        sum += e;
        exp.push(e);
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::invalid_argument("router: softmax overflow"));
    }
    for v in &mut exp {
        *v /= sum;
    }
    Ok(exp)
}

/// `logits[tokens * experts]` から各トークンの上位 `top_k` を選ぶ。
///
/// - 重みは行ごとの softmax → 上位 `top_k` → 再正規化。
/// - 同値の場合は Expert 番号の小さい方を優先する（決定的）。
/// - `logits.len() != tokens * experts`、NaN、全要素が `-inf` はエラー。
pub fn route(logits: &[f32], tokens: usize, config: &RouterConfig) -> Result<Routing> {
    config.validate()?;
    if tokens == 0 {
        return Err(Error::invalid_argument(
            "router: tokens must be greater than 0",
        ));
    }
    let want = tokens.checked_mul(config.experts).ok_or(Error::Overflow)?;
    if logits.len() != want {
        return Err(Error::shape(format!(
            "router: expected {want} logits, got {}",
            logits.len()
        )));
    }

    let mut assignments = Vec::with_capacity(tokens);
    let mut load = vec![0usize; config.experts];
    for token in 0..tokens {
        let row = &logits[token * config.experts..(token + 1) * config.experts];
        let probs = softmax_row(row)?;
        let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let selected = &ranked[..config.top_k];
        let sum: f32 = selected.iter().map(|(_, p)| *p).sum();
        if sum <= 0.0 {
            return Err(Error::invalid_argument(
                "router: selected experts have zero probability",
            ));
        }
        let mut scores = Vec::with_capacity(config.top_k);
        for &(expert, prob) in selected {
            load[expert] += 1;
            scores.push(ExpertScore {
                expert,
                weight: prob / sum,
            });
        }
        assignments.push(scores);
    }
    Ok(Routing {
        tokens,
        experts: config.experts,
        assignments,
        load,
    })
}

/// 動的計算深度のポリシー。
///
/// 難易度に応じて基本ステップ数を増やし、計算予算（`steps * step_cost`）を超えない
/// 範囲に収める。`min_steps` は予算を超えても必ず実行する下限。
#[derive(Debug, Clone, PartialEq)]
pub struct DepthPolicy {
    /// 最小ステップ数（1 以上）。
    pub min_steps: u32,
    /// 最大ステップ数。
    pub max_steps: u32,
    /// 難易度 0 のときのステップ数。
    pub base_steps: u32,
    /// 難易度 1 あたりに増やすステップ数。
    pub difficulty_scale: f32,
    /// 1 ステップあたりの計算コスト。
    pub step_cost: f32,
}

impl DepthPolicy {
    /// 設定を作り、検証する。
    pub fn new(
        min_steps: u32,
        max_steps: u32,
        base_steps: u32,
        difficulty_scale: f32,
        step_cost: f32,
    ) -> Result<Self> {
        let policy = Self {
            min_steps,
            max_steps,
            base_steps,
            difficulty_scale,
            step_cost,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// `min_steps > 0`、`min <= base <= max`、有限で非負の `difficulty_scale`、
    /// 有限で正の `step_cost` を要求する。
    pub fn validate(&self) -> Result<()> {
        if self.min_steps == 0 {
            return Err(Error::invalid_argument(
                "router: min_steps must be greater than 0",
            ));
        }
        if self.min_steps > self.base_steps || self.base_steps > self.max_steps {
            return Err(Error::invalid_argument(
                "router: require min_steps <= base_steps <= max_steps",
            ));
        }
        if !self.difficulty_scale.is_finite() || self.difficulty_scale < 0.0 {
            return Err(Error::invalid_argument(
                "router: difficulty_scale must be finite and >= 0",
            ));
        }
        if !self.step_cost.is_finite() || self.step_cost <= 0.0 {
            return Err(Error::invalid_argument(
                "router: step_cost must be finite and > 0",
            ));
        }
        Ok(())
    }

    /// 難易度と計算予算からステップ数を決める。
    ///
    /// `base_steps + round(difficulty_scale * difficulty)` を `[min, max]` に収め、
    /// `steps * step_cost <= budget` になるまで減らす（`min_steps` 未満にはしない）。
    /// 難易度・予算は有限で 0 以上であること。
    pub fn choose_depth(&self, difficulty: f32, budget: f32) -> Result<u32> {
        self.validate()?;
        if !difficulty.is_finite() || difficulty < 0.0 {
            return Err(Error::invalid_argument(
                "router: difficulty must be finite and >= 0",
            ));
        }
        if !budget.is_finite() || budget < 0.0 {
            return Err(Error::invalid_argument(
                "router: budget must be finite and >= 0",
            ));
        }
        let raw = self.base_steps as f32 + (self.difficulty_scale * difficulty).round();
        let mut steps = raw.clamp(self.min_steps as f32, self.max_steps as f32) as u32;
        while steps > self.min_steps && steps as f32 * self.step_cost > budget {
            steps -= 1;
        }
        Ok(steps)
    }

    /// 難易度と予算から決めた回数だけ `step` を繰り返す。
    ///
    /// 戻り値は（実行したステップ数, 各ステップの結果）。`step` には 0 始まりの
    /// ステップ番号を渡す。難易度・予算の検証は [`Self::choose_depth`] と同じ。
    pub fn run_with_depth<T>(
        &self,
        difficulty: f32,
        budget: f32,
        mut step: impl FnMut(u32) -> Result<T>,
    ) -> Result<(u32, Vec<T>)> {
        let steps = self.choose_depth(difficulty, budget)?;
        let mut results = Vec::with_capacity(steps as usize);
        for i in 0..steps {
            results.push(step(i)?);
        }
        Ok((steps, results))
    }
}

/// 2 つの潜在表現の平均二乗誤差。
///
/// モジュール単位の学習で、同じ入力を別モジュールに通した表現が
/// 離れすぎないようにするための正則化項。形状は一致していること。
pub fn latent_consistency_loss(
    graph: &mut Graph,
    be: &impl Backend,
    a: NodeId,
    b: NodeId,
) -> Result<NodeId> {
    let da = graph.value(a)?.shape().dims().to_vec();
    let db = graph.value(b)?.shape().dims().to_vec();
    if da != db {
        return Err(Error::shape(format!(
            "latent: shapes differ {da:?} vs {db:?}"
        )));
    }
    let count: usize = da.iter().product();
    if count == 0 {
        return Err(Error::invalid_argument("latent: tensors must not be empty"));
    }
    let diff = graph.sub(be, a, b)?;
    let squared = graph.mul(be, diff, diff)?;
    let sum = graph.sum_all(be, squared)?;
    graph.scale(be, sum, 1.0 / count as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexyra_backend_cpu::CpuBackend;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6
    }

    #[test]
    fn config_validation() {
        assert!(RouterConfig::new(4, 2).is_ok());
        assert!(RouterConfig::new(0, 1).is_err());
        assert!(RouterConfig::new(4, 0).is_err());
        assert!(RouterConfig::new(4, 5).is_err());
    }

    #[test]
    fn routes_top_k_and_renormalizes() {
        let config = RouterConfig::new(4, 2).unwrap();
        let routing = route(&[0.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 0.0], 2, &config).unwrap();
        assert_eq!(routing.tokens, 2);
        assert_eq!(routing.load, vec![1, 1, 1, 1]);

        let first = &routing.assignments[0];
        assert_eq!(first[0].expert, 3);
        assert_eq!(first[1].expert, 2);
        let sum: f32 = first.iter().map(|s| s.weight).sum();
        assert!(close(sum, 1.0), "{sum}");
        // softmax の比 exp(1) : 1 を再正規化したもの。
        let ratio = first[0].weight / first[1].weight;
        assert!(close(ratio, std::f32::consts::E), "{ratio}");

        let second = &routing.assignments[1];
        assert_eq!(second[0].expert, 0);
        assert_eq!(second[1].expert, 1);
    }

    #[test]
    fn ties_prefer_lower_expert_id() {
        let config = RouterConfig::new(3, 1).unwrap();
        let routing = route(&[1.0, 1.0, 1.0], 1, &config).unwrap();
        assert_eq!(routing.assignments[0][0].expert, 0);
        assert!(close(routing.assignments[0][0].weight, 1.0));
    }

    #[test]
    fn load_balance_loss_uniform_and_collapsed() {
        let config = RouterConfig::new(4, 1).unwrap();
        let uniform = route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2, &config).unwrap();
        // top_k=1 で同値なら全トークンが expert 0 に行く。
        assert_eq!(uniform.load, vec![2, 0, 0, 0]);
        assert!(close(uniform.load_balance_loss(), 4.0));

        let config = RouterConfig::new(2, 1).unwrap();
        let balanced = route(&[0.0, 1.0, 1.0, 0.0], 2, &config).unwrap();
        assert_eq!(balanced.load, vec![1, 1]);
        assert!(close(balanced.load_balance_loss(), 1.0));
    }

    #[test]
    fn rejects_bad_input() {
        let config = RouterConfig::new(4, 2).unwrap();
        assert!(route(&[0.0; 7], 2, &config).is_err());
        assert!(route(&[0.0; 8], 0, &config).is_err());
        assert!(route(&[f32::NAN; 8], 2, &config).is_err());
        assert!(route(&[f32::NEG_INFINITY; 8], 2, &config).is_err());
    }

    #[test]
    fn depth_policy_validation() {
        assert!(DepthPolicy::new(1, 12, 3, 6.0, 1.0).is_ok());
        assert!(DepthPolicy::new(0, 12, 3, 6.0, 1.0).is_err());
        assert!(DepthPolicy::new(4, 12, 3, 6.0, 1.0).is_err());
        assert!(DepthPolicy::new(1, 12, 13, 6.0, 1.0).is_err());
        assert!(DepthPolicy::new(1, 12, 3, -1.0, 1.0).is_err());
        assert!(DepthPolicy::new(1, 12, 3, 6.0, 0.0).is_err());
    }

    #[test]
    fn depth_scales_with_difficulty_and_budget() {
        let policy = DepthPolicy::new(2, 12, 3, 6.0, 1.0).unwrap();
        assert_eq!(policy.choose_depth(0.0, 100.0).unwrap(), 3);
        assert_eq!(policy.choose_depth(1.0, 100.0).unwrap(), 9);
        assert_eq!(policy.choose_depth(10.0, 100.0).unwrap(), 12);

        // 予算 5 なら 5 ステップまで（下限 2 は守る）。
        assert_eq!(policy.choose_depth(1.0, 5.0).unwrap(), 5);
        assert_eq!(policy.choose_depth(1.0, 0.0).unwrap(), 2);
        // 下限を下回らない。
        assert_eq!(policy.choose_depth(1.0, 1.0).unwrap(), 2);
    }

    #[test]
    fn depth_is_monotonic_in_difficulty() {
        let policy = DepthPolicy::new(2, 12, 3, 4.0, 1.0).unwrap();
        let mut previous = 0;
        for i in 0..=10 {
            let steps = policy.choose_depth(i as f32 / 10.0, 100.0).unwrap();
            assert!(steps >= previous);
            previous = steps;
        }
    }

    #[test]
    fn depth_rejects_bad_inputs() {
        let policy = DepthPolicy::new(2, 12, 3, 6.0, 1.0).unwrap();
        assert!(policy.choose_depth(-1.0, 10.0).is_err());
        assert!(policy.choose_depth(f32::NAN, 10.0).is_err());
        assert!(policy.choose_depth(0.5, -1.0).is_err());
        assert!(policy.choose_depth(0.5, f32::INFINITY).is_err());
    }

    fn tensor(dims: &[usize], data: Vec<f32>) -> Tensor {
        Tensor::from_vec(Shape::new(dims.to_vec()).unwrap(), data).unwrap()
    }

    #[test]
    fn learned_gate_routes_tokens() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let config = RouterConfig::new(4, 2).unwrap();
        let router = Router::init(&mut graph, 8, config.clone(), 7).unwrap();
        let x = graph.leaf(
            tensor(
                &[3, 8],
                (0..24).map(|i| (i as f32) * 0.1).collect::<Vec<_>>(),
            ),
            false,
        );
        let (routing, logits) = router.routing(&mut graph, &be, x).unwrap();
        assert_eq!(routing.tokens, 3);
        assert_eq!(routing.experts, 4);
        assert_eq!(routing.assignments.len(), 3);
        assert_eq!(routing.load.iter().sum::<usize>(), 6);
        assert_eq!(graph.value(logits).unwrap().shape().dims(), &[3, 4]);
        assert_eq!(router.params().len(), 1);
    }

    #[test]
    fn learned_gate_rejects_bad_shapes() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let config = RouterConfig::new(4, 2).unwrap();
        let router = Router::init(&mut graph, 8, config, 7).unwrap();

        let wrong = graph.leaf(tensor(&[2, 4], vec![0.0; 8]), false);
        assert!(router.routing(&mut graph, &be, wrong).is_err());

        let rank1 = graph.leaf(tensor(&[8], vec![0.0; 8]), false);
        assert!(router.routing(&mut graph, &be, rank1).is_err());

        assert!(Router::init(&mut graph, 0, RouterConfig::new(2, 1).unwrap(), 1).is_err());
    }

    #[test]
    fn aux_loss_matches_manual_and_backprops() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let config = RouterConfig::new(4, 2).unwrap();
        let router = Router::init(&mut graph, 8, config, 3).unwrap();
        let x = graph.leaf(
            tensor(
                &[2, 8],
                (0..16).map(|i| (i as f32) * 0.05 - 0.4).collect::<Vec<_>>(),
            ),
            false,
        );
        let (routing, logits) = router.routing(&mut graph, &be, x).unwrap();
        let aux = router.aux_loss(&mut graph, &be, logits, &routing).unwrap();
        let got = graph.value(aux).unwrap().to_vec()[0];

        // 手計算: softmax の確率 * load 割合 の平均 * experts。
        let logits_v = graph.value(logits).unwrap().to_vec();
        let tokens = 2usize;
        let experts = 4usize;
        let total: usize = routing.load.iter().sum();
        let mut want = 0.0f32;
        for t in 0..tokens {
            let row = &logits_v[t * experts..(t + 1) * experts];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (e, &p) in exps.iter().enumerate() {
                want += p / sum * (routing.load[e] as f32 / total as f32);
            }
        }
        want *= experts as f32 / tokens as f32;
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");

        graph.backward(&be, aux).unwrap();
        for param in router.params() {
            let grad = graph.grad(param).expect("gate grad");
            assert!(grad.to_vec().iter().all(|v| v.is_finite()));
        }

        // 形状が routing と合わない logits は拒否。
        assert!(router.aux_loss(&mut graph, &be, x, &routing).is_err());
    }
}

#[cfg(test)]
mod depth_tests {
    use super::*;
    use nexyra_backend_cpu::CpuBackend;
    use nexyra_tensor::{Shape, Tensor};

    fn tensor(dims: &[usize], data: Vec<f32>) -> Tensor {
        Tensor::from_vec(Shape::new(dims.to_vec()).unwrap(), data).unwrap()
    }

    #[test]
    fn run_with_depth_repeats_chosen_steps() {
        let policy = DepthPolicy::new(1, 5, 2, 2.0, 1.0).unwrap();
        let (steps, out) = policy.run_with_depth(0.5, 100.0, Ok).unwrap();
        assert_eq!(steps, 3);
        assert_eq!(out, vec![0, 1, 2]);

        // 予算 1.5 では 1 ステップまで。
        let (steps, out) = policy.run_with_depth(0.5, 1.5, Ok).unwrap();
        assert_eq!(steps, 1);
        assert_eq!(out, vec![0]);
    }

    #[test]
    fn run_with_depth_propagates_errors() {
        let policy = DepthPolicy::new(1, 5, 3, 0.0, 1.0).unwrap();
        let result: Result<(u32, Vec<u32>)> = policy.run_with_depth(0.0, 100.0, |i| {
            if i == 1 {
                Err(Error::invalid_argument("boom"))
            } else {
                Ok(i)
            }
        });
        assert!(result.is_err());
    }

    #[test]
    fn latent_loss_is_zero_for_identical() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let a = graph.leaf(tensor(&[2, 3], vec![1.0, -2.0, 0.5, 0.0, 3.0, -1.0]), false);
        let b = graph.leaf(tensor(&[2, 3], vec![1.0, -2.0, 0.5, 0.0, 3.0, -1.0]), false);
        let loss = latent_consistency_loss(&mut graph, &be, a, b).unwrap();
        assert_eq!(graph.value(loss).unwrap().to_vec(), vec![0.0]);
    }

    #[test]
    fn latent_loss_value_and_gradients() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let a = graph.leaf(tensor(&[2], vec![1.0, 2.0]), true);
        let b = graph.leaf(tensor(&[2], vec![0.0, 0.0]), true);
        let loss = latent_consistency_loss(&mut graph, &be, a, b).unwrap();
        assert!((graph.value(loss).unwrap().to_vec()[0] - 2.5).abs() < 1e-6);
        graph.backward(&be, loss).unwrap();
        let ga = graph.grad(a).unwrap().to_vec();
        let gb = graph.grad(b).unwrap().to_vec();
        assert!(ga.iter().all(|v| v.is_finite()));
        for (x, y) in ga.iter().zip(gb.iter()) {
            assert!((x + y).abs() < 1e-6, "{x} vs {y}");
        }
    }

    #[test]
    fn latent_loss_rejects_mismatched_shapes() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let a = graph.leaf(tensor(&[2], vec![0.0; 2]), false);
        let b = graph.leaf(tensor(&[3], vec![0.0; 3]), false);
        assert!(latent_consistency_loss(&mut graph, &be, a, b).is_err());
    }
}
