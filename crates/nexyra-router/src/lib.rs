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

use nexyra_core::{Error, Result};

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
