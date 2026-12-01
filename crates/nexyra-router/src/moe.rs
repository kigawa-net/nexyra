//! Expert 混合層（Mixture of Experts）。
//!
//! ゲートでトークンごとの Expert を選び、選ばれた Expert の出力を重み付きで
//! 足し合わせる。ここでは全 Expert を同じデバイスで計算する参照実装で、
//! Expert の分散配置（dispatch/combine）はまだ行わない。
//!
//! 出力の重みはホスト側で計算した定数なので、**出力からゲートへの勾配は流れない**。
//! ゲートを学習するときは `logits` に対して [`Router::aux_loss`] を使う。

use nexyra_compute::Backend;
use nexyra_core::{Error, Result};
use nexyra_graph::{Graph, NodeId};
use nexyra_neural::{FeedForward, Linear};
use nexyra_tensor::{Shape, Tensor};

use crate::{route, RouterConfig, Routing};

/// ゲート付きの Expert 混合層。
#[derive(Debug, Clone)]
pub struct Moe {
    experts: Vec<FeedForward>,
    gate: Linear,
    config: RouterConfig,
    hidden: usize,
}

impl Moe {
    /// `hidden` 次元の入力を `config.experts` 個の Expert に振り分ける。
    pub fn init(graph: &mut Graph, hidden: usize, config: RouterConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        if hidden == 0 {
            return Err(Error::invalid_argument(
                "moe: hidden must be greater than 0",
            ));
        }
        let mut experts = Vec::with_capacity(config.experts);
        for e in 0..config.experts as u64 {
            experts.push(FeedForward::init(graph, hidden, seed.wrapping_add(e + 1))?);
        }
        let gate = Linear::init_no_bias(graph, hidden, config.experts, seed)?;
        Ok(Self {
            experts,
            gate,
            config,
            hidden,
        })
    }

    /// 設定。
    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    /// Expert 一覧。
    pub fn experts(&self) -> &[FeedForward] {
        &self.experts
    }

    /// 学習対象のパラメータ（Expert すべてとゲート）。
    pub fn params(&self) -> Vec<NodeId> {
        let mut p = Vec::new();
        for e in &self.experts {
            p.extend(e.params());
        }
        p.extend(self.gate.params());
        p
    }

    /// ゲートの logits `[tokens, experts]`。
    pub fn logits(&self, graph: &mut Graph, be: &impl Backend, x: NodeId) -> Result<NodeId> {
        self.gate.forward(graph, be, x)
    }

    /// dispatch/combine 版の forward。選ばれたトークンだけを各 Expert に渡す。
    ///
    /// [`Self::forward`] と同じ結果を返すが、Expert ごとに `gather_rows` で
    /// トークンを集め、`scatter_add_rows` で元の位置へ戻す。計算量は
    /// 「Expert 数 × 全トークン」ではなく「Expert 数 × 割り当てトークン数」になる。
    pub fn forward_dispatched(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
    ) -> Result<(NodeId, Routing, NodeId)> {
        let dims = graph.value(x)?.shape().dims().to_vec();
        if dims.len() != 2 || dims[1] != self.hidden {
            return Err(Error::shape(format!(
                "moe: expected [tokens, {}], got {dims:?}",
                self.hidden
            )));
        }
        let tokens = dims[0];
        let logits = self.logits(graph, be, x)?;
        let routing = route(&graph.value(logits)?.to_vec(), tokens, &self.config)?;

        let zero = graph.leaf(
            Tensor::from_vec(
                Shape::new(vec![tokens, self.hidden])?,
                vec![0.0; tokens * self.hidden],
            )?,
            false,
        );
        let mut out = zero;
        for (e, expert) in self.experts.iter().enumerate() {
            let mut ids: Vec<u32> = Vec::new();
            let mut weights: Vec<f32> = Vec::new();
            for (t, scores) in routing.assignments.iter().enumerate() {
                if let Some(score) = scores.iter().find(|s| s.expert == e) {
                    ids.push(t as u32);
                    weights.extend(vec![score.weight; self.hidden]);
                }
            }
            if ids.is_empty() {
                continue;
            }
            let rows = graph.gather_rows(be, x, &ids)?;
            let y = expert.forward(graph, be, rows)?;
            let w = graph.leaf(
                Tensor::from_vec(Shape::new(vec![ids.len(), self.hidden])?, weights)?,
                false,
            );
            let scaled = graph.mul(be, y, w)?;
            out = graph.scatter_add_rows(be, out, &ids, scaled)?;
        }
        Ok((out, routing, logits))
    }

    /// パラメータを名前付きテンソルとして取り出す（Expert の転送用）。
    ///
    /// 名前は `gate.weight`、`gate.bias`、`expert.{e}.up.weight` などの形。
    pub fn export_params(&self, graph: &Graph) -> Result<Vec<(String, Tensor)>> {
        let mut out = Vec::new();
        for (e, expert) in self.experts.iter().enumerate() {
            push_linear(&mut out, graph, &format!("expert.{e}.up"), expert.up())?;
            push_linear(&mut out, graph, &format!("expert.{e}.down"), expert.down())?;
        }
        push_linear(&mut out, graph, "gate", &self.gate)?;
        Ok(out)
    }

    /// [`Self::export_params`] の逆。名前と形が一致するパラメータだけを書き換える。
    pub fn import_params(&self, graph: &mut Graph, params: &[(String, Tensor)]) -> Result<()> {
        for (name, tensor) in params {
            let node = self.node_for(name)?;
            let current = graph.value(node)?.shape().dims().to_vec();
            if current != tensor.shape().dims() {
                return Err(Error::shape(format!(
                    "moe: {name} has shape {current:?}, got {:?}",
                    tensor.shape().dims()
                )));
            }
            graph.set_value(node, tensor.clone())?;
        }
        Ok(())
    }

    fn node_for(&self, name: &str) -> Result<NodeId> {
        let parts: Vec<&str> = name.split('.').collect();
        let linear = match parts.as_slice() {
            ["gate", _] => &self.gate,
            ["expert", e, role, _] => {
                let index: usize = e.parse().map_err(|_| {
                    Error::invalid_argument(format!("moe: bad expert index in {name}"))
                })?;
                let expert = self.experts.get(index).ok_or_else(|| {
                    Error::invalid_argument(format!("moe: unknown expert in {name}"))
                })?;
                match *role {
                    "up" => expert.up(),
                    "down" => expert.down(),
                    _ => {
                        return Err(Error::invalid_argument(format!(
                            "moe: unknown projection in {name}"
                        )))
                    }
                }
            }
            _ => {
                return Err(Error::invalid_argument(format!(
                    "moe: unknown parameter {name}"
                )))
            }
        };
        match parts.last() {
            Some(&"weight") => Ok(linear.weight()),
            Some(&"bias") => linear
                .bias()
                .ok_or_else(|| Error::invalid_argument(format!("moe: {name} has no bias"))),
            _ => Err(Error::invalid_argument(format!(
                "moe: unknown parameter {name}"
            ))),
        }
    }

    /// ゲート学習用の負荷分散補助損失。
    ///
    /// `logits` は [`Self::logits`] か [`Self::forward`] の戻り値。タスク損失に
    /// 重みを掛けて足すと、Expert の偏りを抑えながらゲートを学習できる。
    pub fn aux_loss(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        logits: NodeId,
        routing: &Routing,
    ) -> Result<NodeId> {
        crate::load_balance_loss(graph, be, logits, routing)
    }

    /// `x[tokens, hidden]` → `[tokens, hidden]`。
    ///
    /// 戻り値は（出力, ルーティング, logits）。logits は補助損失に使う。
    pub fn forward(
        &self,
        graph: &mut Graph,
        be: &impl Backend,
        x: NodeId,
    ) -> Result<(NodeId, Routing, NodeId)> {
        let dims = graph.value(x)?.shape().dims().to_vec();
        if dims.len() != 2 || dims[1] != self.hidden {
            return Err(Error::shape(format!(
                "moe: expected [tokens, {}], got {dims:?}",
                self.hidden
            )));
        }
        let tokens = dims[0];
        let logits = self.logits(graph, be, x)?;
        let routing = route(&graph.value(logits)?.to_vec(), tokens, &self.config)?;

        // Expert ごとの定数重み `[tokens, hidden]`。
        let mut weights = vec![vec![0.0f32; tokens * self.hidden]; self.config.experts];
        for (t, scores) in routing.assignments.iter().enumerate() {
            for score in scores {
                let row = &mut weights[score.expert][t * self.hidden..(t + 1) * self.hidden];
                row.fill(score.weight);
            }
        }

        let mut out: Option<NodeId> = None;
        for (e, expert) in self.experts.iter().enumerate() {
            if routing.load[e] == 0 {
                continue;
            }
            let y = expert.forward(graph, be, x)?;
            let w = graph.leaf(
                Tensor::from_vec(Shape::new(vec![tokens, self.hidden])?, weights[e].clone())?,
                false,
            );
            let scaled = graph.mul(be, y, w)?;
            out = Some(match out {
                None => scaled,
                Some(prev) => graph.add(be, prev, scaled)?,
            });
        }
        let out = out.ok_or_else(|| Error::invalid_argument("moe: no experts selected"))?;
        Ok((out, routing, logits))
    }
}

fn push_linear(
    out: &mut Vec<(String, Tensor)>,
    graph: &Graph,
    prefix: &str,
    linear: &Linear,
) -> Result<()> {
    out.push((
        format!("{prefix}.weight"),
        graph.value(linear.weight())?.clone(),
    ));
    if let Some(b) = linear.bias() {
        out.push((format!("{prefix}.bias"), graph.value(b)?.clone()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexyra_backend_cpu::CpuBackend;
    use nexyra_optimizer::{Optimizer, Sgd};

    fn tensor(dims: &[usize], data: Vec<f32>) -> Tensor {
        Tensor::from_vec(Shape::new(dims.to_vec()).unwrap(), data).unwrap()
    }

    #[test]
    fn top1_matches_selected_expert() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let config = RouterConfig::new(2, 1).unwrap();
        let moe = Moe::init(&mut graph, 8, config, 5).unwrap();
        let x = graph.leaf(
            tensor(&[3, 8], (0..24).map(|i| (i as f32) * 0.1 - 1.0).collect()),
            false,
        );
        let (out, routing, _logits) = moe.forward(&mut graph, &be, x).unwrap();
        assert_eq!(graph.value(out).unwrap().shape().dims(), &[3, 8]);

        // 各トークンは選ばれた Expert の出力そのもの（top-1 なので重み 1）。
        for (t, scores) in routing.assignments.iter().enumerate() {
            assert_eq!(scores.len(), 1);
            let expected = moe.experts()[scores[0].expert]
                .forward(&mut graph, &be, x)
                .unwrap();
            let got = graph.value(out).unwrap().to_vec();
            let want = graph.value(expected).unwrap().to_vec();
            for h in 0..8 {
                assert!((got[t * 8 + h] - want[t * 8 + h]).abs() < 1e-6);
            }
        }
        // FeedForward は up/down それぞれ重み + バイアスで 4 本。
        assert_eq!(moe.params().len(), 2 * 4 + 1);
    }

    #[test]
    fn top2_is_weighted_sum() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let config = RouterConfig::new(3, 2).unwrap();
        let moe = Moe::init(&mut graph, 4, config, 9).unwrap();
        let x = graph.leaf(
            tensor(&[2, 4], (0..8).map(|i| (i as f32) * 0.2 - 0.7).collect()),
            false,
        );
        let (out, routing, _) = moe.forward(&mut graph, &be, x).unwrap();
        let got = graph.value(out).unwrap().to_vec();
        let mut want = [0.0f32; 8];
        for (t, scores) in routing.assignments.iter().enumerate() {
            for score in scores {
                let y = moe.experts()[score.expert]
                    .forward(&mut graph, &be, x)
                    .unwrap();
                let yv = graph.value(y).unwrap().to_vec();
                for h in 0..4 {
                    want[t * 4 + h] += score.weight * yv[t * 4 + h];
                }
            }
        }
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn backward_reaches_experts() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let moe = Moe::init(&mut graph, 4, RouterConfig::new(2, 2).unwrap(), 3).unwrap();
        let x = graph.leaf(
            tensor(&[2, 4], vec![0.1, -0.2, 0.3, -0.4, 0.5, 0.6, -0.7, 0.8]),
            false,
        );
        let (out, _, _) = moe.forward(&mut graph, &be, x).unwrap();
        graph.backward(&be, out).unwrap();
        let mut seen = 0;
        for p in moe.params() {
            if let Some(g) = graph.grad(p) {
                assert!(g.to_vec().iter().all(|v| v.is_finite()));
                seen += 1;
            }
        }
        assert!(seen > 0);
    }

    #[test]
    fn dispatched_matches_dense() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let moe = Moe::init(&mut graph, 8, RouterConfig::new(3, 2).unwrap(), 11).unwrap();
        let x = graph.leaf(
            tensor(&[4, 8], (0..32).map(|i| (i as f32) * 0.05 - 0.8).collect()),
            false,
        );
        let (dense, _, _) = moe.forward(&mut graph, &be, x).unwrap();
        let (dispatched, routing, _) = moe.forward_dispatched(&mut graph, &be, x).unwrap();
        assert_eq!(routing.tokens, 4);
        let a = graph.value(dense).unwrap().to_vec();
        let b = graph.value(dispatched).unwrap().to_vec();
        for (p, q) in a.iter().zip(b.iter()) {
            assert!((p - q).abs() < 1e-6, "{p} vs {q}");
        }

        graph.backward(&be, dispatched).unwrap();
        for p in moe.params() {
            if let Some(g) = graph.grad(p) {
                assert!(g.to_vec().iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn aux_loss_trains_gate() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let moe = Moe::init(&mut graph, 8, RouterConfig::new(3, 2).unwrap(), 4).unwrap();
        let x = graph.leaf(
            tensor(&[3, 8], (0..24).map(|i| (i as f32) * 0.1 - 0.9).collect()),
            false,
        );
        let (_, routing, logits) = moe.forward(&mut graph, &be, x).unwrap();
        let aux = moe.aux_loss(&mut graph, &be, logits, &routing).unwrap();
        let v = graph.value(aux).unwrap().to_vec()[0];
        assert!(v.is_finite() && v > 0.0, "{v}");
        graph.backward(&be, aux).unwrap();
        // ゲートの重みは params の最後。
        let gate = *moe.params().last().unwrap();
        let grad = graph.grad(gate).expect("gate grad");
        assert!(grad.to_vec().iter().all(|g| g.is_finite()));

        // routing と合わない logits は拒否。
        assert!(moe.aux_loss(&mut graph, &be, x, &routing).is_err());
    }

    #[test]
    fn export_import_moves_parameters() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let config = RouterConfig::new(2, 1).unwrap();
        let a = Moe::init(&mut graph, 4, config.clone(), 1).unwrap();
        let b = Moe::init(&mut graph, 4, config, 2).unwrap();
        let x = graph.leaf(
            tensor(&[2, 4], vec![0.1, -0.2, 0.3, -0.4, 0.5, 0.6, -0.7, 0.8]),
            false,
        );
        let (out_a, _, _) = a.forward(&mut graph, &be, x).unwrap();
        let (out_b, _, _) = b.forward(&mut graph, &be, x).unwrap();
        let va = graph.value(out_a).unwrap().to_vec();
        let vb = graph.value(out_b).unwrap().to_vec();
        assert_ne!(va, vb);

        let params = a.export_params(&graph).unwrap();
        assert!(!params.is_empty());
        b.import_params(&mut graph, &params).unwrap();
        let (out_b2, _, _) = b.forward(&mut graph, &be, x).unwrap();
        let vb2 = graph.value(out_b2).unwrap().to_vec();
        for (p, q) in va.iter().zip(vb2.iter()) {
            assert!((p - q).abs() < 1e-6, "{p} vs {q}");
        }

        let bad = vec![("bogus.weight".to_string(), tensor(&[1], vec![0.0]))];
        assert!(b.import_params(&mut graph, &bad).is_err());
    }

    #[test]
    fn rejects_bad_inputs() {
        let mut graph = Graph::new();
        assert!(Moe::init(&mut graph, 0, RouterConfig::new(2, 1).unwrap(), 1).is_err());
        let moe = Moe::init(&mut graph, 4, RouterConfig::new(2, 1).unwrap(), 1).unwrap();
        let be = CpuBackend::new();
        let wrong = graph.leaf(tensor(&[2, 3], vec![0.0; 6]), false);
        assert!(moe.forward(&mut graph, &be, wrong).is_err());
        let rank1 = graph.leaf(tensor(&[4], vec![0.0; 4]), false);
        assert!(moe.forward(&mut graph, &be, rank1).is_err());
    }

    #[test]
    fn module_training_reduces_loss() {
        let be = CpuBackend::new();
        let mut graph = Graph::new();
        let config = RouterConfig::new(4, 2).unwrap();
        let moe = Moe::init(&mut graph, 8, config, 7).unwrap();
        let params = moe.params();

        // 入力を線形変換した目標。Expert + gate を数ステップ学習して損失が下がることを見る。
        let input: Vec<f32> = (0..16 * 8)
            .map(|i| ((i * 37 % 17) as f32) * 0.1 - 0.8)
            .collect();
        let target: Vec<f32> = input.iter().map(|v| v * 0.5 + 0.1).collect();
        let x = graph.leaf(tensor(&[16, 8], input), false);
        let y = graph.leaf(tensor(&[16, 8], target), false);
        let mut opt = Sgd::with_momentum(0.05, 0.9).unwrap();

        let mut first = 0.0f32;
        let mut last = 0.0f32;
        for step in 0..80 {
            let (out, routing, logits) = moe.forward_dispatched(&mut graph, &be, x).unwrap();
            let mse = graph.mse_loss(&be, out, y).unwrap();
            let aux = moe.aux_loss(&mut graph, &be, logits, &routing).unwrap();
            let aux = graph.scale(&be, aux, 0.01).unwrap();
            let loss = graph.add(&be, mse, aux).unwrap();
            let value = graph.value(loss).unwrap().to_vec()[0];
            assert!(value.is_finite(), "step {step}: loss {value}");
            if step == 0 {
                first = value;
            }
            last = value;

            graph.zero_grad();
            graph.backward(&be, loss).unwrap();
            opt.step(&mut graph, &params).unwrap();
        }
        assert!(
            last < first * 0.6,
            "loss did not decrease enough: {first} -> {last}"
        );
    }
}
