//! # nexyra-graph
//!
//! 動的計算グラフと実行計画。
//!
//! グラフ本体（ノードのアリーナ）は `nexyra-autograd` の [`Graph`] が持つ。
//! このクレートはそこから「どの順に評価するか」を表す [`ExecutionPlan`] を作る
//! 最小の層で、Phase 2 では依存順の `NodeId` 列だけを扱う。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub use nexyra_autograd::{Graph, NodeId};
use nexyra_core::Result;

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-graph";

/// `root` を計算するために必要なノードの実行順序。
///
/// forward は入力が先・`root` が最後。backward はその逆順。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    root: NodeId,
    order: Vec<NodeId>,
}

impl ExecutionPlan {
    /// `graph` から `root` までの計画を作る。`root` が範囲外ならエラー。
    ///
    /// `root` から到達できないノードは含まれない。
    pub fn from_graph(graph: &Graph, root: NodeId) -> Result<Self> {
        Ok(Self {
            root,
            order: graph.topo_order(root)?,
        })
    }

    /// 計画の根。
    pub fn root(&self) -> NodeId {
        self.root
    }

    /// forward の評価順（依存先が先）。
    pub fn forward_order(&self) -> &[NodeId] {
        &self.order
    }

    /// backward の評価順（`root` が先）。
    pub fn backward_order(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.order.iter().rev().copied()
    }

    /// 計画に含まれるノード数。
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// ノードが無いか（`root` を含むため通常 `false`）。
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// `id` が計画に含まれるか。
    pub fn contains(&self, id: NodeId) -> bool {
        self.order.binary_search(&id).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use nexyra_backend_cpu::CpuBackend;
    use nexyra_core::Error;
    use nexyra_tensor::{Shape, Tensor};

    use super::*;

    fn scalar(v: f32) -> Tensor {
        Tensor::from_vec(Shape::new(Vec::new()).unwrap(), vec![v]).unwrap()
    }

    #[test]
    fn plan_orders_dependencies_first_and_skips_unreachable() {
        let be = CpuBackend::new();
        let mut g = Graph::new();
        let a = g.leaf(scalar(1.0), true);
        let b = g.leaf(scalar(2.0), true);
        let unused = g.leaf(scalar(3.0), true);
        let c = g.add(&be, a, b).unwrap();
        let d = g.mul(&be, c, a).unwrap();

        let plan = ExecutionPlan::from_graph(&g, d).unwrap();
        assert_eq!(plan.root(), d);
        assert_eq!(plan.forward_order(), &[a, b, c, d]);
        assert_eq!(plan.backward_order().collect::<Vec<_>>(), vec![d, c, b, a]);
        assert_eq!(plan.len(), 4);
        assert!(!plan.is_empty());
        assert!(plan.contains(c));
        assert!(!plan.contains(unused));
        // 依存順: 各ノードの入力はそれより前に現れる
        for (pos, &id) in plan.forward_order().iter().enumerate() {
            for input in g.get(id).unwrap().inputs() {
                assert!(plan.forward_order()[..pos].contains(input));
            }
        }
    }

    #[test]
    fn plan_for_out_of_range_root_fails() {
        let g = Graph::new();
        let other = {
            let mut g2 = Graph::new();
            g2.leaf(scalar(0.0), false)
        };
        assert!(matches!(
            ExecutionPlan::from_graph(&g, other),
            Err(Error::IndexOutOfBounds { .. })
        ));
    }
}
