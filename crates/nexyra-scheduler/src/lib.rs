//! # nexyra-scheduler
//!
//! ニューラルモジュールをノードへ配置するスケジューラ。
//!
//! ネットワークや実行は扱わない。ノードの残りメモリと GPU 名から、
//! 決定的な貪欲法で [`Placement`] を作る。トポロジー（遅延・帯域）を考慮した
//! 最適化は今後の課題で、現在は「アフィニティ → 残りメモリ → ID」の順で選ぶ。
//!
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;

use nexyra_core::{Error, Result};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-scheduler";

/// ノード識別子（0 は無効）。
pub type NodeId = u64;

/// 配置したいモジュール 1 つ分の要求。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleDemand {
    /// モジュール名（空でなく、重複しないこと）。
    pub name: String,
    /// レプリカ 1 つあたりの必要メモリ（バイト）。
    pub memory_bytes: u64,
    /// 必要なレプリカ数（1 以上）。
    pub replicas: u16,
    /// 希望する GPU 名（一致するノードを優先する。必須ではない）。
    pub affinity: Option<String>,
}

/// 配置先ノードの利用可能資源。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeCapacity {
    /// ノード ID。
    pub id: NodeId,
    /// 残りメモリ（バイト）。
    pub memory_bytes: u64,
    /// GPU 名。
    pub gpu: Option<String>,
}

/// モジュール名 → 配置先ノード ID の並び。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Placement {
    assignments: BTreeMap<String, Vec<NodeId>>,
}

impl Placement {
    /// モジュールの配置先。
    pub fn nodes(&self, module: &str) -> Option<&[NodeId]> {
        self.assignments.get(module).map(Vec::as_slice)
    }

    /// モジュール名の昇順で (名前, 配置先) を返す。
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[NodeId])> + '_ {
        self.assignments
            .iter()
            .map(|(name, nodes)| (name.as_str(), nodes.as_slice()))
    }

    /// 配置されたモジュール数。
    pub fn len(&self) -> usize {
        self.assignments.len()
    }

    /// モジュールが無いか。
    pub fn is_empty(&self) -> bool {
        self.assignments.is_empty()
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_argument(format!("scheduler: {}", message.into()))
}

/// ノード間の遅延（ミリ秒）。未登録の組は既定値を使う。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatencyTable {
    default_ms: u32,
    entries: BTreeMap<(NodeId, NodeId), u32>,
}

impl LatencyTable {
    /// 未登録の組に使う既定の遅延で作る。
    pub fn new(default_ms: u32) -> Self {
        Self {
            default_ms,
            entries: BTreeMap::new(),
        }
    }

    /// `a` と `b` の遅延を登録する（対称）。
    pub fn set(&mut self, a: NodeId, b: NodeId, ms: u32) {
        self.entries.insert((a.min(b), a.max(b)), ms);
    }

    /// `a` と `b` の遅延。未登録なら既定値。
    pub fn get(&self, a: NodeId, b: NodeId) -> u32 {
        if a == b {
            return 0;
        }
        self.entries
            .get(&(a.min(b), a.max(b)))
            .copied()
            .unwrap_or(self.default_ms)
    }
}

/// モジュールをノードへ配置する。
///
/// - メモリ要求の大きいモジュールから順に、レプリカを別ノードへ置く。
/// - 候補は「アフィニティ一致 → 残りメモリが多い → ID が小さい」の順。
/// - 同じモジュールのレプリカは同じノードに置かない。
/// - 置けない場合は `Error::Unsupported`（部分的な配置は返さない）。
///
/// 貪欲法のため、配置可能でも失敗する組み合わせはあり得る。
pub fn plan(modules: &[ModuleDemand], nodes: &[NodeCapacity]) -> Result<Placement> {
    plan_inner(modules, nodes, None)
}

/// 遅延を考慮した配置。レプリカは、同じモジュールの既存レプリカに近いノードを優先する。
///
/// それ以外の規則は [`plan`] と同じ。最初のレプリカは近さの項が 0 なので、
/// アフィニティ → 残りメモリ → ID で選ぶ。
pub fn plan_with_latency(
    modules: &[ModuleDemand],
    nodes: &[NodeCapacity],
    latencies: &LatencyTable,
) -> Result<Placement> {
    plan_inner(modules, nodes, Some(latencies))
}

fn plan_inner(
    modules: &[ModuleDemand],
    nodes: &[NodeCapacity],
    latencies: Option<&LatencyTable>,
) -> Result<Placement> {
    let mut remaining: BTreeMap<NodeId, (u64, Option<String>)> = BTreeMap::new();
    for node in nodes {
        if node.id == 0 {
            return Err(invalid("node id 0 is reserved"));
        }
        if remaining
            .insert(node.id, (node.memory_bytes, node.gpu.clone()))
            .is_some()
        {
            return Err(invalid(format!("duplicate node {}", node.id)));
        }
    }
    for module in modules {
        if module.name.is_empty() {
            return Err(invalid("module name must not be empty"));
        }
        if module.replicas == 0 {
            return Err(invalid(format!(
                "module {}: replicas must be greater than 0",
                module.name
            )));
        }
    }
    let mut seen = BTreeMap::new();
    for module in modules {
        if seen.insert(module.name.clone(), ()).is_some() {
            return Err(invalid(format!("duplicate module {}", module.name)));
        }
    }

    let mut order: Vec<&ModuleDemand> = modules.iter().collect();
    order.sort_by(|a, b| {
        b.memory_bytes
            .cmp(&a.memory_bytes)
            .then_with(|| a.name.cmp(&b.name))
    });

    let mut assignments: BTreeMap<String, Vec<NodeId>> = BTreeMap::new();
    for module in order {
        if usize::from(module.replicas) > remaining.len() {
            return Err(Error::Unsupported(
                "scheduler: not enough nodes for replicas",
            ));
        }
        let mut placed = Vec::with_capacity(usize::from(module.replicas));
        for _ in 0..module.replicas {
            let mut candidates: Vec<NodeId> = remaining
                .keys()
                .copied()
                .filter(|id| !placed.contains(id))
                .collect();
            let near = |id: &NodeId| -> u32 {
                match latencies {
                    Some(t) => placed.iter().map(|p| t.get(*p, *id)).sum(),
                    None => 0,
                }
            };
            candidates.sort_by(|a, b| {
                let (am, ag) = &remaining[a];
                let (bm, bg) = &remaining[b];
                let a_match =
                    module.affinity.is_some() && module.affinity.as_deref() == ag.as_deref();
                let b_match =
                    module.affinity.is_some() && module.affinity.as_deref() == bg.as_deref();
                b_match
                    .cmp(&a_match)
                    .then_with(|| near(a).cmp(&near(b)))
                    .then_with(|| bm.cmp(am))
                    .then_with(|| a.cmp(b))
            });
            let id = candidates
                .into_iter()
                .find(|id| remaining[id].0 >= module.memory_bytes)
                .ok_or(Error::Unsupported(
                    "scheduler: insufficient memory for module",
                ))?;
            if let Some(entry) = remaining.get_mut(&id) {
                entry.0 -= module.memory_bytes;
            }
            placed.push(id);
        }
        assignments.insert(module.name.clone(), placed);
    }
    Ok(Placement { assignments })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(name: &str, memory: u64, replicas: u16) -> ModuleDemand {
        ModuleDemand {
            name: name.into(),
            memory_bytes: memory,
            replicas,
            affinity: None,
        }
    }

    fn node(id: NodeId, memory: u64, gpu: Option<&str>) -> NodeCapacity {
        NodeCapacity {
            id,
            memory_bytes: memory,
            gpu: gpu.map(str::to_string),
        }
    }

    #[test]
    fn places_large_modules_first_and_respects_capacity() {
        let modules = vec![module("ffn", 70, 1), module("attn", 30, 1)];
        let nodes = vec![node(1, 100, None), node(2, 50, None)];
        let p = plan(&modules, &nodes).unwrap();
        assert_eq!(p.nodes("ffn"), Some(&[1][..]));
        assert_eq!(p.nodes("attn"), Some(&[2][..]));
        assert_eq!(p.len(), 2);
        assert_eq!(p.iter().count(), 2);
        // 2 回呼んでも同じ。
        assert_eq!(plan(&modules, &nodes).unwrap(), p);
    }

    #[test]
    fn replicas_use_distinct_nodes_and_prefer_affinity() {
        let mut m = module("expert", 20, 2);
        m.affinity = Some("Arc".into());
        let nodes = vec![
            node(1, 100, Some("Arc")),
            node(2, 100, Some("Arc")),
            node(3, 100, None),
        ];
        let p = plan(&[m], &nodes).unwrap();
        let placed = p.nodes("expert").unwrap();
        assert_eq!(placed.len(), 2);
        assert_ne!(placed[0], placed[1]);
        assert_eq!(placed, &[1, 2]);
    }

    #[test]
    fn insufficient_capacity_or_nodes_is_error() {
        let modules = vec![module("a", 80, 1), module("b", 30, 1)];
        let nodes = vec![node(1, 100, None)];
        assert!(matches!(plan(&modules, &nodes), Err(Error::Unsupported(_))));

        let modules = vec![module("a", 1, 3)];
        assert!(matches!(
            plan(&modules, &[node(1, 10, None), node(2, 10, None)]),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn validation() {
        let nodes = vec![node(1, 10, None)];
        assert!(plan(&[module("", 1, 1)], &nodes).is_err());
        assert!(plan(&[module("a", 1, 0)], &nodes).is_err());
        assert!(plan(&[module("a", 1, 1), module("a", 1, 1)], &nodes).is_err());
        assert!(plan(&[], &[]).unwrap().is_empty());
        assert!(plan(&[], &[node(0, 1, None)]).is_err());
        assert!(plan(&[], &[node(1, 1, None), node(1, 1, None)]).is_err());
    }
}

#[cfg(test)]
mod latency_tests {
    use super::*;

    fn node(id: NodeId, memory: u64) -> NodeCapacity {
        NodeCapacity {
            id,
            memory_bytes: memory,
            gpu: None,
        }
    }

    fn module(name: &str, memory: u64, replicas: u16) -> ModuleDemand {
        ModuleDemand {
            name: name.into(),
            memory_bytes: memory,
            replicas,
            affinity: None,
        }
    }

    #[test]
    fn latency_table_is_symmetric_and_defaulted() {
        let mut t = LatencyTable::new(50);
        t.set(3, 1, 7);
        assert_eq!(t.get(1, 3), 7);
        assert_eq!(t.get(3, 1), 7);
        assert_eq!(t.get(1, 2), 50);
        assert_eq!(t.get(2, 2), 0);
    }

    #[test]
    fn second_replica_prefers_low_latency_node() {
        let nodes = [node(1, 100), node(2, 200), node(3, 300)];
        let modules = [module("m", 50, 2)];
        let mut t = LatencyTable::new(100);
        t.set(3, 1, 1);
        t.set(2, 3, 90);
        let placement = plan_with_latency(&modules, &nodes, &t).unwrap();
        // 1 つ目は残りメモリ最大の 3。2 つ目は 3 に近い 2 より 1 を選ぶ。
        assert_eq!(placement.nodes("m").unwrap(), &[3, 1]);
    }

    #[test]
    fn without_latency_matches_plan() {
        let nodes = [node(1, 100), node(2, 200), node(3, 300)];
        let modules = [module("m", 50, 3)];
        let a = plan(&modules, &nodes).unwrap();
        let b = plan_with_latency(&modules, &nodes, &LatencyTable::new(1)).unwrap();
        assert_eq!(a, b);
    }
}
