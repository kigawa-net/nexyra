//! # nexyra-scheduler
//!
//! ニューラルモジュールをノードへ配置するスケジューラ。
//!
//! ネットワークや実行は扱わない。ノードの残りメモリ・GPU 名・遅延から、
//! 決定的な貪欲法で [`Placement`] を作る。`plan_with_latency` はレプリカを近いノードへ置き、
//! [`plan_devices`] はノード内の GPU / CPU へメモリに応じて割り当てる。
//! 帯域を考慮した最適化は今後の課題。
//!
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};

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

/// ノードに付いている GPU 1 枚。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDevice {
    /// ノード内で一意な GPU ID（0 は無効）。増減しても他の GPU の ID は変わらない。
    pub id: u64,
    /// GPU 名（1..=64 バイト）。
    pub name: String,
    /// 利用可能な VRAM（バイト）。0 は不正。
    pub memory_bytes: u64,
}

/// モジュールを載せるデバイスの種類。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceKind {
    /// GPU（VRAM を使う）。値は安定した GPU ID。
    Gpu(u64),
    /// CPU（ホストメモリを使う）。
    Cpu,
}

/// ノード内のデバイスごとの利用可能メモリ。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCapacity {
    /// ノード ID。
    pub node: NodeId,
    /// ノードに付いている GPU。0 枚でもよい。
    pub gpus: Vec<GpuDevice>,
    /// CPU の空きホストメモリ（バイト）。
    pub cpu_memory_bytes: u64,
}

/// モジュールの配置先デバイス。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceAssignment {
    /// ノード ID。
    pub node: NodeId,
    /// デバイスの種類。
    pub device: DeviceKind,
}

/// モジュール名 → 配置先デバイスの並び。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DevicePlacement {
    assignments: BTreeMap<String, Vec<DeviceAssignment>>,
}

impl DevicePlacement {
    /// モジュールの配置先デバイス。
    pub fn devices(&self, module: &str) -> Option<&[DeviceAssignment]> {
        self.assignments.get(module).map(Vec::as_slice)
    }

    /// モジュール名の昇順で (名前, 配置先) を返す。
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[DeviceAssignment])> + '_ {
        self.assignments
            .iter()
            .map(|(name, devices)| (name.as_str(), devices.as_slice()))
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

/// モジュールをノード内の GPU / CPU へ配置する。
///
/// 小さい GPU でも使えるように、次の規則で決める。
///
/// - メモリ要求の大きいモジュールから順に置く。
/// - GPU に収まるなら GPU、収まらなければ同じノードの CPU へ置く。
/// - GPU は「収まる中で最も小さい空き」を選び、大きい GPU を温存する。
/// - 同じモジュールのレプリカは別ノードに置く（[`plan`] と同じ）。
/// - `affinity` は優先度で、必須ではない。GPU 名と一致する GPU を優先する。
/// - どのデバイスにも収まらない場合は `Error::Unsupported`。
///
/// `memory_bytes` は GPU では VRAM、CPU ではホストメモリとして扱う。
/// 量子化や分割は呼び出し側で行い、ここでは与えられた要求だけを見る。
pub fn plan_devices(modules: &[ModuleDemand], nodes: &[DeviceCapacity]) -> Result<DevicePlacement> {
    validate_modules(modules)?;
    validate_device_nodes(nodes)?;

    let mut remaining: BTreeMap<NodeId, NodeState> = nodes
        .iter()
        .map(|n| {
            (
                n.node,
                NodeState {
                    gpus: n
                        .gpus
                        .iter()
                        .map(|gpu| GpuState {
                            id: gpu.id,
                            name: gpu.name.clone(),
                            free: gpu.memory_bytes,
                        })
                        .collect(),
                    cpu_free: n.cpu_memory_bytes,
                },
            )
        })
        .collect();

    let mut order: Vec<&ModuleDemand> = modules.iter().collect();
    order.sort_by(|a, b| {
        b.memory_bytes
            .cmp(&a.memory_bytes)
            .then_with(|| a.name.cmp(&b.name))
    });

    let mut assignments: BTreeMap<String, Vec<DeviceAssignment>> = BTreeMap::new();
    for module in order {
        if usize::from(module.replicas) > remaining.len() {
            return Err(Error::Unsupported(
                "scheduler: not enough nodes for replicas",
            ));
        }
        let mut placed: Vec<DeviceAssignment> = Vec::with_capacity(usize::from(module.replicas));
        for _ in 0..module.replicas {
            let mut candidates: Vec<Candidate> = Vec::new();
            for (node, state) in &remaining {
                if placed.iter().any(|p| p.node == *node) {
                    continue;
                }
                for (index, gpu) in state.gpus.iter().enumerate() {
                    if gpu.free >= module.memory_bytes {
                        candidates.push(Candidate {
                            assignment: DeviceAssignment {
                                node: *node,
                                device: DeviceKind::Gpu(gpu.id),
                            },
                            affinity_match: module.affinity.as_deref() == Some(gpu.name.as_str()),
                            free: gpu.free,
                            gpu_index: Some(index),
                        });
                    }
                }
                if state.cpu_free >= module.memory_bytes {
                    candidates.push(Candidate {
                        assignment: DeviceAssignment {
                            node: *node,
                            device: DeviceKind::Cpu,
                        },
                        affinity_match: false,
                        free: state.cpu_free,
                        gpu_index: None,
                    });
                }
            }
            if candidates.is_empty() {
                return Err(Error::Unsupported(
                    "scheduler: insufficient device memory for module",
                ));
            }
            candidates.sort_by(|a, b| {
                b.affinity_match
                    .cmp(&a.affinity_match)
                    .then_with(|| {
                        b.assignment
                            .device
                            .is_gpu()
                            .cmp(&a.assignment.device.is_gpu())
                    })
                    .then_with(|| a.free.cmp(&b.free))
                    .then_with(|| a.assignment.node.cmp(&b.assignment.node))
                    .then_with(|| a.assignment.device.cmp(&b.assignment.device))
            });
            let chosen = candidates[0].clone();
            if let Some(state) = remaining.get_mut(&chosen.assignment.node) {
                match chosen.gpu_index {
                    Some(index) => state.gpus[index].free -= module.memory_bytes,
                    None => state.cpu_free -= module.memory_bytes,
                }
            }
            placed.push(chosen.assignment);
        }
        assignments.insert(module.name.clone(), placed);
    }
    Ok(DevicePlacement { assignments })
}

#[derive(Debug)]
struct NodeState {
    gpus: Vec<GpuState>,
    cpu_free: u64,
}

#[derive(Debug)]
struct GpuState {
    id: u64,
    name: String,
    free: u64,
}

#[derive(Debug, Clone)]
struct Candidate {
    assignment: DeviceAssignment,
    affinity_match: bool,
    free: u64,
    gpu_index: Option<usize>,
}

impl DeviceKind {
    /// GPU か。
    pub fn is_gpu(self) -> bool {
        matches!(self, DeviceKind::Gpu(_))
    }
}

fn validate_modules(modules: &[ModuleDemand]) -> Result<()> {
    let mut seen = BTreeMap::new();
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
        if seen.insert(module.name.clone(), ()).is_some() {
            return Err(invalid(format!("duplicate module {}", module.name)));
        }
    }
    Ok(())
}

fn validate_device_nodes(nodes: &[DeviceCapacity]) -> Result<()> {
    let mut seen = BTreeSet::new();
    for node in nodes {
        if node.node == 0 {
            return Err(invalid("node id 0 is reserved"));
        }
        if !seen.insert(node.node) {
            return Err(invalid(format!("duplicate node {}", node.node)));
        }
        if node.gpus.len() > usize::from(u16::MAX) {
            return Err(invalid("too many gpus on node"));
        }
        let mut gpu_ids = BTreeSet::new();
        for gpu in &node.gpus {
            if gpu.id == 0 {
                return Err(invalid("gpu id 0 is reserved"));
            }
            if !gpu_ids.insert(gpu.id) {
                return Err(invalid(format!("duplicate gpu id {}", gpu.id)));
            }
            if gpu.name.is_empty() || gpu.name.len() > 64 {
                return Err(invalid("gpu name must be 1..=64 bytes"));
            }
            if gpu.memory_bytes == 0 {
                return Err(invalid("gpu memory must be greater than 0"));
            }
        }
    }
    Ok(())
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
    validate_modules(modules)?;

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

#[cfg(test)]
mod device_tests {
    use super::*;

    fn module(name: &str, memory: u64, replicas: u16) -> ModuleDemand {
        ModuleDemand {
            name: name.into(),
            memory_bytes: memory,
            replicas,
            affinity: None,
        }
    }

    fn device_node(node: NodeId, gpus: &[(&str, u64)], cpu_memory: u64) -> DeviceCapacity {
        DeviceCapacity {
            node,
            gpus: gpus
                .iter()
                .enumerate()
                .map(|(index, (name, memory))| GpuDevice {
                    id: index as u64 + 1,
                    name: (*name).into(),
                    memory_bytes: *memory,
                })
                .collect(),
            cpu_memory_bytes: cpu_memory,
        }
    }

    fn assignment(node: NodeId, device: DeviceKind) -> DeviceAssignment {
        DeviceAssignment { node, device }
    }

    #[test]
    fn small_gpu_takes_fitting_module_and_overflows_to_cpu() {
        let nodes = [device_node(1, &[("small", 4)], 16)];
        let modules = [module("a", 3, 1), module("b", 2, 1)];
        let p = plan_devices(&modules, &nodes).unwrap();
        assert_eq!(
            p.devices("a"),
            Some(&[assignment(1, DeviceKind::Gpu(1))][..])
        );
        assert_eq!(p.devices("b"), Some(&[assignment(1, DeviceKind::Cpu)][..]));
        // 2 回呼んでも同じ。
        assert_eq!(plan_devices(&modules, &nodes).unwrap(), p);
    }

    #[test]
    fn prefers_smallest_sufficient_gpu_to_preserve_large_gpu() {
        let nodes = [
            device_node(1, &[("small", 4)], 16),
            device_node(2, &[("large", 24)], 64),
        ];
        let p = plan_devices(&[module("m", 3, 1)], &nodes).unwrap();
        assert_eq!(
            p.devices("m").unwrap(),
            &[assignment(1, DeviceKind::Gpu(1))]
        );
    }

    #[test]
    fn multiple_gpus_on_one_node_are_used_independently() {
        let nodes = [device_node(1, &[("small", 4), ("large", 24)], 0)];
        let modules = [module("a", 3, 1), module("b", 3, 1)];
        let p = plan_devices(&modules, &nodes).unwrap();
        // a は小さい GPU、b は残りの大きい GPU を使う。
        assert_eq!(
            p.devices("a").unwrap(),
            &[assignment(1, DeviceKind::Gpu(1))]
        );
        assert_eq!(
            p.devices("b").unwrap(),
            &[assignment(1, DeviceKind::Gpu(2))]
        );
    }

    #[test]
    fn replicas_use_distinct_nodes() {
        let nodes = [
            device_node(1, &[("a", 4)], 16),
            device_node(2, &[("b", 8)], 32),
        ];
        let p = plan_devices(&[module("m", 3, 2)], &nodes).unwrap();
        let devices = p.devices("m").unwrap();
        assert_eq!(devices.len(), 2);
        assert_ne!(devices[0].node, devices[1].node);
        assert!(devices.iter().all(|d| d.device.is_gpu()));
    }

    #[test]
    fn falls_back_to_cpu_when_gpu_is_too_small() {
        let nodes = [device_node(1, &[("tiny", 2)], 8)];
        let p = plan_devices(&[module("m", 3, 1)], &nodes).unwrap();
        assert_eq!(p.devices("m").unwrap(), &[assignment(1, DeviceKind::Cpu)]);
    }

    #[test]
    fn insufficient_memory_is_error() {
        let nodes = [device_node(1, &[("tiny", 2)], 1)];
        assert!(matches!(
            plan_devices(&[module("m", 3, 1)], &nodes),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn affinity_prefers_named_gpu() {
        let nodes = [
            device_node(1, &[("large", 4)], 16),
            device_node(2, &[("small", 8)], 32),
        ];
        let mut m = module("m", 2, 1);
        m.affinity = Some("small".into());
        let p = plan_devices(&[m], &nodes).unwrap();
        assert_eq!(
            p.devices("m").unwrap(),
            &[assignment(2, DeviceKind::Gpu(1))]
        );
    }

    #[test]
    fn affinity_can_pick_a_second_gpu_on_the_same_node() {
        let nodes = [device_node(1, &[("large", 4), ("small", 8)], 0)];
        let mut m = module("m", 2, 1);
        m.affinity = Some("small".into());
        let p = plan_devices(&[m], &nodes).unwrap();
        assert_eq!(
            p.devices("m").unwrap(),
            &[assignment(1, DeviceKind::Gpu(2))]
        );
    }

    #[test]
    fn device_validation() {
        let nodes = [device_node(1, &[("gpu", 4)], 8)];
        assert!(plan_devices(&[module("", 1, 1)], &nodes).is_err());
        assert!(plan_devices(&[module("a", 1, 0)], &nodes).is_err());
        assert!(plan_devices(&[module("a", 1, 1), module("a", 1, 1)], &nodes).is_err());
        assert!(plan_devices(&[], &[]).unwrap().is_empty());
        assert!(plan_devices(&[], &[device_node(0, &[("gpu", 1)], 1)]).is_err());
        assert!(plan_devices(
            &[],
            &[
                device_node(1, &[("gpu", 1)], 1),
                device_node(1, &[("gpu", 1)], 1)
            ]
        )
        .is_err());
        assert!(plan_devices(&[], &[device_node(1, &[("", 1)], 1)]).is_err());
        assert!(plan_devices(&[], &[device_node(1, &[("gpu", 0)], 1)]).is_err());
        assert!(plan_devices(&[], &[device_node(1, &[], 1)]).is_ok());
        let duplicate_id = DeviceCapacity {
            node: 1,
            gpus: vec![
                GpuDevice {
                    id: 1,
                    name: "a".into(),
                    memory_bytes: 1,
                },
                GpuDevice {
                    id: 1,
                    name: "b".into(),
                    memory_bytes: 1,
                },
            ],
            cpu_memory_bytes: 1,
        };
        assert!(plan_devices(&[], &[duplicate_id]).is_err());
        let zero_id = DeviceCapacity {
            node: 1,
            gpus: vec![GpuDevice {
                id: 0,
                name: "a".into(),
                memory_bytes: 1,
            }],
            cpu_memory_bytes: 1,
        };
        assert!(plan_devices(&[], &[zero_id]).is_err());
    }
}
