//! # nexyra-runtime
//!
//! 分散ランタイムの配置管理。ノードの参加・離脱と、モジュール配置の再計算を扱う。
//!
//! 実際のネットワーク I/O・障害検出のタイマー・チェックポイント復旧は上位/別クレートで、
//! ここでは「現在のメンバーシップと要求から配置を決める」状態管理だけを行う。
//! GPU は実行中に増減できるものとして扱い、増減のたびに [`Runtime::replan_devices`] で
//! 配置を計算し直し、停止・起動が必要な差分を [`DeviceUpdate`] で返す。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;

use nexyra_core::{Error, Result};
use nexyra_mesh::{Membership, NodeInfo};
use nexyra_scheduler::{
    plan, plan_devices, DeviceAssignment, DeviceCapacity, DevicePlacement, GpuDevice, ModuleDemand,
    NodeCapacity, Placement,
};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-runtime";

pub mod async_exec;

pub use async_exec::run_parallel;

/// メンバーシップとモジュール要求から配置を管理するランタイム。
#[derive(Debug)]
pub struct Runtime {
    membership: Membership,
    modules: Vec<ModuleDemand>,
    placement: Option<Placement>,
    devices: BTreeMap<u64, DeviceCapacity>,
    device_placement: Option<DevicePlacement>,
}

/// GPU / CPU の増減後に、実行中の配置へ適用する差分。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum DeviceChange {
    /// 新しく配置する（起動する）モジュールのレプリカ。
    Added {
        /// モジュール名。
        module: String,
        /// 配置先。
        to: DeviceAssignment,
    },
    /// 配置を外す（停止する）モジュールのレプリカ。
    Removed {
        /// モジュール名。
        module: String,
        /// 元の配置先。
        from: DeviceAssignment,
    },
}

impl DeviceChange {
    /// 対象のモジュール名。
    pub fn module(&self) -> &str {
        match self {
            DeviceChange::Added { module, .. } | DeviceChange::Removed { module, .. } => module,
        }
    }

    /// 対象の配置先。
    pub fn assignment(&self) -> DeviceAssignment {
        match self {
            DeviceChange::Added { to, .. } => *to,
            DeviceChange::Removed { from, .. } => *from,
        }
    }

    /// 起動側の差分か。
    pub fn is_added(&self) -> bool {
        matches!(self, DeviceChange::Added { .. })
    }
}

/// デバイス配置の再計算結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceUpdate {
    placement: DevicePlacement,
    changes: Vec<DeviceChange>,
}

impl DeviceUpdate {
    /// 新しい配置。
    pub fn placement(&self) -> &DevicePlacement {
        &self.placement
    }

    /// 旧配置からの差分。モジュール名と配置先の昇順。
    pub fn changes(&self) -> &[DeviceChange] {
        &self.changes
    }

    /// 起動・準備が必要な差分。
    pub fn added(&self) -> impl Iterator<Item = &DeviceChange> + '_ {
        self.changes.iter().filter(|change| change.is_added())
    }

    /// drain・停止が必要な差分。
    pub fn removed(&self) -> impl Iterator<Item = &DeviceChange> + '_ {
        self.changes.iter().filter(|change| !change.is_added())
    }

    /// 配置と差分を取り出す。
    pub fn into_parts(self) -> (DevicePlacement, Vec<DeviceChange>) {
        (self.placement, self.changes)
    }
}

/// デバイス配置の差分を実行へ適用する側。
///
/// [`apply_device_update`] が呼び出し順を決める。実装はモジュールの実体
/// （プロセス、スレッド、モデル）を操作する。
pub trait DeviceExecutor {
    /// 追加先でモジュールを起動できるよう準備する（重みの読み込み、ウォームアップ）。
    fn prepare(&mut self, module: &str, to: DeviceAssignment) -> Result<()>;

    /// 削除元のモジュールを drain する。新規リクエストを止め、処理中を完了させる。
    fn drain(&mut self, module: &str, from: DeviceAssignment) -> Result<()>;

    /// 削除元のモジュールを停止する。
    fn stop(&mut self, module: &str, from: DeviceAssignment) -> Result<()>;

    /// 追加先のモジュールを起動する。
    fn start(&mut self, module: &str, to: DeviceAssignment) -> Result<()>;
}

/// 差分を実行へ適用する。
///
/// 順序は「追加分の prepare → 削除分の drain → 削除分の stop → 追加分の start」。
/// 先に追加分を準備することで、停止から起動までの空白を短くする。prepare が
/// 失敗した場合は何も停止せずにエラーを返す。
pub fn apply_device_update(
    update: &DeviceUpdate,
    executor: &mut impl DeviceExecutor,
) -> Result<()> {
    for change in update.added() {
        executor.prepare(change.module(), change.assignment())?;
    }
    for change in update.removed() {
        executor.drain(change.module(), change.assignment())?;
    }
    for change in update.removed() {
        executor.stop(change.module(), change.assignment())?;
    }
    for change in update.added() {
        executor.start(change.module(), change.assignment())?;
    }
    Ok(())
}

impl Runtime {
    /// メンバーシップを渡して作る。モジュールは [`Runtime::set_modules`] で設定する。
    pub fn new(membership: Membership) -> Self {
        Self {
            membership,
            modules: Vec::new(),
            placement: None,
            devices: BTreeMap::new(),
            device_placement: None,
        }
    }

    /// メンバーシップ。
    pub fn membership(&self) -> &Membership {
        &self.membership
    }

    /// 設定済みのモジュール要求。
    pub fn modules(&self) -> &[ModuleDemand] {
        &self.modules
    }

    /// 直近に成功したノード単位の配置。
    pub fn placement(&self) -> Option<&Placement> {
        self.placement.as_ref()
    }

    /// 直近に成功したデバイス単位の配置。
    pub fn device_placement(&self) -> Option<&DevicePlacement> {
        self.device_placement.as_ref()
    }

    /// ノードのデバイス構成。
    pub fn device(&self, node: u64) -> Option<&DeviceCapacity> {
        self.devices.get(&node)
    }

    /// ノード ID 昇順のデバイス構成。
    pub fn devices(&self) -> impl Iterator<Item = &DeviceCapacity> + '_ {
        self.devices.values()
    }

    /// モジュール要求を置き換える。既存の配置は破棄する。
    pub fn set_modules(&mut self, modules: Vec<ModuleDemand>) {
        self.modules = modules;
        self.placement = None;
        self.device_placement = None;
    }

    /// デバイス構成を置き換える。既存のデバイス配置は破棄する。
    ///
    /// 起動時の構成設定に使う。実行中の増減には [`Runtime::attach_gpu`] /
    /// [`Runtime::detach_gpu`] を使う。
    pub fn set_devices(&mut self, devices: Vec<DeviceCapacity>) {
        self.devices = devices.into_iter().map(|d| (d.node, d)).collect();
        self.device_placement = None;
    }

    /// ノードの参加を記録する。配置は自動では変えない（[`Runtime::replan`] を呼ぶ）。
    ///
    /// `Capabilities::gpus` があれば、それをデバイス台帳の初期構成として登録する。
    /// GPU が無い場合はホストメモリだけを持つ CPU の構成を入れる。再参加で構成が
    /// 変わった場合は、呼び出し側が [`Runtime::replan_devices`] を呼ぶこと。
    pub fn node_join(&mut self, info: NodeInfo) -> Result<()> {
        let id = info.id;
        let memory = info.capabilities.memory_bytes;
        let gpus: Vec<GpuDevice> = info
            .capabilities
            .gpus
            .iter()
            .map(|gpu| GpuDevice {
                id: gpu.id,
                name: gpu.name.clone(),
                memory_bytes: gpu.memory_bytes,
            })
            .collect();
        self.membership.join(info)?;
        match self.devices.get_mut(&id) {
            Some(entry) if gpus.is_empty() => {
                entry.cpu_memory_bytes = memory;
            }
            Some(entry) => {
                entry.gpus = gpus;
                entry.cpu_memory_bytes = memory;
            }
            None => {
                self.devices.insert(
                    id,
                    DeviceCapacity {
                        node: id,
                        gpus,
                        cpu_memory_bytes: memory,
                    },
                );
            }
        }
        Ok(())
    }

    /// ノードの離脱を記録し、離脱した情報を返す。配置は自動では変えない。
    ///
    /// ノードのデバイス構成も台帳から外す。
    pub fn node_leave(&mut self, id: u64) -> Option<NodeInfo> {
        self.devices.remove(&id);
        self.membership.leave(id)
    }

    /// ハートビートを受信したことを記録する。
    pub fn heartbeat(&mut self, id: u64, now_ms: u64) -> Result<()> {
        self.membership.heartbeat(id, now_ms)
    }

    /// 有効なノード（`now_ms` 時点）で配置を計算し直す。
    ///
    /// 失敗した場合は以前の配置を保持し、エラーを返す。
    pub fn replan(&mut self, now_ms: u64) -> Result<Placement> {
        let nodes: Vec<NodeCapacity> = self
            .membership
            .live(now_ms)
            .into_iter()
            .map(|info| NodeCapacity {
                id: info.id,
                memory_bytes: info.capabilities.memory_bytes,
                gpu: info.capabilities.gpu.clone(),
            })
            .collect();
        let placement = plan(&self.modules, &nodes)?;
        self.placement = Some(placement.clone());
        Ok(placement)
    }

    /// 有効なノードの GPU / CPU 構成でデバイス配置を計算し直す。
    ///
    /// 失敗した場合は以前のデバイス配置とデバイス台帳を保持し、エラーを返す。
    /// 成功時は旧配置との差分を [`DeviceUpdate::changes`] で返す。
    pub fn replan_devices(&mut self, now_ms: u64) -> Result<DeviceUpdate> {
        let placement = self.plan_current_devices(now_ms)?;
        Ok(self.commit_devices(self.devices.clone(), placement))
    }

    /// GPU を 1 枚追加して配置し直す。実行中の GPU 増設に使う。
    ///
    /// 追加後の配置が成立しない場合は、台帳も配置も変えずにエラーを返す。
    pub fn attach_gpu(&mut self, node: u64, gpu: GpuDevice, now_ms: u64) -> Result<DeviceUpdate> {
        let mut devices = self.devices.clone();
        let entry = devices
            .get_mut(&node)
            .ok_or_else(|| Error::invalid_argument(format!("runtime: unknown node {node}")))?;
        if entry.gpus.iter().any(|existing| existing.id == gpu.id) {
            return Err(Error::invalid_argument(format!(
                "runtime: duplicate gpu id {} on node {node}",
                gpu.id
            )));
        }
        entry.gpus.push(gpu);
        let placement = self.plan_devices_with(&devices, now_ms)?;
        Ok(self.commit_devices(devices, placement))
    }

    /// GPU を 1 枚取り外して配置し直す。実行中の GPU 減設に使う。
    ///
    /// 取り外し後の配置が成立しない場合は、台帳も配置も変えずにエラーを返す。
    /// 呼び出し側は、代替の容量を先に用意してから取り外す。
    pub fn detach_gpu(&mut self, node: u64, gpu_id: u64, now_ms: u64) -> Result<DeviceUpdate> {
        let mut devices = self.devices.clone();
        let entry = devices
            .get_mut(&node)
            .ok_or_else(|| Error::invalid_argument(format!("runtime: unknown node {node}")))?;
        let before = entry.gpus.len();
        entry.gpus.retain(|gpu| gpu.id != gpu_id);
        if entry.gpus.len() == before {
            return Err(Error::invalid_argument(format!(
                "runtime: unknown gpu id {gpu_id} on node {node}"
            )));
        }
        let placement = self.plan_devices_with(&devices, now_ms)?;
        Ok(self.commit_devices(devices, placement))
    }

    /// ノードの離脱を記録してから配置を計算し直す。
    pub fn handle_leave(&mut self, id: u64, now_ms: u64) -> Result<Placement> {
        self.node_leave(id);
        self.replan(now_ms)
    }

    /// 期限切れのノードを削除してから配置を計算し直す。
    pub fn handle_expired(&mut self, now_ms: u64) -> Result<Placement> {
        self.membership.prune(now_ms);
        self.replan(now_ms)
    }

    /// ノードの離脱を記録してからデバイス配置を計算し直す。
    pub fn handle_device_leave(&mut self, id: u64, now_ms: u64) -> Result<DeviceUpdate> {
        self.node_leave(id);
        self.replan_devices(now_ms)
    }

    /// 期限切れのノードを削除してからデバイス配置を計算し直す。
    pub fn handle_device_expired(&mut self, now_ms: u64) -> Result<DeviceUpdate> {
        for info in self.membership.prune(now_ms) {
            self.devices.remove(&info.id);
        }
        self.replan_devices(now_ms)
    }

    fn plan_current_devices(&self, now_ms: u64) -> Result<DevicePlacement> {
        self.plan_devices_with(&self.devices, now_ms)
    }

    fn plan_devices_with(
        &self,
        devices: &BTreeMap<u64, DeviceCapacity>,
        now_ms: u64,
    ) -> Result<DevicePlacement> {
        let nodes: Vec<DeviceCapacity> = devices
            .values()
            .filter(|device| self.membership.is_live(device.node, now_ms))
            .cloned()
            .collect();
        plan_devices(&self.modules, &nodes)
    }

    fn commit_devices(
        &mut self,
        devices: BTreeMap<u64, DeviceCapacity>,
        placement: DevicePlacement,
    ) -> DeviceUpdate {
        let changes = diff_device_placements(self.device_placement.as_ref(), &placement);
        self.devices = devices;
        self.device_placement = Some(placement.clone());
        DeviceUpdate { placement, changes }
    }
}

fn diff_device_placements(
    old: Option<&DevicePlacement>,
    new: &DevicePlacement,
) -> Vec<DeviceChange> {
    let mut old_counts: BTreeMap<String, BTreeMap<DeviceAssignment, i64>> = BTreeMap::new();
    if let Some(old) = old {
        for (module, devices) in old.iter() {
            let counts = old_counts.entry(module.to_string()).or_default();
            for device in devices {
                *counts.entry(*device).or_default() += 1;
            }
        }
    }

    let mut new_counts: BTreeMap<String, BTreeMap<DeviceAssignment, i64>> = BTreeMap::new();
    for (module, devices) in new.iter() {
        let counts = new_counts.entry(module.to_string()).or_default();
        for device in devices {
            *counts.entry(*device).or_default() += 1;
        }
    }

    let mut changes = Vec::new();
    for (module, counts) in &old_counts {
        for (assignment, count) in counts {
            let next = new_counts
                .get(module)
                .and_then(|counts| counts.get(assignment))
                .copied()
                .unwrap_or(0);
            for _ in 0..(count - next).max(0) {
                changes.push(DeviceChange::Removed {
                    module: module.clone(),
                    from: *assignment,
                });
            }
        }
    }
    for (module, counts) in &new_counts {
        for (assignment, count) in counts {
            let previous = old_counts
                .get(module)
                .and_then(|counts| counts.get(assignment))
                .copied()
                .unwrap_or(0);
            for _ in 0..(count - previous).max(0) {
                changes.push(DeviceChange::Added {
                    module: module.clone(),
                    to: *assignment,
                });
            }
        }
    }
    changes.sort();
    changes
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexyra_mesh::Capabilities;

    fn node(id: u64, memory: u64, seen: u64) -> NodeInfo {
        NodeInfo {
            id,
            addr: format!("127.0.0.1:{}", 7000 + id),
            capabilities: Capabilities {
                cpu_cores: 4,
                memory_bytes: memory,
                gpu: None,
                gpus: Vec::new(),
            },
            last_seen_ms: seen,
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
    fn replans_across_live_nodes_and_keeps_old_on_failure() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 100, 0)).unwrap();
        rt.node_join(node(2, 100, 0)).unwrap();
        rt.set_modules(vec![module("a", 60, 1), module("b", 60, 1)]);
        let p = rt.replan(10).unwrap();
        assert_eq!(p.len(), 2);
        assert!(rt.placement().is_some());

        // 片方が離脱すると、1 ノードでは 2 モジュールを置けない。
        let err = rt.handle_leave(2, 20);
        assert!(err.is_err());
        // 失敗しても以前の配置は残る。
        assert_eq!(rt.placement(), Some(&p));

        // 要求を減らせば配置し直せる。
        rt.set_modules(vec![module("a", 40, 1)]);
        assert!(rt.placement().is_none());
        let p = rt.replan(20).unwrap();
        assert_eq!(p.nodes("a"), Some(&[1][..]));
    }

    #[test]
    fn recovery_after_leave_is_quick() {
        use std::time::{Duration, Instant};

        let mut rt = Runtime::new(Membership::new(100).unwrap());
        for id in 1..=4 {
            rt.node_join(node(id, 100, 0)).unwrap();
        }
        rt.set_modules(vec![module("a", 40, 2), module("b", 40, 2)]);
        rt.replan(0).unwrap();
        let start = Instant::now();
        let p = rt.handle_leave(4, 1).unwrap();
        let elapsed = start.elapsed();
        for (_, nodes) in p.iter() {
            assert!(!nodes.contains(&4), "dead node 4 must not be placed");
            assert_eq!(nodes.len(), 2);
        }
        assert!(elapsed < Duration::from_secs(1), "replan took {elapsed:?}");
        println!("recovery after leave: {elapsed:?}");
    }

    #[test]
    fn expired_nodes_are_excluded() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 100, 0)).unwrap();
        rt.node_join(node(2, 100, 250)).unwrap();
        rt.set_modules(vec![module("a", 80, 1)]);
        let p = rt.replan(200).unwrap();
        assert_eq!(p.nodes("a"), Some(&[2][..]));
        // 期限切れのノード 1 は候補に残らないので、レプリカ 2 は置けない。
        rt.set_modules(vec![module("a", 10, 2)]);
        assert!(rt.replan(200).is_err());
        // 片方だけなら置ける。
        rt.set_modules(vec![module("a", 10, 1)]);
        let p = rt.handle_expired(200).unwrap();
        assert_eq!(p.nodes("a"), Some(&[2][..]));
        assert_eq!(rt.membership().len(), 1);
        assert!(rt.membership().get(1).is_none());
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use nexyra_mesh::{Capabilities, GpuInfo};
    use nexyra_scheduler::{DeviceKind, DevicePlacement};

    fn node(id: u64, memory: u64) -> NodeInfo {
        NodeInfo {
            id,
            addr: format!("127.0.0.1:{}", 7000 + id),
            capabilities: Capabilities {
                cpu_cores: 4,
                memory_bytes: memory,
                gpu: None,
                gpus: Vec::new(),
            },
            last_seen_ms: 0,
        }
    }

    fn module(name: &str, memory: u64) -> ModuleDemand {
        ModuleDemand {
            name: name.into(),
            memory_bytes: memory,
            replicas: 1,
            affinity: None,
        }
    }

    fn gpu(id: u64, name: &str, memory: u64) -> GpuDevice {
        GpuDevice {
            id,
            name: name.into(),
            memory_bytes: memory,
        }
    }

    fn assignment(node: u64, device: DeviceKind) -> DeviceAssignment {
        DeviceAssignment { node, device }
    }

    #[test]
    fn attaching_a_gpu_moves_a_module_from_cpu_to_gpu() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 16)).unwrap();
        rt.set_modules(vec![module("m", 4)]);

        let initial = rt.replan_devices(0).unwrap();
        assert_eq!(
            initial.placement().devices("m").unwrap(),
            &[assignment(1, DeviceKind::Cpu)]
        );
        assert_eq!(
            initial.changes(),
            &[DeviceChange::Added {
                module: "m".into(),
                to: assignment(1, DeviceKind::Cpu),
            }]
        );

        let added = rt.attach_gpu(1, gpu(7, "small", 4), 0).unwrap();
        assert_eq!(
            added.placement().devices("m").unwrap(),
            &[assignment(1, DeviceKind::Gpu(7))]
        );
        assert_eq!(
            added.changes(),
            &[
                DeviceChange::Added {
                    module: "m".into(),
                    to: assignment(1, DeviceKind::Gpu(7)),
                },
                DeviceChange::Removed {
                    module: "m".into(),
                    from: assignment(1, DeviceKind::Cpu),
                },
            ]
        );
        assert_eq!(rt.device(1).unwrap().gpus.len(), 1);
    }

    #[test]
    fn detaching_a_gpu_returns_modules_to_cpu() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 16)).unwrap();
        rt.set_devices(vec![DeviceCapacity {
            node: 1,
            gpus: vec![gpu(7, "small", 4)],
            cpu_memory_bytes: 16,
        }]);
        rt.set_modules(vec![module("m", 4)]);
        rt.replan_devices(0).unwrap();

        let removed = rt.detach_gpu(1, 7, 0).unwrap();
        assert_eq!(
            removed.placement().devices("m").unwrap(),
            &[assignment(1, DeviceKind::Cpu)]
        );
        assert!(rt.device(1).unwrap().gpus.is_empty());
        assert!(removed.changes().contains(&DeviceChange::Removed {
            module: "m".into(),
            from: assignment(1, DeviceKind::Gpu(7)),
        }));
    }

    #[test]
    fn adding_capacity_lets_a_previously_impossible_plan_succeed() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 4)).unwrap();
        rt.set_modules(vec![module("a", 4), module("b", 4)]);
        // CPU 4 GB には 4 GB のモジュールを 1 つしか置けない。
        assert!(rt.replan_devices(0).is_err());
        assert!(rt.device_placement().is_none());

        let update = rt.attach_gpu(1, gpu(1, "extra", 8), 0).unwrap();
        assert_eq!(update.placement().len(), 2);
        assert!(rt.device_placement().is_some());
    }

    #[test]
    fn failed_detach_keeps_the_gpu_and_placement() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 0)).unwrap();
        rt.set_devices(vec![DeviceCapacity {
            node: 1,
            gpus: vec![gpu(1, "only", 4)],
            cpu_memory_bytes: 0,
        }]);
        rt.set_modules(vec![module("m", 3)]);
        let before = rt.replan_devices(0).unwrap();

        assert!(rt.detach_gpu(1, 1, 0).is_err());
        assert_eq!(rt.device(1).unwrap().gpus.len(), 1);
        assert_eq!(rt.device_placement(), Some(before.placement()));
    }

    #[test]
    fn detaching_one_gpu_keeps_ids_of_the_others_stable() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 0)).unwrap();
        rt.set_devices(vec![DeviceCapacity {
            node: 1,
            gpus: vec![gpu(1, "a", 3), gpu(2, "b", 8)],
            cpu_memory_bytes: 0,
        }]);
        rt.set_modules(vec![module("a", 3), module("b", 3)]);
        let before = rt.replan_devices(0).unwrap();
        assert_eq!(
            before.placement().devices("a").unwrap(),
            &[assignment(1, DeviceKind::Gpu(1))]
        );
        assert_eq!(
            before.placement().devices("b").unwrap(),
            &[assignment(1, DeviceKind::Gpu(2))]
        );

        let update = rt.detach_gpu(1, 1, 0).unwrap();
        // GPU 2 は同じ ID のまま。a だけが移動する。
        assert_eq!(
            update.placement().devices("b").unwrap(),
            &[assignment(1, DeviceKind::Gpu(2))]
        );
        assert_eq!(
            update.changes(),
            &[
                DeviceChange::Added {
                    module: "a".into(),
                    to: assignment(1, DeviceKind::Gpu(2)),
                },
                DeviceChange::Removed {
                    module: "a".into(),
                    from: assignment(1, DeviceKind::Gpu(1)),
                },
            ]
        );
    }

    #[test]
    fn leaving_node_moves_modules_to_another_node() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 0)).unwrap();
        rt.node_join(node(2, 0)).unwrap();
        rt.set_devices(vec![
            DeviceCapacity {
                node: 1,
                gpus: vec![gpu(1, "a", 4)],
                cpu_memory_bytes: 0,
            },
            DeviceCapacity {
                node: 2,
                gpus: vec![gpu(2, "b", 8)],
                cpu_memory_bytes: 0,
            },
        ]);
        rt.set_modules(vec![module("m", 3)]);
        let before = rt.replan_devices(0).unwrap();
        assert_eq!(
            before.placement().devices("m").unwrap(),
            &[assignment(1, DeviceKind::Gpu(1))]
        );

        let update = rt.handle_device_leave(1, 1).unwrap();
        assert_eq!(
            update.placement().devices("m").unwrap(),
            &[assignment(2, DeviceKind::Gpu(2))]
        );
        assert!(rt.device(1).is_none());
    }

    #[test]
    fn attach_rejects_unknown_node_and_duplicate_gpu() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 8)).unwrap();
        assert!(rt.attach_gpu(9, gpu(1, "a", 4), 0).is_err());
        rt.attach_gpu(1, gpu(1, "a", 4), 0).unwrap();
        assert!(rt.attach_gpu(1, gpu(1, "b", 4), 0).is_err());
    }

    #[test]
    fn expired_nodes_are_removed_from_the_device_ledger() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        rt.node_join(node(1, 0)).unwrap();
        rt.node_join(node(2, 0)).unwrap();
        rt.set_devices(vec![
            DeviceCapacity {
                node: 1,
                gpus: vec![gpu(1, "a", 4)],
                cpu_memory_bytes: 0,
            },
            DeviceCapacity {
                node: 2,
                gpus: vec![gpu(2, "b", 8)],
                cpu_memory_bytes: 0,
            },
        ]);
        rt.set_modules(vec![module("m", 3)]);
        rt.replan_devices(0).unwrap();

        // ノード 2 だけを新しい状態にし、ノード 1 を期限切れにする。
        rt.heartbeat(2, 1000).unwrap();
        let update = rt.handle_device_expired(1000).unwrap();
        assert!(rt.device(1).is_none());
        assert_eq!(
            update.placement().devices("m").unwrap(),
            &[assignment(2, DeviceKind::Gpu(2))]
        );
    }

    #[test]
    fn node_join_loads_gpus_from_capabilities() {
        let mut rt = Runtime::new(Membership::new(100).unwrap());
        let mut info = node(1, 16 << 30);
        info.capabilities.gpus = vec![GpuInfo {
            id: 5,
            name: "small".into(),
            memory_bytes: 4 << 30,
        }];
        rt.node_join(info).unwrap();
        assert_eq!(rt.device(1).unwrap().gpus.len(), 1);
        assert_eq!(rt.device(1).unwrap().gpus[0].id, 5);

        rt.set_modules(vec![module("m", 3 << 30)]);
        let update = rt.replan_devices(0).unwrap();
        assert_eq!(
            update.placement().devices("m").unwrap(),
            &[assignment(1, DeviceKind::Gpu(5))]
        );
        assert_eq!(
            update.changes(),
            &[DeviceChange::Added {
                module: "m".into(),
                to: assignment(1, DeviceKind::Gpu(5)),
            }]
        );
    }

    #[derive(Default)]
    struct Recorder {
        events: Vec<(&'static str, String, DeviceAssignment)>,
        fail_on: Option<&'static str>,
    }

    impl Recorder {
        fn record(
            &mut self,
            action: &'static str,
            module: &str,
            assignment: DeviceAssignment,
        ) -> Result<()> {
            if self.fail_on == Some(action) {
                return Err(nexyra_core::Error::invalid_argument("recorded failure"));
            }
            self.events.push((action, module.to_string(), assignment));
            Ok(())
        }
    }

    impl DeviceExecutor for Recorder {
        fn prepare(&mut self, module: &str, to: DeviceAssignment) -> Result<()> {
            self.record("prepare", module, to)
        }

        fn drain(&mut self, module: &str, from: DeviceAssignment) -> Result<()> {
            self.record("drain", module, from)
        }

        fn stop(&mut self, module: &str, from: DeviceAssignment) -> Result<()> {
            self.record("stop", module, from)
        }

        fn start(&mut self, module: &str, to: DeviceAssignment) -> Result<()> {
            self.record("start", module, to)
        }
    }

    fn mixed_update() -> DeviceUpdate {
        DeviceUpdate {
            placement: DevicePlacement::default(),
            changes: vec![
                DeviceChange::Added {
                    module: "m".into(),
                    to: assignment(1, DeviceKind::Gpu(1)),
                },
                DeviceChange::Removed {
                    module: "m".into(),
                    from: assignment(1, DeviceKind::Cpu),
                },
            ],
        }
    }

    #[test]
    fn apply_device_update_prepares_drains_stops_and_starts_in_order() {
        let update = mixed_update();
        assert_eq!(update.added().count(), 1);
        assert_eq!(update.removed().count(), 1);

        let mut recorder = Recorder::default();
        apply_device_update(&update, &mut recorder).unwrap();
        assert_eq!(
            recorder.events,
            vec![
                ("prepare", "m".into(), assignment(1, DeviceKind::Gpu(1))),
                ("drain", "m".into(), assignment(1, DeviceKind::Cpu)),
                ("stop", "m".into(), assignment(1, DeviceKind::Cpu)),
                ("start", "m".into(), assignment(1, DeviceKind::Gpu(1))),
            ]
        );
    }

    #[test]
    fn failed_prepare_does_not_stop_anything() {
        let update = mixed_update();
        let mut recorder = Recorder {
            events: Vec::new(),
            fail_on: Some("prepare"),
        };
        assert!(apply_device_update(&update, &mut recorder).is_err());
        assert!(recorder.events.is_empty());
    }

    #[test]
    fn empty_update_calls_nothing() {
        let update = DeviceUpdate {
            placement: DevicePlacement::default(),
            changes: Vec::new(),
        };
        let mut recorder = Recorder::default();
        apply_device_update(&update, &mut recorder).unwrap();
        assert!(recorder.events.is_empty());
    }
}
