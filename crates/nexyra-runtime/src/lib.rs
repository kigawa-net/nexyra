//! # nexyra-runtime
//!
//! 分散ランタイムの配置管理。ノードの参加・離脱と、モジュール配置の再計算を扱う。
//!
//! 実際のネットワーク I/O・障害検出のタイマー・チェックポイント復旧は上位/別クレートで、
//! ここでは「現在のメンバーシップと要求から配置を決める」状態管理だけを行う。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use nexyra_core::Result;
use nexyra_mesh::{Membership, NodeInfo};
use nexyra_scheduler::{plan, ModuleDemand, NodeCapacity, Placement};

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
}

impl Runtime {
    /// メンバーシップを渡して作る。モジュールは [`Runtime::set_modules`] で設定する。
    pub fn new(membership: Membership) -> Self {
        Self {
            membership,
            modules: Vec::new(),
            placement: None,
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

    /// 直近に成功した配置。
    pub fn placement(&self) -> Option<&Placement> {
        self.placement.as_ref()
    }

    /// モジュール要求を置き換える。既存の配置は破棄する。
    pub fn set_modules(&mut self, modules: Vec<ModuleDemand>) {
        self.modules = modules;
        self.placement = None;
    }

    /// ノードの参加を記録する。配置は自動では変えない（[`Runtime::replan`] を呼ぶ）。
    pub fn node_join(&mut self, info: NodeInfo) -> Result<()> {
        self.membership.join(info)?;
        Ok(())
    }

    /// ノードの離脱を記録し、離脱した情報を返す。配置は自動では変えない。
    pub fn node_leave(&mut self, id: u64) -> Option<NodeInfo> {
        self.membership.leave(id)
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
