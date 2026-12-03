//! # nexyra-mesh
//!
//! ノードの参加・離脱・ハートビートと、ノード間リンクの把握。
//!
//! ネットワーク I/O は持たない。受信した情報を [`Membership`] と [`Topology`] に
//! 反映する純粋な状態管理で、時刻は呼び出し側がミリ秒で渡す。
//! 設計上の位置づけはリポジトリ直下の `docs/architecture.md` を参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;

use nexyra_core::{Error, Result};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-mesh";

/// ノード識別子（0 は無効）。
pub type NodeId = u64;

/// 1 ノードで扱う GPU の最大数。
pub const MAX_GPUS: usize = 64;

/// ノードに付いている GPU 1 枚。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// ノード内で一意な GPU ID（0 は無効）。
    pub id: u64,
    /// GPU 名（1..=64 バイト）。
    pub name: String,
    /// 利用可能な VRAM（バイト）。0 は不正。
    pub memory_bytes: u64,
}

impl GpuInfo {
    /// 値を検証する。
    pub fn validate(&self) -> Result<()> {
        if self.id == 0 {
            return Err(Error::invalid_argument("mesh: gpu id 0 is reserved"));
        }
        if self.name.is_empty() || self.name.len() > 64 {
            return Err(Error::invalid_argument(
                "mesh: gpu name must be 1..=64 bytes",
            ));
        }
        if self.memory_bytes == 0 {
            return Err(Error::invalid_argument(
                "mesh: gpu memory must be greater than 0",
            ));
        }
        Ok(())
    }
}

/// ノードの計算資源。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    /// CPU コア数。
    pub cpu_cores: u16,
    /// 利用可能メモリ（バイト）。
    pub memory_bytes: u64,
    /// 代表的な GPU 名（無ければ `None`）。ノード単位のアフィニティに使う。
    pub gpu: Option<String>,
    /// デバイス単位の GPU 一覧。VRAM と安定した ID を持つ。
    pub gpus: Vec<GpuInfo>,
}

impl Capabilities {
    /// 値を検証する。GPU 名は 64 バイト以下、GPU は最大 [`MAX_GPUS`] 枚。
    pub fn validate(&self) -> Result<()> {
        if let Some(gpu) = &self.gpu {
            if gpu.is_empty() || gpu.len() > 64 {
                return Err(Error::invalid_argument(
                    "mesh: gpu name must be 1..=64 bytes",
                ));
            }
        }
        if self.gpus.len() > MAX_GPUS {
            return Err(Error::invalid_argument(format!(
                "mesh: too many gpus (max {MAX_GPUS})"
            )));
        }
        let mut ids = std::collections::BTreeSet::new();
        for gpu in &self.gpus {
            gpu.validate()?;
            if !ids.insert(gpu.id) {
                return Err(Error::invalid_argument(format!(
                    "mesh: duplicate gpu id {}",
                    gpu.id
                )));
            }
        }
        Ok(())
    }
}

/// ノード 1 台の情報。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeInfo {
    /// 識別子。
    pub id: NodeId,
    /// 接続先（`host:port` などの文字列。解釈はトランスポート側）。
    pub addr: String,
    /// 計算資源。
    pub capabilities: Capabilities,
    /// 最後にハートビートを受けた時刻（ミリ秒）。
    pub last_seen_ms: u64,
}

impl NodeInfo {
    /// 値を検証する。`id != 0`、`addr` は 1..=255 バイト。
    pub fn validate(&self) -> Result<()> {
        if self.id == 0 {
            return Err(Error::invalid_argument("mesh: node id 0 is reserved"));
        }
        if self.addr.is_empty() || self.addr.len() > 255 {
            return Err(Error::invalid_argument("mesh: addr must be 1..=255 bytes"));
        }
        self.capabilities.validate()
    }
}

/// ノードの集合とハートビートの鮮度。
#[derive(Debug, Clone)]
pub struct Membership {
    nodes: BTreeMap<NodeId, NodeInfo>,
    timeout_ms: u64,
}

impl Membership {
    /// ハートビートの有効期間（ミリ秒）を指定して作る。0 は不正。
    pub fn new(timeout_ms: u64) -> Result<Self> {
        if timeout_ms == 0 {
            return Err(Error::invalid_argument(
                "mesh: timeout_ms must be greater than 0",
            ));
        }
        Ok(Self {
            nodes: BTreeMap::new(),
            timeout_ms,
        })
    }

    /// 有効期間（ミリ秒）。
    pub fn timeout_ms(&self) -> u64 {
        self.timeout_ms
    }

    /// ノードを追加または更新する。置き換えた古い情報を返す。
    pub fn join(&mut self, info: NodeInfo) -> Result<Option<NodeInfo>> {
        info.validate()?;
        Ok(self.nodes.insert(info.id, info))
    }

    /// ハートビートを受信したことを記録する。未登録のノードはエラー。
    pub fn heartbeat(&mut self, id: NodeId, now_ms: u64) -> Result<()> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or_else(|| Error::invalid_argument(format!("mesh: unknown node {id}")))?;
        if now_ms < node.last_seen_ms {
            return Err(Error::invalid_argument(
                "mesh: heartbeat time went backwards",
            ));
        }
        node.last_seen_ms = now_ms;
        Ok(())
    }

    /// ノードを削除し、削除した情報を返す。
    pub fn leave(&mut self, id: NodeId) -> Option<NodeInfo> {
        self.nodes.remove(&id)
    }

    /// 登録済みのノード。
    pub fn get(&self, id: NodeId) -> Option<&NodeInfo> {
        self.nodes.get(&id)
    }

    /// 登録数（期限切れを含む）。
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// 登録が無いか。
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// ID 昇順の全ノード。
    pub fn nodes(&self) -> impl Iterator<Item = &NodeInfo> + '_ {
        self.nodes.values()
    }

    /// 指定時刻に有効なノードか。
    pub fn is_live(&self, id: NodeId, now_ms: u64) -> bool {
        self.nodes
            .get(&id)
            .is_some_and(|n| now_ms.saturating_sub(n.last_seen_ms) <= self.timeout_ms)
    }

    /// 指定時刻に有効なノードを ID 昇順で返す。
    pub fn live(&self, now_ms: u64) -> Vec<&NodeInfo> {
        self.nodes
            .values()
            .filter(|n| now_ms.saturating_sub(n.last_seen_ms) <= self.timeout_ms)
            .collect()
    }

    /// 期限切れのノードを削除し、削除したものを ID 昇順で返す。
    pub fn prune(&mut self, now_ms: u64) -> Vec<NodeInfo> {
        let expired: Vec<NodeId> = self
            .nodes
            .values()
            .filter(|n| now_ms.saturating_sub(n.last_seen_ms) > self.timeout_ms)
            .map(|n| n.id)
            .collect();
        expired
            .into_iter()
            .filter_map(|id| self.nodes.remove(&id))
            .collect()
    }
}

/// ノード間リンク。双方向として扱う。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Link {
    /// 端点。
    pub a: NodeId,
    /// 端点。
    pub b: NodeId,
    /// 片道の遅延（マイクロ秒）。
    pub latency_us: u32,
    /// 帯域（ビット/秒）。
    pub bandwidth_bps: u64,
}

impl Link {
    /// `a..b` の順序を正規化した組。
    fn key(&self) -> (NodeId, NodeId) {
        if self.a <= self.b {
            (self.a, self.b)
        } else {
            (self.b, self.a)
        }
    }
}

/// ノード間リンクの集合。
#[derive(Debug, Clone, Default)]
pub struct Topology {
    links: Vec<Link>,
}

impl Topology {
    /// 空のトポロジ。
    pub fn new() -> Self {
        Self::default()
    }

    /// リンクを追加する。自己リンクと重複（順序違いを含む）は拒否する。
    pub fn add_link(&mut self, link: Link) -> Result<()> {
        if link.a == 0 || link.b == 0 {
            return Err(Error::invalid_argument("mesh: link node id 0 is reserved"));
        }
        if link.a == link.b {
            return Err(Error::invalid_argument("mesh: self link"));
        }
        let key = link.key();
        if self.links.iter().any(|l| l.key() == key) {
            return Err(Error::invalid_argument("mesh: duplicate link"));
        }
        self.links.push(link);
        Ok(())
    }

    /// 登録済みのリンク（追加順）。
    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// 指定ノードに接続するリンク（追加順）。
    pub fn neighbors(&self, id: NodeId) -> Vec<&Link> {
        self.links
            .iter()
            .filter(|l| l.a == id || l.b == id)
            .collect()
    }

    /// 指定ノードを含むリンクを削除する。
    pub fn remove_node(&mut self, id: NodeId) {
        self.links.retain(|l| l.a != id && l.b != id);
    }

    /// リンク数。
    pub fn len(&self) -> usize {
        self.links.len()
    }

    /// リンクが無いか。
    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: NodeId, seen: u64) -> NodeInfo {
        NodeInfo {
            id,
            addr: format!("127.0.0.1:{}", 9000 + id),
            capabilities: Capabilities {
                cpu_cores: 8,
                memory_bytes: 16 << 30,
                gpu: Some("Arc A750".into()),
                gpus: Vec::new(),
            },
            last_seen_ms: seen,
        }
    }

    #[test]
    fn join_heartbeat_and_leave() {
        let mut m = Membership::new(1000).unwrap();
        assert!(m.join(node(1, 0)).unwrap().is_none());
        assert_eq!(m.len(), 1);
        assert!(m.get(1).is_some());

        m.heartbeat(1, 500).unwrap();
        assert_eq!(m.get(1).unwrap().last_seen_ms, 500);
        assert!(m.heartbeat(1, 400).is_err());
        assert!(m.heartbeat(2, 500).is_err());

        // 同じ ID は置き換え。
        let old = m.join(node(1, 600)).unwrap();
        assert_eq!(old.unwrap().last_seen_ms, 500);
        assert_eq!(m.len(), 1);

        let left = m.leave(1).unwrap();
        assert_eq!(left.id, 1);
        assert!(m.is_empty());
        assert!(m.leave(1).is_none());
    }

    #[test]
    fn liveness_and_prune_boundaries() {
        let mut m = Membership::new(100).unwrap();
        m.join(node(2, 0)).unwrap();
        m.join(node(1, 50)).unwrap();

        assert!(m.is_live(1, 150)); // ちょうど timeout
        assert!(!m.is_live(1, 151));
        let live: Vec<NodeId> = m.live(100).iter().map(|n| n.id).collect();
        assert_eq!(live, vec![1, 2]);

        let expired = m.prune(101);
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].id, 2);
        assert_eq!(m.len(), 1);
        assert_eq!(m.nodes().next().unwrap().id, 1);
    }

    #[test]
    fn validation() {
        let mut m = Membership::new(10).unwrap();
        let mut n = node(1, 0);
        n.id = 0;
        assert!(m.join(n).is_err());
        let mut n = node(1, 0);
        n.addr.clear();
        assert!(m.join(n).is_err());
        let mut n = node(1, 0);
        n.capabilities.gpu = Some(String::new());
        assert!(m.join(n).is_err());
        let mut n = node(1, 0);
        n.capabilities.gpus = vec![GpuInfo {
            id: 0,
            name: "gpu".into(),
            memory_bytes: 1,
        }];
        assert!(m.join(n).is_err());
        let mut n = node(1, 0);
        n.capabilities.gpus = vec![
            GpuInfo {
                id: 1,
                name: "a".into(),
                memory_bytes: 1,
            },
            GpuInfo {
                id: 1,
                name: "b".into(),
                memory_bytes: 1,
            },
        ];
        assert!(m.join(n).is_err());
        let mut n = node(1, 0);
        n.capabilities.gpus = vec![GpuInfo {
            id: 1,
            name: "gpu".into(),
            memory_bytes: 0,
        }];
        assert!(m.join(n).is_err());
        let mut n = node(1, 0);
        n.capabilities.gpus = vec![GpuInfo {
            id: 1,
            name: "gpu".into(),
            memory_bytes: 1,
        }];
        assert!(m.join(n).is_ok());
        assert!(Membership::new(0).is_err());
    }

    #[test]
    fn topology_links() {
        let mut t = Topology::new();
        t.add_link(Link {
            a: 1,
            b: 2,
            latency_us: 100,
            bandwidth_bps: 1_000_000_000,
        })
        .unwrap();
        assert!(t
            .add_link(Link {
                a: 2,
                b: 1,
                latency_us: 1,
                bandwidth_bps: 1,
            })
            .is_err());
        assert!(t
            .add_link(Link {
                a: 1,
                b: 1,
                latency_us: 1,
                bandwidth_bps: 1,
            })
            .is_err());
        assert_eq!(t.len(), 1);
        assert_eq!(t.neighbors(1).len(), 1);
        assert_eq!(t.neighbors(2).len(), 1);
        assert!(t.neighbors(3).is_empty());
        t.remove_node(2);
        assert!(t.is_empty());
    }
}
