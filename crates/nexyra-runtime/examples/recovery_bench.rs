//! ノード離脱から再配置までの時間を測る。
//!
//! `cargo run --release -p nexyra-runtime --example recovery_bench`
//!
//! 4 ノード・2 モジュール（各 2 レプリカ）で 1 台を落とし、`handle_leave` の
//! 時間を 100 回計測する。実際のネットワークやチェックポイント復旧は含まない。

use std::time::Instant;

use nexyra_mesh::{Capabilities, Membership, NodeInfo};
use nexyra_runtime::Runtime;
use nexyra_scheduler::ModuleDemand;

fn node(id: u64) -> NodeInfo {
    NodeInfo {
        id,
        addr: format!("127.0.0.1:{}", 7000 + id),
        capabilities: Capabilities {
            cpu_cores: 8,
            memory_bytes: 8 << 30,
            gpu: None,
            gpus: Vec::new(),
        },
        last_seen_ms: 0,
    }
}

fn module(name: &str, memory: u64) -> ModuleDemand {
    ModuleDemand {
        name: name.to_string(),
        memory_bytes: memory,
        replicas: 2,
        affinity: None,
    }
}

fn build() -> Runtime {
    let mut rt = Runtime::new(Membership::new(1_000).unwrap());
    for id in 1..=4 {
        rt.node_join(node(id)).unwrap();
    }
    rt.set_modules(vec![
        module("expert-a", 1 << 30),
        module("expert-b", 1 << 30),
    ]);
    rt.replan(0).unwrap();
    rt
}

fn main() {
    let runs = 100;
    let mut total = 0.0f64;
    let mut max = 0.0f64;
    for _ in 0..runs {
        let mut rt = build();
        let start = Instant::now();
        let placement = rt.handle_leave(4, 1).unwrap();
        let secs = start.elapsed().as_secs_f64();
        total += secs;
        max = max.max(secs);
        for (_, nodes) in placement.iter() {
            assert!(!nodes.contains(&4));
        }
    }
    println!(
        "replan after one node leaves: avg {:.3} us, max {:.3} us ({runs} runs)",
        total / runs as f64 * 1e6,
        max * 1e6
    );
}
