//! Level Zero の FP32 要素加算簡易ベンチマーク。
//!
//! `cargo run --release -p nexyra-backend-levelzero --example add_bench`
//!
//! 1 回の呼び出しごとにコンテキストとモジュールを作るため、固定オーバーヘッドを
//! 含む。デバイスが無い環境では何もせず終了する。

use std::hint::black_box;
use std::time::Instant;

use nexyra_backend_levelzero::{add, LevelZeroBackend};

fn fill(len: usize, seed: u32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 9) as f32 / 4_194_304.0
                - 1.0
        })
        .collect()
}

fn main() {
    let be = LevelZeroBackend::new();
    if !be.is_available() {
        eprintln!("Level Zero unavailable; skipping");
        return;
    }
    for len in [1024usize, 65_536, 1_048_576] {
        let a = fill(len, 1);
        let b = fill(len, 2);
        let mut out = vec![0.0f32; len];
        add(&a, &b, &mut out).expect("warmup");
        let runs = 5;
        for run in 0..runs {
            let start = Instant::now();
            add(black_box(&a), black_box(&b), &mut out).expect("add");
            let secs = start.elapsed().as_secs_f64();
            println!(
                "  len {len} run {run}: {:8.3} ms  {:8.2} GFLOP/s",
                secs * 1e3,
                2.0 * len as f64 / secs / 1e9
            );
        }
        black_box(&out);
    }
}
