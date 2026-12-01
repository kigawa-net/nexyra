//! Level Zero の FP32 matmul 簡易ベンチマーク。
//!
//! `cargo run --release -p nexyra-backend-levelzero --example matmul_bench`
//!
//! 1 回の呼び出しごとにコンテキストとモジュールを作るため、小さいサイズでは
//! 固定オーバーヘッドが支配的になる。デバイスが無い環境では何もせず終了する。

use std::hint::black_box;
use std::time::Instant;

use nexyra_backend_levelzero::{matmul, LevelZeroBackend};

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
    for size in [128usize, 256, 512] {
        let a = fill(size * size, 1);
        let b = fill(size * size, 2);
        matmul(&a, &b, size, size, size).expect("warmup");
        let runs = 3;
        let flops = 2.0 * (size as f64).powi(3);
        for run in 0..runs {
            let start = Instant::now();
            let c =
                black_box(matmul(black_box(&a), black_box(&b), size, size, size).expect("matmul"));
            let secs = start.elapsed().as_secs_f64();
            black_box(&c);
            println!(
                "  {size}x{size}x{size} run {run}: {:8.3} ms  {:8.2} GFLOP/s",
                secs * 1e3,
                flops / secs / 1e9
            );
        }
    }
}
