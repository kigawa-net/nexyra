//! matmul の簡易ベンチマーク。
//!
//! 実行: `cargo run --release -p nexyra-backend-cpu --example matmul_bench_cpu`

use nexyra_backend_cpu::CpuBackend;
use nexyra_compute::Backend;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let (m, k, n) = (256usize, 256usize, 256usize);
    let iters = 20;
    let a: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 7) as f32 * 0.2 - 0.6).collect();
    let mut out = vec![0.0f32; m * n];
    let backend = CpuBackend::new();

    // ウォームアップ。
    backend
        .matmul(black_box(&a), black_box(&b), &mut out, m, k, n)
        .expect("matching shapes");

    let start = Instant::now();
    for _ in 0..iters {
        backend
            .matmul(black_box(&a), black_box(&b), &mut out, m, k, n)
            .expect("matching shapes");
        black_box(&out);
    }
    let secs = start.elapsed().as_secs_f64();
    let flops = 2.0 * (m * k * n) as f64 * iters as f64;
    println!(
        "{m}x{k} * {k}x{n} x{iters}: {:.3} ms/iter, {:.2} GFLOP/s (checksum {})",
        secs * 1e3 / iters as f64,
        flops / secs / 1e9,
        black_box(out.iter().sum::<f32>())
    );
}
