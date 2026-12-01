//! FP32 matmul の簡易ベンチマーク（`cargo run --release --example matmul_bench -p nexyra-backend-vulkan`）。
//!
//! 全デバイスで 128^3 / 256^3 / 512^3 を数回実行し、時間と GFLOP/s を表示する。
//! 計測にはバッファ確保・ホスト↔デバイスのコピー・同期待ちが含まれる。

use std::hint::black_box;
use std::time::Instant;

use nexyra_backend_vulkan::VulkanBackend;

fn fill(len: usize, seed: u32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 9) as f32 / 4_194_304.0
                - 1.0
        })
        .collect()
}

fn main() {
    let count = match VulkanBackend::device_count() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Vulkan unavailable: {e}");
            return;
        }
    };
    for index in 0..count {
        let be = match VulkanBackend::with_device_index(index) {
            Ok(be) => be,
            Err(e) => {
                eprintln!("device {index}: skipped ({e})");
                continue;
            }
        };
        println!("device {index}: {}", be.device_info().name);
        for size in [128usize, 256, 512, 1024] {
            let a = fill(size * size, 1);
            let b = fill(size * size, 2);
            // ウォームアップ。
            black_box(be.matmul(&a, &b, size, size, size).expect("matmul"));
            let runs = 5;
            let flops = 2.0 * (size as f64).powi(3);
            for run in 0..runs {
                let start = Instant::now();
                let c = black_box(be.matmul(black_box(&a), black_box(&b), size, size, size))
                    .expect("matmul");
                let secs = start.elapsed().as_secs_f64();
                black_box(&c);
                let kernel = be
                    .last_kernel_ns()
                    .map(|ns| format!("  kernel {:8.3} us", ns / 1e3))
                    .unwrap_or_default();
                println!(
                    "  {size}x{size}x{size} run {run}: {:8.3} ms  {:8.2} GFLOP/s{kernel}",
                    secs * 1e3,
                    flops / secs / 1e9
                );
            }
        }
    }
}
