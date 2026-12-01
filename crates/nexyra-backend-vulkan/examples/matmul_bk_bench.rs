//! matmul の BK（k 方向タイル幅）比較ベンチマーク。
//!
//! `cargo run --release -p nexyra-backend-vulkan --example matmul_bk_bench`
//!
//! `BK = 8 / 16 / 32` を同じ形状で実行し、時間・GFLOP/s・カーネル時間を表示する。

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

#[allow(clippy::type_complexity)]
fn main() {
    let be = match VulkanBackend::new() {
        Ok(be) => be,
        Err(e) => {
            eprintln!("Vulkan unavailable: {e}");
            return;
        }
    };
    println!("device: {}", be.device_info().name);
    for size in [128usize, 256, 512, 1024] {
        let a = fill(size * size, 1);
        let b = fill(size * size, 2);
        let flops = 2.0 * (size as f64).powi(3);
        println!("{size}x{size}x{size}");
        let variants: [(
            &str,
            fn(
                &VulkanBackend,
                &[f32],
                &[f32],
                usize,
                usize,
                usize,
            ) -> nexyra_core::Result<Vec<f32>>,
        ); 3] = [
            ("bk8 ", VulkanBackend::matmul_bk8),
            ("bk16", VulkanBackend::matmul),
            ("bk32", VulkanBackend::matmul_bk32),
        ];
        for (name, f) in variants {
            black_box(f(&be, &a, &b, size, size, size).expect("warmup"));
            let runs = 5;
            let mut total = 0.0f64;
            let mut kernel = 0.0f64;
            for _ in 0..runs {
                let start = Instant::now();
                let c = f(&be, &a, &b, size, size, size).expect("matmul");
                total += start.elapsed().as_secs_f64();
                if let Some(ns) = be.last_kernel_ns() {
                    kernel += ns / 1e9;
                }
                black_box(&c);
            }
            let secs = total / runs as f64;
            let kernel = kernel / runs as f64;
            println!(
                "  {name}: {:8.3} ms  {:8.2} GFLOP/s  kernel {:8.3} ms",
                secs * 1e3,
                flops / secs / 1e9,
                kernel * 1e3
            );
        }
    }
}
