//! INT8 / INT4 matmul の簡易ベンチマーク
//! （`cargo run --release --example int_matmul_bench -p nexyra-backend-vulkan`）。
//!
//! 全デバイスで 256^3 / 512^3 / 1024^3 を数回実行し、時間と GOPS を表示する。
//! 計測にはバッファ確保・ホスト↔デバイスのコピー・同期待ちが含まれる。

use std::hint::black_box;
use std::time::Instant;

use nexyra_backend_vulkan::VulkanBackend;

fn int8_data(len: usize, seed: u32) -> Vec<i8> {
    (0..len)
        .map(|i| ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 24) as i8)
        .collect()
}

fn int4_data(len: usize, seed: u32) -> Vec<i8> {
    (0..len)
        .map(|i| {
            let v = ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 24) & 0x0f;
            (v as i8) - 8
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
        for size in [256usize, 512, 1024] {
            let x = int8_data(size * size, 1);
            let w8 = int8_data(size * size, 2);
            let w4 = int4_data(size * size, 3);
            black_box(be.matmul_i8(&x, &w8, size, size, size).expect("i8"));
            black_box(be.matmul_i4(&x, &w4, size, size, size).expect("i4"));
            let runs = 5;
            let ops = 2.0 * (size as f64).powi(3);
            for run in 0..runs {
                let start = Instant::now();
                black_box(be.matmul_i8(&x, &w8, size, size, size).expect("i8"));
                let i8_secs = start.elapsed().as_secs_f64();
                let start = Instant::now();
                black_box(be.matmul_i4(&x, &w4, size, size, size).expect("i4"));
                let i4_secs = start.elapsed().as_secs_f64();
                println!(
                    "  {size}x{size}x{size} run {run}: i8 {:8.3} ms {:7.2} GOPS / i4 {:8.3} ms {:7.2} GOPS",
                    i8_secs * 1e3,
                    ops / i8_secs / 1e9,
                    i4_secs * 1e3,
                    ops / i4_secs / 1e9
                );
            }
        }
    }
}
