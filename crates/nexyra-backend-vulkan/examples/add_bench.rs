//! 小さな要素加算の呼び出しオーバーヘッド計測（`cargo run --release --example add_bench -p nexyra-backend-vulkan`）。
//!
//! 全デバイスで 1024 要素の `add` を 1000 回呼び、1 回あたりの時間とバッファプールの統計を表示する。
//! 計測にはホスト↔デバイスのコピー・submit・フェンス待ちが含まれる。

use std::hint::black_box;
use std::time::Instant;

use nexyra_backend_vulkan::VulkanBackend;

const ELEMENTS: usize = 1024;
const ITERATIONS: u32 = 1000;

fn main() {
    let count = match VulkanBackend::device_count() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Vulkan unavailable: {e}");
            return;
        }
    };
    let a: Vec<f32> = (0..ELEMENTS).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..ELEMENTS).map(|i| 1.0 - i as f32).collect();
    for index in 0..count {
        let be = match VulkanBackend::with_device_index(index) {
            Ok(be) => be,
            Err(e) => {
                eprintln!("device {index}: skipped ({e})");
                continue;
            }
        };
        println!("device {index}: {}", be.device_info().name);
        // ウォームアップ（初回でバッファが作られる）。
        for _ in 0..10 {
            black_box(be.add(&a, &b).expect("add"));
        }
        let start = Instant::now();
        for _ in 0..ITERATIONS {
            black_box(be.add(black_box(&a), black_box(&b)).expect("add"));
        }
        let elapsed = start.elapsed();
        let per_call = elapsed.as_secs_f64() * 1e6 / f64::from(ITERATIONS);
        println!("  add x{ELEMENTS}: {per_call:.1} us/call ({ITERATIONS} calls, {elapsed:.2?})");
        let s = be.pool_stats();
        println!(
            "  pool: created={} reused={} destroyed={} live={} idle={} bytes_allocated={}",
            s.buffers_created,
            s.buffers_reused,
            s.buffers_destroyed,
            s.buffers_live,
            s.buffers_idle,
            s.bytes_allocated
        );
    }
}
