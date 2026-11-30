//! `add` を 1 件ずつ呼ぶ場合と `add_batch` でまとめる場合の比較
//! （`cargo run --release --example add_batch_bench -p nexyra-backend-vulkan`）。
//!
//! 全デバイスで 1024 要素の加算を 1000 回、(1) `add` を 1 件ずつ、(2) `add_batch` で
//! 1000 件まとめて、(3) `add_batch` に 1 件ずつ（device-local 経路の単発コスト）実行し、
//! 1 回あたりの時間を表示する。`add_batch` は内部で 256 件ごとに submit を分ける。

use std::hint::black_box;
use std::time::Instant;

use nexyra_backend_vulkan::VulkanBackend;

const ELEMENTS: usize = 1024;
const CALLS: usize = 1000;
const REPEATS: u32 = 5;
/// `add_batch` が 1 submit にまとめる件数（lib.rs の MAX_BATCH_CALLS と同じ）。
const CHUNK: usize = 256;

fn report(label: &str, secs: f64, per: usize) {
    println!(
        "  {label:<32} {:.2} ms total, {:.1} us/call",
        secs * 1e3,
        secs * 1e6 / per as f64
    );
}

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
    let batch: Vec<(&[f32], &[f32])> = (0..CALLS).map(|_| (&a[..], &b[..])).collect();
    for index in 0..count {
        let be = match VulkanBackend::with_device_index(index) {
            Ok(be) => be,
            Err(e) => {
                eprintln!("device {index}: skipped ({e})");
                continue;
            }
        };
        println!("device {index}: {}", be.device_info().name);
        // ウォームアップ（バッファ・プールを温める）。
        for _ in 0..10 {
            black_box(be.add(&a, &b).expect("add"));
        }
        black_box(be.add_batch(&batch).expect("add_batch"));

        let best = |f: &mut dyn FnMut()| {
            (0..REPEATS)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min)
        };
        let single = best(&mut || {
            for _ in 0..CALLS {
                black_box(be.add(black_box(&a), black_box(&b)).expect("add"));
            }
        });
        let batched = best(&mut || {
            black_box(be.add_batch(black_box(&batch)).expect("add_batch"));
        });
        let one_by_one = best(&mut || {
            for _ in 0..CALLS {
                black_box(be.add_batch(black_box(&batch[..1])).expect("add_batch"));
            }
        });
        println!("  best of {REPEATS} runs, {CALLS} x add({ELEMENTS}):");
        report("add, one at a time", single, CALLS);
        report("add_batch, all at once", batched, CALLS);
        report("add_batch, one call at a time", one_by_one, CALLS);
        println!(
            "  add_batch speedup vs add: {:.1}x ({} submits of up to {CHUNK})",
            single / batched,
            CALLS.div_ceil(CHUNK)
        );
        let s = be.pool_stats();
        println!(
            "  pool host: created={} reused={} live={} | device: created={} reused={} live={}",
            s.buffers_created,
            s.buffers_reused,
            s.buffers_live,
            s.device_buffers_created,
            s.device_buffers_reused,
            s.device_buffers_live
        );
    }
}
