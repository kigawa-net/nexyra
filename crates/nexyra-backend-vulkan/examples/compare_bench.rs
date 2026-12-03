//! CPU と Vulkan の詳細比較ベンチマーク。
//!
//! `cargo run --release -p nexyra-backend-vulkan --example compare_bench`
//!
//! add（メモリ帯域）と matmul（演算）を同じデータで実行し、GPU / CPU の
//! 時間比と GFLOP/s を表示する。GPU が無い場合は CPU だけを表示する。

use std::hint::black_box;
use std::time::Instant;

use nexyra_backend_cpu::CpuBackend;
use nexyra_backend_vulkan::VulkanBackend;
use nexyra_compute::Backend;

fn fill(len: usize, seed: u32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 9) as f32 / 4_194_304.0
                - 1.0
        })
        .collect()
}

fn time<F: FnMut()>(runs: usize, mut f: F) -> f64 {
    let start = Instant::now();
    for _ in 0..runs {
        f();
    }
    start.elapsed().as_secs_f64() / runs as f64
}

fn main() {
    let cpu = CpuBackend::new();
    let gpu = match VulkanBackend::new() {
        Ok(be) => {
            println!("device: {}", be.device_info().name);
            Some(be)
        }
        Err(e) => {
            eprintln!("Vulkan unavailable: {e}");
            None
        }
    };

    println!("\n== add (3 arrays, bytes moved = 3 * len * 4) ==");
    for len in [1024usize, 65_536, 1_048_576, 4_000_000] {
        let a = fill(len, 1);
        let b = fill(len, 2);
        let mut out = vec![0.0f32; len];
        cpu.add(&a, &b, &mut out).unwrap();
        let cpu_secs = time(10, || cpu.add(&a, &b, &mut out).unwrap());
        let cpu_gbs = 3.0 * len as f64 * 4.0 / cpu_secs / 1e9;
        if let Some(gpu) = &gpu {
            black_box(gpu.add(&a, &b).unwrap());
            let gpu_secs = time(10, || {
                black_box(gpu.add(black_box(&a), black_box(&b)).unwrap());
            });
            let gpu_gbs = 3.0 * len as f64 * 4.0 / gpu_secs / 1e9;
            println!(
                "len {len:>9}: cpu {:9.3} ms ({:7.2} GB/s)  gpu {:9.3} ms ({:7.2} GB/s)  x{:.2}",
                cpu_secs * 1e3,
                cpu_gbs,
                gpu_secs * 1e3,
                gpu_gbs,
                cpu_secs / gpu_secs
            );
        } else {
            println!(
                "len {len:>9}: cpu {:9.3} ms ({:7.2} GB/s)",
                cpu_secs * 1e3,
                cpu_gbs
            );
        }
    }

    println!("\n== matmul (2 * n^3 FLOP) ==");
    for size in [128usize, 256, 512, 1024] {
        let a = fill(size * size, 1);
        let b = fill(size * size, 2);
        let mut out = vec![0.0f32; size * size];
        cpu.matmul(&a, &b, &mut out, size, size, size).unwrap();
        let cpu_secs = time(3, || {
            cpu.matmul(&a, &b, &mut out, size, size, size).unwrap();
        });
        let flops = 2.0 * (size as f64).powi(3);
        if let Some(gpu) = &gpu {
            black_box(gpu.matmul(&a, &b, size, size, size).unwrap());
            let gpu_secs = time(3, || {
                black_box(
                    gpu.matmul(black_box(&a), black_box(&b), size, size, size)
                        .unwrap(),
                );
            });
            println!(
                "n {size:>5}: cpu {:9.3} ms ({:7.2} GFLOP/s)  gpu {:9.3} ms ({:7.2} GFLOP/s)  x{:.1}",
                cpu_secs * 1e3,
                flops / cpu_secs / 1e9,
                gpu_secs * 1e3,
                flops / gpu_secs / 1e9,
                cpu_secs / gpu_secs
            );
        } else {
            println!(
                "n {size:>5}: cpu {:9.3} ms ({:7.2} GFLOP/s)",
                cpu_secs * 1e3,
                flops / cpu_secs / 1e9
            );
        }
    }

    println!("\n== softmax / rms_norm (rows x cols) ==");
    for (rows, cols) in [
        (32usize, 64usize),
        (128, 256),
        (512, 512),
        (1024, 1024),
        (2048, 2048),
    ] {
        let n = rows * cols;
        let x = fill(n, 3);
        let weight = fill(cols, 4)
            .iter()
            .map(|v| v.abs() + 0.5)
            .collect::<Vec<_>>();
        let mut out = vec![0.0f32; n];
        cpu.softmax(&x, &mut out, rows, cols).unwrap();
        let cpu_softmax = time(10, || cpu.softmax(&x, &mut out, rows, cols).unwrap());
        cpu.rms_norm(&x, &weight, &mut out, rows, cols, 1e-5)
            .unwrap();
        let cpu_rms = time(10, || {
            cpu.rms_norm(&x, &weight, &mut out, rows, cols, 1e-5)
                .unwrap()
        });
        if let Some(gpu) = &gpu {
            black_box(gpu.softmax(&x, rows, cols).unwrap());
            let gpu_softmax = time(10, || {
                black_box(gpu.softmax(black_box(&x), rows, cols).unwrap());
            });
            black_box(gpu.rms_norm(&x, &weight, rows, cols, 1e-5).unwrap());
            let gpu_rms = time(10, || {
                black_box(
                    gpu.rms_norm(black_box(&x), black_box(&weight), rows, cols, 1e-5)
                        .unwrap(),
                );
            });
            println!(
                "{rows:>4}x{cols:<4}: softmax cpu {:7.3} ms / gpu {:7.3} ms (x{:.2})  rms cpu {:7.3} ms / gpu {:7.3} ms (x{:.2})",
                cpu_softmax * 1e3,
                gpu_softmax * 1e3,
                cpu_softmax / gpu_softmax,
                cpu_rms * 1e3,
                gpu_rms * 1e3,
                cpu_rms / gpu_rms
            );
        } else {
            println!(
                "{rows:>4}x{cols:<4}: softmax cpu {:7.3} ms  rms cpu {:7.3} ms",
                cpu_softmax * 1e3,
                cpu_rms * 1e3
            );
        }
    }
}
