//! INT8 カーネル（内積・行列積）の簡易ベンチマーク。
//!
//! 実行: `cargo run --release -p nexyra-backend-cpu --example int8_bench`

use nexyra_backend_cpu::int8;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    for len in [256usize, 1024, 4096, 16384] {
        bench_dot(len);
    }
    for (m, k, n) in [
        (64usize, 64usize, 64usize),
        (128, 128, 128),
        (256, 256, 256),
    ] {
        bench_matmul(m, k, n);
    }
}

fn bench_dot(len: usize) {
    let a: Vec<i8> = (0..len).map(|i| (i % 19) as i8 - 9).collect();
    let b: Vec<i8> = (0..len).map(|i| 7 - (i % 15) as i8).collect();
    let iters = 1000;
    // ウォームアップ。
    black_box(int8::dot(&a, &b).expect("same length"));
    let start = Instant::now();
    let mut sum = 0i32;
    for _ in 0..iters {
        sum = sum.wrapping_add(int8::dot(black_box(&a), black_box(&b)).expect("same length"));
    }
    let secs = start.elapsed().as_secs_f64();
    let gops = 2.0 * len as f64 * iters as f64 / secs / 1e9;
    println!(
        "dot len={len} x{iters}: {:.3} us/iter, {gops:.2} GOP/s (checksum {sum})",
        secs * 1e6 / iters as f64
    );
}

fn bench_matmul(m: usize, k: usize, n: usize) {
    let a: Vec<i8> = (0..m * k).map(|i| (i % 11) as i8 - 5).collect();
    let b: Vec<i8> = (0..k * n).map(|i| (i % 9) as i8 - 4).collect();
    let mut out = vec![0i32; m * n];
    let iters = 20;
    // ウォームアップ。
    int8::matmul(&a, &b, &mut out, m, k, n).expect("matching shapes");
    let start = Instant::now();
    for _ in 0..iters {
        int8::matmul(black_box(&a), black_box(&b), &mut out, m, k, n).expect("matching shapes");
        black_box(&out);
    }
    let secs = start.elapsed().as_secs_f64();
    let gops = 2.0 * (m * k * n) as f64 * iters as f64 / secs / 1e9;
    println!(
        "matmul {m}x{k}x{n} x{iters}: {:.3} ms/iter, {gops:.2} GOP/s (checksum {})",
        secs * 1e3 / iters as f64,
        black_box(out.iter().map(|v| *v as i64).sum::<i64>())
    );
}
