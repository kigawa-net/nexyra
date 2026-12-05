//! AVX2 行列積カーネルのスループットを測る（手動実行）。
//!
//! タイル実装と、比較用に残した 1 行ずつの参照実装を交互に測り、最小値を採る。
//! 数値は環境依存（他プロセスの負荷でぶれる）。
//!
//! ```text
//! cargo test --release -p nexyra-backend-cpu --test kernel_bench -- --ignored --nocapture
//! ```

use std::time::Instant;

use nexyra_backend_cpu::CpuBackend;
use nexyra_compute::Backend;

/// 決定的な擬似乱数（xorshift）で [-1, 1) の値を作る。
fn rand_vec(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// 比較用の参照実装: 1 行ずつ、B を毎行読み直す。
fn rowwise(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    if n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    for (a_row, out_row) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
        out_row.fill(0.0);
        for (&av, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
            for (o, &bv) in out_row.iter_mut().zip(b_row) {
                *o += av * bv;
            }
        }
    }
    debug_assert_eq!(out.len(), m * n);
}

/// `f` を `rounds` 回それぞれ計り、最速の 1 回を返す（ミリ秒）。
fn best_ms<F: FnMut()>(mut f: F, iters: usize, rounds: usize) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..rounds {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e3 / iters as f64);
    }
    best
}

#[test]
#[ignore = "manual matmul throughput benchmark"]
fn matmul_throughput() {
    let be = CpuBackend::new();
    println!("m\tk\tn\ttiled_ms\trowwise_ms\tspeedup\ttiled_GFLOPS");
    for &(m, k, n) in &[
        (1usize, 256usize, 256usize),
        (2, 256, 256),
        (4, 256, 256),
        (8, 256, 256),
        (8, 256, 1024),
        (8, 1024, 256),
        (16, 256, 1024),
        (64, 512, 1024),
    ] {
        let a = rand_vec(m * k, 1);
        let b = rand_vec(k * n, 2);
        let mut tiled_out = vec![0.0; m * n];
        let mut rowwise_out = vec![0.0; m * n];
        let iters = (50_000_000 / (m * k * n)).clamp(3, 2000);
        let rounds = 3;
        let tiled = best_ms(
            || be.matmul(&a, &b, &mut tiled_out, m, k, n).unwrap(),
            iters,
            rounds,
        );
        let old = best_ms(|| rowwise(&a, &b, &mut rowwise_out, m, k, n), iters, rounds);
        for (x, y) in tiled_out.iter().zip(&rowwise_out) {
            assert!(
                (x - y).abs() <= 1e-3 * x.abs().max(1.0),
                "mismatch at {m}x{k}x{n}: {x} vs {y}"
            );
        }
        let gflops = 2.0 * (m * k * n) as f64 / (tiled * 1e-3) / 1e9;
        println!(
            "{m}\t{k}\t{n}\t{tiled:.3}\t{old:.3}\t{:.2}x\t{gflops:.1}",
            old / tiled
        );
    }
}
