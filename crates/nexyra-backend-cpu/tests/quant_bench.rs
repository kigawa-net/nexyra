//! 量子化行列積（`x[m,k] × w[n,k] → i32`）を、現在のスカラー実装と
//! AVX2 の `dot` で比べる（手動）。
//!
//! 推論で使われる `CpuQuantizedMatmul::matmul_i8` は `nexyra-compute` の
//! スカラー三重ループで、`nexyra-backend-cpu` の AVX2 カーネルは
//! `examples/int8_bench` だけから使われている。重みは `[n, k]`（出力行が
//! 連続）なので、転置なしでそのまま `dot` を呼べる。
//!
//! ```text
//! cargo test --release -p nexyra-backend-cpu --test quant_bench -- --ignored --nocapture
//! ```

use std::time::Instant;

use nexyra_backend_cpu::{int8, CpuBackend};
use nexyra_compute::{CpuQuantizedMatmul, QuantizedMatmul};

fn rand_i8(len: usize, seed: u32) -> Vec<i8> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 16) as i8
        })
        .collect()
}

/// AVX2 の `dot` を `(t, r)` ごとに呼ぶ版（重みは `[n, k]` が連続）。
fn matmul_avx2(x: &[i8], w: &[i8], m: usize, k: usize, n: usize) -> Vec<i32> {
    let mut out = vec![0i32; m * n];
    for t in 0..m {
        let xrow = &x[t * k..(t + 1) * k];
        for r in 0..n {
            let wrow = &w[r * k..(r + 1) * k];
            out[t * n + r] = int8::dot(xrow, wrow).expect("same length");
        }
    }
    out
}

fn compare(m: usize, k: usize, n: usize, rounds: usize) {
    let x = rand_i8(m * k, 0x1234 + m as u32);
    let w = rand_i8(n * k, 0x5678 + n as u32);
    let be = CpuQuantizedMatmul;

    // 正しいこと（スカラー参照）。
    let mut expect = vec![0i32; m * n];
    for t in 0..m {
        for r in 0..n {
            let mut acc = 0i32;
            for c in 0..k {
                acc += i32::from(x[t * k + c]) * i32::from(w[r * k + c]);
            }
            expect[t * n + r] = acc;
        }
    }
    let got = matmul_avx2(&x, &w, m, k, n);
    assert_eq!(expect, got, "avx2 {m}x{k}x{n}");

    let mut t_base = f64::MAX;
    let mut t_avx = f64::MAX;
    for round in 0..rounds {
        // 順番を回転して位置バイアスを消す。
        let run_base = || {
            let t = Instant::now();
            let out = be.matmul_i8(&x, &w, m, k, n).expect("base");
            let dt = t.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(out);
            dt
        };
        let run_avx = || {
            let t = Instant::now();
            let out = matmul_avx2(&x, &w, m, k, n);
            let dt = t.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(out);
            dt
        };
        if round % 2 == 0 {
            t_base = t_base.min(run_base());
            t_avx = t_avx.min(run_avx());
        } else {
            t_avx = t_avx.min(run_avx());
            t_base = t_base.min(run_base());
        }
    }
    println!(
        "m={m}\tk={k}\tn={n}\tscalar={t_base:.3}us\tavx2={t_avx:.3}us\t{:.2}x",
        t_base / t_avx
    );
}

/// パック済み INT4 をあらかじめ展開した重みで計算する（アンパック費用を除いた上限）。
fn matmul_i4_dot_only(x: &[i8], plain: &[i8], m: usize, k: usize, n: usize) -> Vec<i32> {
    let mut out = vec![0i32; m * n];
    for t in 0..m {
        let xrow = &x[t * k..(t + 1) * k];
        for r in 0..n {
            out[t * n + r] = int8::dot(xrow, &plain[r * k..(r + 1) * k]).expect("same length");
        }
    }
    out
}

/// INT4: 現在の実装（行ごとに展開 + AVX2 `dot`）と、先に全体展開した版を比べる。
fn compare_i4(m: usize, k: usize, n: usize, rounds: usize) {
    let x = rand_i8(m * k, 0x4321 + m as u32);
    let plain: Vec<i8> = (0..n * k).map(|i| (i % 9) as i8 - 4).collect();
    let mut packed = vec![0u8; (n * k).div_ceil(2)];
    for (i, &v) in plain.iter().enumerate() {
        let byte = v as u8 & 0x0f;
        if i % 2 == 0 {
            packed[i / 2] |= byte;
        } else {
            packed[i / 2] |= byte << 4;
        }
    }
    let be = CpuBackend::new();
    let expect = matmul_i4_dot_only(&x, &plain, m, k, n);
    assert_eq!(
        be.matmul_i4_packed(&x, &packed, m, k, n).expect("i4"),
        expect,
        "i4 {m}x{k}x{n}"
    );

    let mut t_impl = f64::MAX;
    let mut t_pre = f64::MAX;
    for round in 0..rounds {
        let run_impl = || {
            let t = Instant::now();
            let out = be.matmul_i4_packed(&x, &packed, m, k, n).expect("i4");
            let dt = t.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(out);
            dt
        };
        let run_pre = || {
            let t = Instant::now();
            let out = matmul_i4_dot_only(&x, &plain, m, k, n);
            let dt = t.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(out);
            dt
        };
        if round % 2 == 0 {
            t_impl = t_impl.min(run_impl());
            t_pre = t_pre.min(run_pre());
        } else {
            t_pre = t_pre.min(run_pre());
            t_impl = t_impl.min(run_impl());
        }
    }
    println!(
        "i4 m={m}\tk={k}\tn={n}\timpl={t_impl:.3}us\tdot_only={t_pre:.3}us\tunpack={:.3}us",
        t_impl - t_pre
    );
}

#[test]
#[ignore = "manual benchmark of the quantized matmul"]
fn quant_bench() {
    println!("shape\tscalar\tavx2\t倍率");
    for &(m, k, n) in &[
        (1usize, 1024usize, 256usize), // FFN down
        (1, 256, 1024),                // FFN up
        (1, 256, 2048),                // LM head
        (1, 256, 32),                  // q/k/v 射影
        (1, 32, 256),                  // 出力射影
        (1, 256, 256),
        (8, 256, 1024), // batch 8
        (8, 256, 32),
    ] {
        compare(m, k, n, 32);
    }
    for &(m, k, n) in &[
        (1usize, 1024usize, 256usize),
        (1, 256, 1024),
        (1, 256, 2048),
    ] {
        compare_i4(m, k, n, 32);
    }
}
