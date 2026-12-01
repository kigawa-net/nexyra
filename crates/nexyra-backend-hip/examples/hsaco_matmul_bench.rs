//! 外部 HSACO の matmul を実行し、CPU と比較して GFLOP/s を表示する。
//!
//! ```text
//! cargo run --release -p nexyra-backend-hip --example hsaco_matmul_bench -- \
//!     kernels/hip/matmul_f32.hsaco [kernel_name]
//! ```
//!
//! カーネルの契約は `nexyra_backend_hip::MATMUL_CONTRACT`。HIP が無い環境や
//! カーネルが見つからない場合はメッセージを出して終了する。

use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use nexyra_backend_hip::Hip;

fn fill(len: usize, seed: u32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 9) as f32 / 4_194_304.0
                - 1.0
        })
        .collect()
}

fn cpu_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
        }
    }
    out
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: hsaco_matmul_bench <hsaco> [kernel]");
        return ExitCode::from(2);
    };
    let kernel = args.next().unwrap_or_else(|| "matmul_f32".to_string());
    let image = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) => {
            eprintln!("failed to read {path}: {e}");
            return ExitCode::from(1);
        }
    };
    let hip = match Hip::open() {
        Ok(hip) => hip,
        Err(e) => {
            eprintln!("HIP unavailable: {e}");
            return ExitCode::from(1);
        }
    };
    match hip.device_count() {
        Ok(0) => {
            eprintln!("HIP device not found");
            return ExitCode::from(1);
        }
        Ok(_) => {}
        Err(e) => {
            eprintln!("hipGetDeviceCount failed: {e}");
            return ExitCode::from(1);
        }
    }

    for size in [128usize, 256, 512] {
        let a = fill(size * size, 1);
        let b = fill(size * size, 2);
        // SAFETY: ファイルから読んだ HSACO を渡している。
        let warmup = unsafe { hip.matmul_hsaco(&image, &kernel, &a, &b, size, size, size) };
        let want = cpu_matmul(&a, &b, size, size, size);
        let got = match warmup {
            Ok(got) => got,
            Err(e) => {
                eprintln!("{size}x{size}x{size}: {e}");
                return ExitCode::from(1);
            }
        };
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        println!("{size}x{size}x{size}: max abs err {max_err:e}");

        let runs = 5;
        let flops = 2.0 * (size as f64).powi(3);
        for run in 0..runs {
            let start = Instant::now();
            // SAFETY: 上と同じ HSACO。
            let c = unsafe {
                hip.matmul_hsaco(
                    black_box(&image),
                    &kernel,
                    black_box(&a),
                    black_box(&b),
                    size,
                    size,
                    size,
                )
            };
            let secs = start.elapsed().as_secs_f64();
            match c {
                Ok(c) => {
                    black_box(&c);
                    println!(
                        "  run {run}: {:8.3} ms  {:8.2} GFLOP/s",
                        secs * 1e3,
                        flops / secs / 1e9
                    );
                }
                Err(e) => {
                    eprintln!("  run {run}: {e}");
                    break;
                }
            }
        }
    }
    ExitCode::SUCCESS
}
