//! `add` と `add_vec4` の比較ベンチマーク。
//!
//! `cargo run --release -p nexyra-backend-vulkan --example add_vec4_bench`
//!
//! メモリ帯域が支配的なので差は小さいことが多い。同じバッファ・同じデータで
//! 交互に計測し、1 回あたりの時間を表示する。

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
    let be = match VulkanBackend::new() {
        Ok(be) => be,
        Err(e) => {
            eprintln!("Vulkan unavailable: {e}");
            return;
        }
    };
    println!("device: {}", be.device_info().name);
    for len in [1024usize, 65_536, 1_048_576, 4_000_000] {
        let a = fill(len, 1);
        let b = fill(len, 2);
        black_box(be.add(&a, &b).unwrap());
        black_box(be.add_vec4(&a, &b).unwrap());
        let runs = 10;

        let mut scalar = 0.0f64;
        let mut vector = 0.0f64;
        for _ in 0..runs {
            let start = Instant::now();
            black_box(be.add(black_box(&a), black_box(&b)).unwrap());
            scalar += start.elapsed().as_secs_f64();

            let start = Instant::now();
            black_box(be.add_vec4(black_box(&a), black_box(&b)).unwrap());
            vector += start.elapsed().as_secs_f64();
        }
        let scalar = scalar / runs as f64;
        let vector = vector / runs as f64;
        println!(
            "len {len:>9}: add {:8.3} ms ({:6.2} GB/s)  add_vec4 {:8.3} ms ({:6.2} GB/s)  x{:.3}",
            scalar * 1e3,
            3.0 * len as f64 * 4.0 / scalar / 1e9,
            vector * 1e3,
            3.0 * len as f64 * 4.0 / vector / 1e9,
            scalar / vector
        );
    }
}
