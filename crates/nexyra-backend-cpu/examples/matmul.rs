//! CPU バックエンドでの行列積と活性化の例。
//!
//! 実行: `cargo run -p nexyra-backend-cpu --example matmul`

use nexyra_backend_cpu::CpuBackend;
use nexyra_compute::Backend;

fn main() {
    let backend = CpuBackend::new();

    // [2, 3] * [3, 2] = [2, 2]
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut out = [0.0; 4];
    backend
        .matmul(&a, &b, &mut out, 2, 3, 2)
        .expect("matching shapes");
    println!("matmul = {out:?}");

    let mut activated = [0.0; 4];
    backend
        .relu(&[-1.0, 0.0, 2.0, -3.0], &mut activated)
        .expect("matching lengths");
    println!("relu = {activated:?}");

    let mut probabilities = [0.0; 3];
    backend
        .softmax(&[1.0, 2.0, 3.0], &mut probabilities, 1, 3)
        .expect("matching lengths");
    println!("softmax = {probabilities:?}");
}
