//! XOR を 2 層 MLP（隠れ層 4・ReLU）と AdamW で学習する例。
//!
//! 実行: `cargo run -p nexyra-optimizer --example xor`

use nexyra_autograd::Graph;
use nexyra_backend_cpu::CpuBackend;
use nexyra_optimizer::{AdamW, Optimizer};
use nexyra_tensor::{Shape, Tensor};

fn tensor(dims: &[usize], data: Vec<f32>) -> Tensor {
    Tensor::from_vec(Shape::new(dims.to_vec()).unwrap(), data).unwrap()
}

/// 決定的な線形合同法。`[-scale, scale)` の一様乱数を返す。
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }
}

fn main() {
    const HIDDEN: usize = 4;
    let backend = CpuBackend::new();
    let mut rng = Lcg(42);
    let mut graph = Graph::new();

    // 第 3 列の定数 1 をバイアスとして使う（ブロードキャスト未対応のため）。
    let x = graph.leaf(
        tensor(
            &[4, 3],
            vec![0., 0., 1., 0., 1., 1., 1., 0., 1., 1., 1., 1.],
        ),
        false,
    );
    let target = graph.leaf(tensor(&[4, 1], vec![0., 1., 1., 0.]), false);

    let w1_init: Vec<f32> = (0..3 * HIDDEN)
        .map(|i| {
            if i >= 2 * HIDDEN {
                rng.next(0.5) + 0.5
            } else {
                rng.next(1.0)
            }
        })
        .collect();
    let w1 = graph.leaf(tensor(&[3, HIDDEN], w1_init), true);
    let w2 = graph.leaf(
        tensor(&[HIDDEN, 1], (0..HIDDEN).map(|_| rng.next(1.0)).collect()),
        true,
    );
    let fixed = graph.len();

    let mut optimizer = AdamW::new(0.02, 0.9, 0.999, 1e-8, 0.0).expect("valid hyperparameters");

    for step in 1..=4000 {
        graph.truncate(fixed);
        let hidden = graph.matmul(&backend, x, w1).expect("3x4 * 4x4");
        let activated = graph.relu(&backend, hidden).expect("relu");
        let output = graph.matmul(&backend, activated, w2).expect("4x4 * 4x1");
        let loss_node = graph.mse_loss(&backend, output, target).expect("mse loss");
        graph.backward(&backend, loss_node).expect("backward");
        optimizer
            .step(&mut graph, &[w1, w2])
            .expect("optimizer step");

        if step % 500 == 0 {
            let loss = graph.value(loss_node).expect("loss").to_vec()[0];
            println!("step {step:4}: loss = {loss:.6}");
        }
    }

    // 学習後の予測を 1 回だけ計算する。
    graph.truncate(fixed);
    let hidden = graph.matmul(&backend, x, w1).expect("forward");
    let activated = graph.relu(&backend, hidden).expect("forward");
    let output = graph.matmul(&backend, activated, w2).expect("forward");
    println!(
        "predictions = {:?}",
        graph.value(output).expect("forward").to_vec()
    );
}
