//! 2 層 MLP（隠れ層 4・ReLU）で XOR を AdamW により学習する統合テスト。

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
        let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
        (u * 2.0 - 1.0) * scale
    }
}

#[test]
fn mlp_learns_xor() {
    const HIDDEN: usize = 4;
    let be = CpuBackend::new();
    let mut rng = Lcg(42);

    let mut g = Graph::new();
    // 第 3 列の定数 1 がバイアス項の役を果たす（ブロードキャスト未対応のため）。
    let x = g.leaf(
        tensor(
            &[4, 3],
            vec![0., 0., 1., 0., 1., 1., 1., 0., 1., 1., 1., 1.],
        ),
        false,
    );
    let target = g.leaf(tensor(&[4, 1], vec![0., 1., 1., 0.]), false);
    // 入力行は [-1, 1)、バイアス行（第 3 行）は [0, 1) で初期化する。
    // バイアスを正にしておくと、全ユニットが原点付近で dead ReLU になるのを避けられる。
    let w1_init: Vec<f32> = (0..3 * HIDDEN)
        .map(|i| {
            if i >= 2 * HIDDEN {
                rng.next(0.5) + 0.5
            } else {
                rng.next(1.0)
            }
        })
        .collect();
    let w1 = g.leaf(tensor(&[3, HIDDEN], w1_init), true);
    let w2 = g.leaf(
        tensor(&[HIDDEN, 1], (0..HIDDEN).map(|_| rng.next(1.0)).collect()),
        true,
    );
    let fixed = g.len();

    let mut opt = AdamW::new(0.02, 0.9, 0.999, 1e-8, 0.0).unwrap();
    let mut loss = f32::INFINITY;
    for _ in 0..4000 {
        g.truncate(fixed);
        let h = g.matmul(&be, x, w1).unwrap();
        let a = g.relu(&be, h).unwrap();
        let o = g.matmul(&be, a, w2).unwrap();
        let l = g.mse_loss(&be, o, target).unwrap();
        g.backward(&be, l).unwrap();
        loss = g.value(l).unwrap().to_vec()[0];
        opt.step(&mut g, &[w1, w2]).unwrap();
    }
    assert!(loss < 0.05, "final loss {loss}");
}
