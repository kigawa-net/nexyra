//! `nexyra-autograd` の行演算の費用を測る（手動実行）。
//!
//! 変更前後の worktree に同じファイルを置いて交互に走らせると、
//! 借用化（`to_vec()` 除去）の効果が op 単位で分かる。
//!
//! ```text
//! cargo test --release -p nexyra-infer --test ops_bench -- --ignored --nocapture
//! ```

use std::time::Instant;

use nexyra_autograd::Graph;
use nexyra_backend_cpu::CpuBackend;
use nexyra_tensor::{Shape, Tensor};

fn leaf(g: &mut Graph, dims: &[usize]) -> nexyra_autograd::NodeId {
    let n: usize = dims.iter().product();
    g.leaf(
        Tensor::from_vec(Shape::new(dims.to_vec()).unwrap(), vec![0.01f32; n]).unwrap(),
        false,
    )
}

fn best<F: FnMut()>(mut f: F, rounds: usize) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..rounds {
        let s = Instant::now();
        f();
        b = b.min(s.elapsed().as_secs_f64() * 1e6);
    }
    b
}

#[test]
#[ignore = "manual benchmark of graph ops"]
fn ops_cost() {
    let be = CpuBackend::new();
    let mut g = Graph::new();

    // decode ステップ相当の形状。
    for (rows, cols) in [(8usize, 256usize), (64, 256)] {
        let x = leaf(&mut g, &[rows, cols]);
        let w = leaf(&mut g, &[cols]);
        let b = leaf(&mut g, &[cols]);
        let fixed = g.len();

        let rms = best(
            || {
                let _ = g.rms_norm(&be, x, w, 1e-5).unwrap();
                g.truncate(fixed);
            },
            64,
        );
        let lay = best(
            || {
                let _ = g.layer_norm(&be, x, w, b, 1e-5).unwrap();
                g.truncate(fixed);
            },
            64,
        );
        let badd = best(
            || {
                let _ = g.broadcast_add(&be, x, b).unwrap();
                g.truncate(fixed);
            },
            64,
        );
        let soft = best(
            || {
                let _ = g.softmax(&be, x, rows, cols).unwrap();
                g.truncate(fixed);
            },
            64,
        );
        let silu = best(
            || {
                let _ = g.silu(&be, x).unwrap();
                g.truncate(fixed);
            },
            64,
        );
        println!(
            "{rows}x{cols}: rms {rms:.2}us  layer {lay:.2}us  badd {badd:.2}us  softmax {soft:.2}us  silu {silu:.2}us"
        );
    }

    // 行引き（埋め込み）。
    let table = leaf(&mut g, &[4096, 256]);
    let fixed = g.len();
    let ids: Vec<u32> = (0..8).map(|i| (i * 13 + 1) as u32).collect();
    let gather = best(
        || {
            let _ = g.gather_rows(&be, table, &ids).unwrap();
            g.truncate(fixed);
        },
        64,
    );
    println!("gather_rows(4096x256 -> 8 rows): {gather:.2}us");
}
