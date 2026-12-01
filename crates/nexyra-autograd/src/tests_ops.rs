use nexyra_backend_cpu::CpuBackend;
use nexyra_core::Error;
use nexyra_tensor::{Shape, Tensor};

use super::*;

fn t(dims: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_slice(Shape::new(dims.to_vec()).unwrap(), data).unwrap()
}

fn grad_vec(g: &Graph, id: NodeId) -> Vec<f32> {
    g.grad(id).expect("grad").to_vec()
}

fn assert_close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "index {i}: {x} vs {y}");
    }
}

/// `build(params)` が返すスカラー損失について、解析勾配を中心差分と比べる。
fn numeric_check(params: &[f32], build: impl Fn(&[f32]) -> (Graph, NodeId, NodeId)) {
    let be = CpuBackend::new();
    let (mut g, p, root) = build(params);
    g.backward(&be, root).unwrap();
    let analytic = grad_vec(&g, p);
    let eps = 1e-2f32;
    for i in 0..params.len() {
        let (mut up, mut dn) = (params.to_vec(), params.to_vec());
        up[i] += eps;
        dn[i] -= eps;
        let f = |v: &[f32]| {
            let (g, _, r) = build(v);
            g.value(r).unwrap().to_vec()[0]
        };
        let numeric = (f(&up) - f(&dn)) / (2.0 * eps);
        let tol = 2e-2 * (1.0 + numeric.abs());
        assert!(
            (numeric - analytic[i]).abs() < tol,
            "param {i}: numeric {numeric} vs analytic {}",
            analytic[i]
        );
    }
}

/// `sum(y * c)` の損失ノードを作る（c は固定の係数）。
fn weighted_sum(g: &mut Graph, be: &CpuBackend, y: NodeId) -> NodeId {
    let n = g.value(y).unwrap().numel();
    let dims = g.value(y).unwrap().shape().dims().to_vec();
    let c: Vec<f32> = (0..n)
        .map(|i| 0.3 + 0.17 * (i as f32) - 0.05 * ((i * i) as f32 % 7.0))
        .collect();
    let cn = g.leaf(t(&dims, &c), false);
    let m = g.mul(be, y, cn).unwrap();
    g.sum_all(be, m).unwrap()
}

#[test]
fn scale_gradient() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[3], &[1., 2., 3.]), true);
    let y = g.scale(&be, x, 2.5).unwrap();
    assert_eq!(g.value(y).unwrap().to_vec(), vec![2.5, 5., 7.5]);
    let s = g.sum_all(&be, y).unwrap();
    g.backward(&be, s).unwrap();
    assert_eq!(grad_vec(&g, x), vec![2.5; 3]);
}

#[test]
fn broadcast_add_forward_and_grad() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 3], &[1., 2., 3., 4., 5., 6.]), true);
    let b = g.leaf(t(&[3], &[10., 20., 30.]), true);
    let y = g.broadcast_add(&be, a, b).unwrap();
    assert_eq!(
        g.value(y).unwrap().to_vec(),
        vec![11., 22., 33., 14., 25., 36.]
    );
    // 上流勾配を [1,2,3,4,5,6] にする: sum(y * c)
    let c = g.leaf(t(&[2, 3], &[1., 2., 3., 4., 5., 6.]), false);
    let m = g.mul(&be, y, c).unwrap();
    let s = g.sum_all(&be, m).unwrap();
    g.backward(&be, s).unwrap();
    assert_eq!(grad_vec(&g, a), vec![1., 2., 3., 4., 5., 6.]);
    assert_eq!(grad_vec(&g, b), vec![5., 7., 9.]);
}

#[test]
fn broadcast_add_rank3() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 2, 2], &[0.; 8]), true);
    let b = g.leaf(t(&[2], &[1., 2.]), true);
    let y = g.broadcast_add(&be, a, b).unwrap();
    assert_eq!(
        g.value(y).unwrap().to_vec(),
        vec![1., 2., 1., 2., 1., 2., 1., 2.]
    );
    let s = g.sum_all(&be, y).unwrap();
    g.backward(&be, s).unwrap();
    assert_eq!(grad_vec(&g, b), vec![4., 4.]);
}

#[test]
fn softmax_rows_sum_to_one_and_grad() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[2, 3], &[1., 2., 3., -1., 0., 1000.]), true);
    let y = g.softmax(&be, x, 2, 3).unwrap();
    let v = g.value(y).unwrap().to_vec();
    assert!(v.iter().all(|p| p.is_finite()));
    assert!((v[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!((v[3..].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    // sum(softmax) は定数 → 勾配はほぼ 0
    let s = g.sum_all(&be, y).unwrap();
    g.backward(&be, s).unwrap();
    assert!(grad_vec(&g, x).iter().all(|d| d.abs() < 1e-5));
}

#[test]
fn softmax_hand_gradient() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[1, 2], &[0., 0.]), true);
    let y = g.softmax(&be, x, 1, 2).unwrap();
    let c = g.leaf(t(&[1, 2], &[1., 0.]), false);
    let m = g.mul(&be, y, c).unwrap();
    let s = g.sum_all(&be, m).unwrap();
    g.backward(&be, s).unwrap();
    // y = [.5,.5], g=[1,0]; dot=.5; dx = y*(g-dot) = [.25, -.25]
    assert_close(&grad_vec(&g, x), &[0.25, -0.25], 1e-6);
}

#[test]
fn softmax_numeric() {
    let be = CpuBackend::new();
    numeric_check(&[0.5, -1.0, 2.0, 0.1, 0.3, -0.7], |p| {
        let mut g = Graph::new();
        let x = g.leaf(t(&[2, 3], p), true);
        let y = g.softmax(&be, x, 2, 3).unwrap();
        let l = weighted_sum(&mut g, &be, y);
        (g, x, l)
    });
}

#[test]
fn rms_norm_forward_and_numeric() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[1, 2], &[3., 4.]), true);
    let w = g.leaf(t(&[2], &[1., 2.]), true);
    let y = g.rms_norm(&be, x, w, 0.0).unwrap();
    // mean(x^2)=12.5, inv=1/sqrt(12.5)
    let inv = 1.0 / 12.5f32.sqrt();
    assert_close(&g.value(y).unwrap().to_vec(), &[3. * inv, 8. * inv], 1e-5);

    let xs = [0.5f32, -1.0, 2.0, 0.1, 0.3, -0.7];
    numeric_check(&xs, |p| {
        let mut g = Graph::new();
        let x = g.leaf(t(&[2, 3], p), true);
        let w = g.leaf(t(&[3], &[0.9, -0.4, 1.3]), true);
        let y = g.rms_norm(&be, x, w, 1e-5).unwrap();
        let l = weighted_sum(&mut g, &be, y);
        (g, x, l)
    });
    numeric_check(&[0.9, -0.4, 1.3], |p| {
        let mut g = Graph::new();
        let x = g.leaf(t(&[2, 3], &xs), true);
        let w = g.leaf(t(&[3], p), true);
        let y = g.rms_norm(&be, x, w, 1e-5).unwrap();
        let l = weighted_sum(&mut g, &be, y);
        (g, w, l)
    });
}

#[test]
fn layer_norm_numeric_all_inputs() {
    let be = CpuBackend::new();
    let xs = [0.5f32, -1.0, 2.0, 0.1, 0.3, -0.7];
    let ws = [0.9f32, -0.4, 1.3];
    let bs = [0.2f32, 0.1, -0.3];
    numeric_check(&xs, |p| {
        let mut g = Graph::new();
        let x = g.leaf(t(&[2, 3], p), true);
        let w = g.leaf(t(&[3], &ws), true);
        let b = g.leaf(t(&[3], &bs), true);
        let y = g.layer_norm(&be, x, w, b, 1e-5).unwrap();
        let l = weighted_sum(&mut g, &be, y);
        (g, x, l)
    });
    numeric_check(&ws, |p| {
        let mut g = Graph::new();
        let x = g.leaf(t(&[2, 3], &xs), true);
        let w = g.leaf(t(&[3], p), true);
        let b = g.leaf(t(&[3], &bs), true);
        let y = g.layer_norm(&be, x, w, b, 1e-5).unwrap();
        let l = weighted_sum(&mut g, &be, y);
        (g, w, l)
    });
    // bias の勾配は列ごとの上流勾配の和
    let mut g = Graph::new();
    let x = g.leaf(t(&[2, 3], &xs), true);
    let w = g.leaf(t(&[3], &ws), true);
    let b = g.leaf(t(&[3], &bs), true);
    let y = g.layer_norm(&be, x, w, b, 1e-5).unwrap();
    let s = g.sum_all(&be, y).unwrap();
    g.backward(&be, s).unwrap();
    assert_eq!(grad_vec(&g, b), vec![2., 2., 2.]);
}

#[test]
fn gather_rows_scatter_add() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let table = g.leaf(t(&[3, 2], &[1., 2., 3., 4., 5., 6.]), true);
    let y = g.gather_rows(&be, table, &[2, 0, 2]).unwrap();
    assert_eq!(g.value(y).unwrap().shape().dims(), &[3, 2]);
    assert_eq!(g.value(y).unwrap().to_vec(), vec![5., 6., 1., 2., 5., 6.]);
    let s = g.sum_all(&be, y).unwrap();
    g.backward(&be, s).unwrap();
    // 行 2 は 2 回、行 0 は 1 回、行 1 は 0 回
    assert_eq!(grad_vec(&g, table), vec![1., 1., 0., 0., 2., 2.]);
}

#[test]
fn silu_value_and_numeric() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[0., 1.]), true);
    let y = g.silu(&be, x).unwrap();
    let s1 = 1.0 / (1.0 + (-1.0f32).exp());
    assert_close(&g.value(y).unwrap().to_vec(), &[0., s1], 1e-6);
    let sum = g.sum_all(&be, y).unwrap();
    g.backward(&be, sum).unwrap();
    // x=0: s=.5 → 0.5 ; x=1: s + s(1-s)
    assert_close(&grad_vec(&g, x), &[0.5, s1 + s1 * (1.0 - s1)], 1e-5);
    numeric_check(&[-2.0, -0.5, 0.0, 0.7, 3.0], |p| {
        let mut g = Graph::new();
        let x = g.leaf(t(&[5], p), true);
        let y = g.silu(&be, x).unwrap();
        let l = weighted_sum(&mut g, &be, y);
        (g, x, l)
    });
}

#[test]
fn cross_entropy_value_and_gradient() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[2, 2], &[0., 0., 1000., 0.]), true);
    let l = g.cross_entropy(&be, x, &[1, 0]).unwrap();
    // 行 0: ln2, 行 1: ≈0（大きな値でも安定）
    let v = g.value(l).unwrap().to_vec()[0];
    assert!((v - 2.0f32.ln() / 2.0).abs() < 1e-5, "{v}");
    assert_eq!(g.value(l).unwrap().shape().rank(), 0);
    g.backward(&be, l).unwrap();
    // (softmax - onehot) / rows
    assert_close(&grad_vec(&g, x), &[0.25, -0.25, 0.0, 0.0], 1e-5);
}

#[test]
fn cross_entropy_numeric() {
    let be = CpuBackend::new();
    numeric_check(&[0.5, -1.0, 2.0, 0.1, 0.3, -0.7], |p| {
        let mut g = Graph::new();
        let x = g.leaf(t(&[2, 3], p), true);
        let l = g.cross_entropy(&be, x, &[2, 0]).unwrap();
        (g, x, l)
    });
}

#[test]
fn new_op_errors() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 3], &[0.; 6]), true);
    let bias2 = g.leaf(t(&[2], &[0.; 2]), true);
    let w3 = g.leaf(t(&[3], &[0.; 3]), true);
    let v = g.leaf(t(&[3], &[0.; 3]), true);
    let before = g.len();
    assert!(matches!(
        g.broadcast_add(&be, a, bias2),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(g.softmax(&be, a, 2, 2), Err(Error::Shape { .. })));
    assert!(matches!(
        g.rms_norm(&be, a, bias2, 1e-5),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        g.rms_norm(&be, v, w3, 1e-5),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        g.layer_norm(&be, a, w3, bias2, 1e-5),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        g.gather_rows(&be, a, &[2]),
        Err(Error::IndexOutOfBounds { index: 2, len: 2 })
    ));
    assert!(matches!(
        g.cross_entropy(&be, a, &[0]),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        g.cross_entropy(&be, a, &[0, 3]),
        Err(Error::IndexOutOfBounds { index: 3, len: 3 })
    ));
    assert_eq!(g.len(), before);
}

#[test]
fn truncate_drops_aux() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[1, 2], &[0., 1.]), true);
    let n = g.len();
    let l = g.cross_entropy(&be, x, &[1]).unwrap();
    g.truncate(n);
    // 再利用された NodeId で別の演算を作っても古い補助情報に影響されない
    let y = g.scale(&be, x, 3.0).unwrap();
    assert_eq!(l, y);
    let s = g.sum_all(&be, y).unwrap();
    g.backward(&be, s).unwrap();
    assert_eq!(grad_vec(&g, x), vec![3., 3.]);
}

#[test]
fn scatter_add_rows_forward_and_grad() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let base = g.leaf(t(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), true);
    let src = g.leaf(t(&[3, 2], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]), true);
    let out = g.scatter_add_rows(&be, base, &[0, 2, 0], src).unwrap();
    // 行 0 に 2 回加算される。
    assert_eq!(
        g.value(out).unwrap().to_vec(),
        vec![61.0, 82.0, 3.0, 4.0, 35.0, 46.0]
    );

    let c = g.leaf(t(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), false);
    let weighted = g.mul(&be, out, c).unwrap();
    let loss = g.sum_all(&be, weighted).unwrap();
    g.backward(&be, loss).unwrap();
    // base へは上流の勾配そのまま。
    assert_eq!(grad_vec(&g, base), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    // src へは indices 行の gather。
    assert_eq!(grad_vec(&g, src), vec![1.0, 2.0, 5.0, 6.0, 1.0, 2.0]);
}

#[test]
fn scatter_add_rows_rejects_bad_shapes() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let base = g.leaf(t(&[2, 2], &[0.0; 4]), false);
    let src = g.leaf(t(&[3, 2], &[0.0; 6]), false);
    // src の行数と indices が違う。
    assert!(g.scatter_add_rows(&be, base, &[0, 1], src).is_err());
    // 列数が違う。
    let narrow = g.leaf(t(&[1, 1], &[0.0]), false);
    assert!(g.scatter_add_rows(&be, base, &[0], narrow).is_err());
    // 範囲外。
    let one = g.leaf(t(&[1, 2], &[0.0; 2]), false);
    assert!(matches!(
        g.scatter_add_rows(&be, base, &[2], one),
        Err(Error::IndexOutOfBounds { .. })
    ));
}
