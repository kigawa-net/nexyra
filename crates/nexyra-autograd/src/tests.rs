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

#[test]
fn square_derivative() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[], &[3.0]), true);
    let y = g.mul(&be, x, x).unwrap();
    assert_eq!(g.value(y).unwrap().to_vec(), vec![9.0]);
    g.backward(&be, y).unwrap();
    // 同じノードへ 2 経路: dy/dx = x + x = 6
    assert_eq!(grad_vec(&g, x), vec![6.0]);
}

#[test]
fn matmul_gradients() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 3], &[1., 2., 3., 4., 5., 6.]), true);
    let b = g.leaf(t(&[3, 2], &[1., 0., 0., 1., 1., 1.]), true);
    let c = g.matmul(&be, a, b).unwrap();
    assert_eq!(g.value(c).unwrap().to_vec(), vec![4., 5., 10., 11.]);
    let s = g.sum_all(&be, c).unwrap();
    g.backward(&be, s).unwrap();
    // dA = 1 * B^T → 各行 [row sums of B] = [1, 1, 2]
    assert_eq!(grad_vec(&g, a), vec![1., 1., 2., 1., 1., 2.]);
    // dB = A^T * 1 → 各列 [col sums of A]: [5,7,9] を 2 列ぶん
    assert_eq!(grad_vec(&g, b), vec![5., 5., 7., 7., 9., 9.]);
    assert_eq!(g.grad(a).unwrap().shape().dims(), &[2, 3]);
}

#[test]
fn relu_mask() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[4], &[-1., 0., 2., 3.]), true);
    let r = g.relu(&be, x).unwrap();
    let w = g.leaf(t(&[4], &[10., 10., 5., 7.]), false);
    let m = g.mul(&be, r, w).unwrap();
    let s = g.sum_all(&be, m).unwrap();
    g.backward(&be, s).unwrap();
    assert_eq!(grad_vec(&g, x), vec![0., 0., 5., 7.]);
    // requires_grad=false の葉には勾配が付かない
    assert!(g.grad(w).is_none());
}

#[test]
fn multi_path_accumulates() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[1., 2.]), true);
    let a = g.add(&be, x, x).unwrap(); // 2x
    let b = g.sub(&be, a, x).unwrap(); // x
    let c = g.mul(&be, a, b).unwrap(); // 2x^2
    let s = g.sum_all(&be, c).unwrap();
    g.backward(&be, s).unwrap();
    // d/dx 2x^2 = 4x
    assert_eq!(grad_vec(&g, x), vec![4., 8.]);
}

#[test]
fn transpose_and_mse() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[2, 2], &[1., 2., 3., 4.]), true);
    let xt = g.transpose(&be, x).unwrap();
    assert_eq!(g.value(xt).unwrap().to_vec(), vec![1., 3., 2., 4.]);
    let target = g.leaf(t(&[2, 2], &[1., 1., 1., 1.]), false);
    let l = g.mse_loss(&be, xt, target).unwrap();
    // mean([0,4,1,9]) = 3.5
    assert_eq!(g.value(l).unwrap().to_vec(), vec![3.5]);
    assert_eq!(g.value(l).unwrap().shape().rank(), 0);
    g.backward(&be, l).unwrap();
    // dL/dxt = 2(xt-t)/4 = [0, 1, 0.5, 1.5]; 転置して戻す
    assert_eq!(grad_vec(&g, x), vec![0., 0.5, 1., 1.5]);
}

#[test]
fn shape_errors() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 3], &[0.; 6]), true);
    let b = g.leaf(t(&[2, 2], &[0.; 4]), true);
    let v = g.leaf(t(&[3], &[0.; 3]), true);
    assert!(matches!(g.add(&be, a, b), Err(Error::Shape { .. })));
    assert!(matches!(g.mul(&be, a, b), Err(Error::Shape { .. })));
    assert!(matches!(g.matmul(&be, a, b), Err(Error::Shape { .. })));
    assert!(matches!(g.matmul(&be, a, v), Err(Error::Shape { .. })));
    assert!(matches!(g.transpose(&be, v), Err(Error::Shape { .. })));
    assert!(matches!(g.mse_loss(&be, a, b), Err(Error::Shape { .. })));
    assert!(matches!(
        g.set_value(a, t(&[3, 2], &[0.; 6])),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        g.value(NodeId(99)),
        Err(Error::IndexOutOfBounds { .. })
    ));
    // 失敗した演算はノードを追加しない
    assert_eq!(g.len(), 3);
}

#[test]
fn backward_requires_grad_root_and_set_value() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[1], &[2.0]), false);
    let y = g.mul(&be, x, x).unwrap();
    assert!(g.backward(&be, y).is_err());
    let p = g.leaf(t(&[1], &[1.0]), true);
    g.set_value(p, t(&[1], &[5.0])).unwrap();
    assert_eq!(g.value(p).unwrap().to_vec(), vec![5.0]);
    assert!(matches!(
        g.set_value(y, t(&[1], &[0.0])),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn backward_resets_previous_grads_and_truncate() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[], &[2.0]), true);
    let y = g.mul(&be, x, x).unwrap();
    g.backward(&be, y).unwrap();
    g.backward(&be, y).unwrap();
    assert_eq!(grad_vec(&g, x), vec![4.0]); // 二重加算されない
    g.truncate(1);
    assert_eq!(g.len(), 1);
    assert!(g.grad(x).is_none());
}

#[test]
fn topo_order_only_reachable() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let a = g.leaf(t(&[1], &[1.0]), true);
    let unused = g.leaf(t(&[1], &[1.0]), true);
    let b = g.add(&be, a, a).unwrap();
    let order = g.topo_order(b).unwrap();
    assert_eq!(order, vec![a, b]);
    assert!(!order.contains(&unused));
}

/// 中心差分で `loss(params)` の勾配を数値的に求め、解析勾配と比べる。
#[test]
fn numeric_gradient_check() {
    let be = CpuBackend::new();
    let xs = [0.5f32, -1.0, 2.0, 1.5, 0.3, -0.7];
    let ws = [0.4f32, -0.8, 0.9, 0.2, -0.5, 0.7];
    let ts = [0.1f32, 0.9, -0.3, 0.6];
    // loss = mse(relu(X W) , T) + sum(relu(X W) * relu(X W))*0.1 ... を 2 層で
    let build = |w: &[f32]| -> (Graph, NodeId, NodeId) {
        let mut g = Graph::new();
        let x = g.leaf(t(&[2, 3], &xs), false);
        let wn = g.leaf(t(&[3, 2], w), true);
        let target = g.leaf(t(&[2, 2], &ts), false);
        let h = g.matmul(&be, x, wn).unwrap();
        let r = g.relu(&be, h).unwrap();
        let hh = g.mul(&be, r, r).unwrap();
        let s = g.sum_all(&be, hh).unwrap();
        let l = g.mse_loss(&be, r, target).unwrap();
        let s2 = g.mul(&be, s, l).unwrap();
        (g, wn, s2)
    };
    let (mut g, wn, root) = build(&ws);
    g.backward(&be, root).unwrap();
    let analytic = grad_vec(&g, wn);
    let eps = 1e-2f32;
    for i in 0..ws.len() {
        let (mut wp, mut wm) = (ws, ws);
        wp[i] += eps;
        wm[i] -= eps;
        let (gp, _, rp) = build(&wp);
        let (gm, _, rm) = build(&wm);
        let fp = gp.value(rp).unwrap().to_vec()[0];
        let fm = gm.value(rm).unwrap().to_vec()[0];
        let numeric = (fp - fm) / (2.0 * eps);
        let tol = 1e-2 * (1.0 + numeric.abs());
        assert!(
            (numeric - analytic[i]).abs() < tol,
            "param {i}: numeric {numeric} vs analytic {}",
            analytic[i]
        );
    }
}

#[test]
fn two_layer_mlp_forward_backward() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let x = g.leaf(t(&[4, 2], &[0., 0., 0., 1., 1., 0., 1., 1.]), false);
    let w1 = g.leaf(t(&[2, 3], &[0.5, -0.5, 0.3, 0.2, 0.8, -0.1]), true);
    let w2 = g.leaf(t(&[3, 1], &[0.7, -0.2, 0.4]), true);
    let y = g.leaf(t(&[4, 1], &[0., 1., 1., 0.]), false);
    let h = g.matmul(&be, x, w1).unwrap();
    let a = g.relu(&be, h).unwrap();
    let o = g.matmul(&be, a, w2).unwrap();
    let l = g.mse_loss(&be, o, y).unwrap();
    g.backward(&be, l).unwrap();
    assert_eq!(g.value(o).unwrap().shape().dims(), &[4, 1]);
    assert_eq!(g.grad(w1).unwrap().shape().dims(), &[2, 3]);
    assert_eq!(g.grad(w2).unwrap().shape().dims(), &[3, 1]);
    assert!(g.grad(x).is_none());
    assert!(g.grad(w1).unwrap().to_vec().iter().any(|v| *v != 0.0));
}
