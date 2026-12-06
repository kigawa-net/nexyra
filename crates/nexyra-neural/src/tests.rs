use nexyra_backend_cpu::CpuBackend;
use nexyra_core::Error;

use super::*;

fn input(g: &mut Graph, seq: usize, hidden: usize, f: impl Fn(usize) -> f32) -> NodeId {
    let data = (0..seq * hidden).map(f).collect();
    g.leaf(tensor(&[seq, hidden], data).unwrap(), false)
}

fn vals(g: &Graph, id: NodeId) -> Vec<f32> {
    g.value(id).unwrap().to_vec()
}

#[test]
fn lcg_is_deterministic_and_in_range() {
    let (mut a, mut b) = (Lcg::new(7), Lcg::new(7));
    let xs: Vec<f32> = (0..1000).map(|_| a.next_f32()).collect();
    assert!(xs.iter().all(|v| (-1.0..1.0).contains(v)));
    assert!(xs.iter().copied().eq((0..1000).map(|_| b.next_f32())));
    assert_ne!(Lcg::new(1).next_f32(), Lcg::new(2).next_f32());
}

#[test]
fn linear_shape_and_determinism() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let l = Linear::init(&mut g, 4, 3, 42).unwrap();
    let l2 = Linear::init(&mut g, 4, 3, 42).unwrap();
    assert_eq!(vals(&g, l.weight()), vals(&g, l2.weight()));
    let x = input(&mut g, 5, 4, |i| i as f32 * 0.1);
    let y = l.forward(&mut g, &be, x).unwrap();
    assert_eq!(g.value(y).unwrap().shape().dims(), &[5, 3]);
    assert_eq!(l.params().len(), 2);
    // 入力次元の不一致は形状エラー
    let bad = input(&mut g, 5, 3, |_| 0.0);
    assert!(matches!(
        l.forward(&mut g, &be, bad),
        Err(Error::Shape { .. })
    ));
}

#[test]
fn embedding_and_range_error() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let e = Embedding::init(&mut g, 10, 6, 1).unwrap();
    let y = e.forward(&mut g, &be, &[3, 3, 9]).unwrap();
    assert_eq!(g.value(y).unwrap().shape().dims(), &[3, 6]);
    let v = vals(&g, y);
    assert_eq!(v[..6], v[6..12]);
    assert!(matches!(
        e.forward(&mut g, &be, &[10]),
        Err(Error::IndexOutOfBounds { .. })
    ));
}

#[test]
fn feed_forward_shape_and_inner_dim() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let ff = FeedForward::init(&mut g, 4, 3).unwrap();
    let x = input(&mut g, 2, 4, |i| i as f32 - 3.0);
    let y = ff.forward(&mut g, &be, x).unwrap();
    assert_eq!(g.value(y).unwrap().shape().dims(), &[2, 4]);
    assert_eq!(g.value(ff.up.weight()).unwrap().shape().dims(), &[4, 16]);
}

#[test]
fn attention_rejects_bad_heads() {
    let mut g = Graph::new();
    assert!(matches!(
        Attention::init(&mut g, 6, 4, true, 0),
        Err(Error::InvalidArgument { .. })
    ));
    assert!(Attention::init(&mut g, 6, 0, true, 0).is_err());
}

#[test]
fn attention_is_causal() {
    let be = CpuBackend::new();
    let (seq, hidden) = (5, 8);
    let mut g = Graph::new();
    let attn = Attention::init(&mut g, hidden, 2, true, 11).unwrap();
    assert_eq!((attn.num_heads(), attn.head_dim()), (2, 4));
    let base: Vec<f32> = (0..seq * hidden)
        .map(|i| ((i * 7) % 11) as f32 * 0.1 - 0.5)
        .collect();

    let x1 = g.leaf(tensor(&[seq, hidden], base.clone()).unwrap(), false);
    let y1 = attn.forward(&mut g, &be, x1).unwrap();

    // 最後のトークン（位置 4）だけ変える
    let mut changed = base;
    for v in &mut changed[(seq - 1) * hidden..] {
        *v += 3.0;
    }
    let x2 = g.leaf(tensor(&[seq, hidden], changed).unwrap(), false);
    let y2 = attn.forward(&mut g, &be, x2).unwrap();

    let (a, b) = (vals(&g, y1), vals(&g, y2));
    let past = (seq - 1) * hidden;
    for i in 0..past {
        assert!((a[i] - b[i]).abs() < 1e-5, "past output {i} changed");
    }
    assert!(
        a[past..]
            .iter()
            .zip(&b[past..])
            .any(|(p, q)| (p - q).abs() > 1e-4),
        "last position should change"
    );
}

#[test]
fn non_causal_attention_sees_future() {
    let be = CpuBackend::new();
    let (seq, hidden) = (3, 4);
    let mut g = Graph::new();
    let attn = Attention::init(&mut g, hidden, 2, false, 5).unwrap();
    let base: Vec<f32> = (0..seq * hidden).map(|i| i as f32 * 0.2 - 1.0).collect();
    let x1 = g.leaf(tensor(&[seq, hidden], base.clone()).unwrap(), false);
    let y1 = attn.forward(&mut g, &be, x1).unwrap();
    let mut changed = base;
    for v in &mut changed[(seq - 1) * hidden..] {
        *v += 3.0;
    }
    let x2 = g.leaf(tensor(&[seq, hidden], changed).unwrap(), false);
    let y2 = attn.forward(&mut g, &be, x2).unwrap();
    let (a, b) = (vals(&g, y1), vals(&g, y2));
    assert!(a[..hidden]
        .iter()
        .zip(&b[..hidden])
        .any(|(p, q)| (p - q).abs() > 1e-4));
}

#[test]
fn transformer_block_forward_and_backward() {
    let be = CpuBackend::new();
    let (seq, hidden) = (4, 8);
    let mut g = Graph::new();
    let block = TransformerBlock::init(&mut g, hidden, 2, true, 99).unwrap();
    let x = input(&mut g, seq, hidden, |i| ((i * 5) % 9) as f32 * 0.2 - 0.8);
    let y = block.forward(&mut g, &be, x).unwrap();
    assert_eq!(g.value(y).unwrap().shape().dims(), &[seq, hidden]);
    assert!(vals(&g, y).iter().all(|v| v.is_finite()));

    let loss = g.sum_all(&be, y).unwrap();
    g.backward(&be, loss).unwrap();
    let params = block.params();
    // norm 2 + attn (2 heads * 4 + bias) + ff 4
    assert_eq!(params.len(), 2 + 9 + 4);
    for p in params {
        let grad = g.grad(p).expect("parameter should receive a gradient");
        assert_eq!(grad.shape(), g.value(p).unwrap().shape());
        assert!(grad.to_vec().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn tiny_lm_loss_backward() {
    // Embedding → Block → cross_entropy まで勾配が流れる。
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let emb = Embedding::init(&mut g, 7, 8, 1).unwrap();
    let block = TransformerBlock::init(&mut g, 8, 2, true, 2).unwrap();
    let head = Linear::init(&mut g, 8, 7, 3).unwrap();
    let x = emb.forward(&mut g, &be, &[1, 2, 3, 4]).unwrap();
    let h = block.forward(&mut g, &be, x).unwrap();
    let logits = head.forward(&mut g, &be, h).unwrap();
    let loss = g.cross_entropy(&be, logits, &[2, 3, 4, 5]).unwrap();
    assert!(vals(&g, loss)[0].is_finite());
    g.backward(&be, loss).unwrap();
    for p in emb.params().into_iter().chain(head.params()) {
        assert!(g.grad(p).unwrap().to_vec().iter().all(|v| v.is_finite()));
    }
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{x} vs {y}");
    }
}

#[test]
fn block_forward_step_matches_full_forward() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let blk = TransformerBlock::init(&mut g, 8, 2, true, 5).unwrap();
    let f = |i: usize| ((i * 7 % 13) as f32 - 6.0) * 0.1;
    let x = input(&mut g, 5, 8, f);
    let full = blk.forward(&mut g, &be, x).unwrap();
    let full = vals(&g, full);
    let mut cache = blk.new_cache();
    let x1 = input(&mut g, 3, 8, f);
    let o1 = blk.forward_step(&mut g, &be, x1, &mut cache, 0).unwrap();
    assert_eq!(cache.len, 3);
    let x2 = input(&mut g, 2, 8, |i| f(i + 24));
    let o2 = blk.forward_step(&mut g, &be, x2, &mut cache, 3).unwrap();
    assert_eq!(
        (cache.len, cache.heads[0].len, cache.heads[1].k.floats()),
        (5, 5, 5 * 4)
    );
    let mut got = vals(&g, o1);
    got.extend(vals(&g, o2));
    close(&got, &full);
}

#[test]
fn forward_step_start_pos_mismatch_errors() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let blk = TransformerBlock::init(&mut g, 8, 2, true, 5).unwrap();
    let mut cache = blk.new_cache();
    let x = input(&mut g, 2, 8, |i| i as f32 * 0.1);
    assert!(matches!(
        blk.forward_step(&mut g, &be, x, &mut cache, 1),
        Err(Error::InvalidArgument { .. })
    ));
    assert_eq!(cache.len, 0);
}

#[test]
fn batched_batch1_matches_forward() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let blk = TransformerBlock::init(&mut g, 8, 2, true, 5).unwrap();
    let x = input(&mut g, 5, 8, |i| ((i * 7 % 13) as f32) * 0.1 - 0.5);
    let a = blk.forward(&mut g, &be, x).unwrap();
    let b = blk.forward_batched(&mut g, &be, x, 1, 5).unwrap();
    close(&vals(&g, b), &vals(&g, a));
}

#[test]
fn batched_matches_individual_and_isolates_samples() {
    let be = CpuBackend::new();
    let (hidden, seq) = (8, 5);
    let mut g = Graph::new();
    let blk = TransformerBlock::init(&mut g, hidden, 2, true, 5).unwrap();
    let f0 = |i: usize| ((i * 7 % 13) as f32) * 0.1 - 0.5;
    let f1 = |i: usize| ((i * 5 % 11) as f32) * 0.2 - 1.0;
    let x0 = input(&mut g, seq, hidden, f0);
    let x1 = input(&mut g, seq, hidden, f1);
    let e0 = blk.forward(&mut g, &be, x0).unwrap();
    let e1 = blk.forward(&mut g, &be, x1).unwrap();
    let mut expect = vals(&g, e0);
    expect.extend(vals(&g, e1));
    let both = input(&mut g, 2 * seq, hidden, |i| {
        if i < seq * hidden {
            f0(i)
        } else {
            f1(i - seq * hidden)
        }
    });
    let y = blk.forward_batched(&mut g, &be, both, 2, seq).unwrap();
    assert_eq!(g.value(y).unwrap().shape().dims(), &[2 * seq, hidden]);
    let y = vals(&g, y);
    close(&y, &expect);

    // サンプル 0 を変えてもサンプル 1 は変わらない
    let changed = input(&mut g, 2 * seq, hidden, |i| {
        if i < seq * hidden {
            f0(i) + 3.0
        } else {
            f1(i - seq * hidden)
        }
    });
    let y2 = blk.forward_batched(&mut g, &be, changed, 2, seq).unwrap();
    let y2 = vals(&g, y2);
    assert_eq!(&y2[seq * hidden..], &y[seq * hidden..]);
    assert_ne!(&y2[..seq * hidden], &y[..seq * hidden]);
}

#[test]
fn batched_errors() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let blk = TransformerBlock::init(&mut g, 8, 2, true, 5).unwrap();
    let x = input(&mut g, 6, 8, |_| 0.1);
    assert!(matches!(
        blk.forward_batched(&mut g, &be, x, 2, 4),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        blk.forward_batched(&mut g, &be, x, 0, 6),
        Err(Error::InvalidArgument { .. })
    ));
    assert!(matches!(
        blk.forward_batched(&mut g, &be, x, 6, 0),
        Err(Error::InvalidArgument { .. })
    ));
}
