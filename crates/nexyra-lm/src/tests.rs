use std::collections::HashSet;

use nexyra_backend_cpu::CpuBackend;
use nexyra_backend_vulkan::VulkanBackend;

use super::*;

fn setup(tie: bool) -> (Graph, TransformerLm) {
    let mut g = Graph::new();
    let mut c = LmConfig::tiny(20);
    c.tie_embeddings = tie;
    let lm = TransformerLm::init(&mut g, c, 7).unwrap();
    (g, lm)
}

fn count(g: &Graph, ids: &[NodeId]) -> usize {
    ids.iter().map(|&i| g.value(i).unwrap().numel()).sum()
}

#[test]
fn config_validation() {
    assert!(LmConfig::tiny(10).validate().is_ok());
    let t = LmConfig::tiny(10);
    for c in [
        LmConfig {
            vocab_size: 0,
            ..t.clone()
        },
        LmConfig {
            hidden_size: 0,
            ..t.clone()
        },
        LmConfig {
            num_layers: 0,
            ..t.clone()
        },
        LmConfig {
            num_heads: 0,
            ..t.clone()
        },
        LmConfig {
            num_heads: 5,
            ..t.clone()
        },
        LmConfig {
            max_seq_len: 0,
            ..t.clone()
        },
        LmConfig {
            rms_eps: 0.0,
            ..t.clone()
        },
    ] {
        assert!(matches!(c.validate(), Err(Error::InvalidArgument { .. })));
        assert!(TransformerLm::init(&mut Graph::new(), c, 1).is_err());
    }
}

#[test]
fn forward_shape() {
    let be = CpuBackend::new();
    let (mut g, lm) = setup(false);
    let y = lm.forward(&mut g, &be, &[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(g.value(y).unwrap().shape().dims(), &[5, 20]);
    let (mut g, lm) = setup(true);
    let y = lm.forward(&mut g, &be, &[1, 2, 3]).unwrap();
    assert_eq!(g.value(y).unwrap().shape().dims(), &[3, 20]);
}

#[test]
fn causality() {
    let be = CpuBackend::new();
    for tie in [false, true] {
        let (mut g, lm) = setup(tie);
        let a = lm.forward(&mut g, &be, &[1, 2, 3, 4]).unwrap();
        let b = lm.forward(&mut g, &be, &[1, 2, 3, 9]).unwrap();
        let (va, vb) = (g.value(a).unwrap().to_vec(), g.value(b).unwrap().to_vec());
        assert_eq!(va[..60], vb[..60]);
        assert_ne!(va[60..], vb[60..]);
    }
}

#[test]
fn invalid_inputs() {
    let be = CpuBackend::new();
    let (mut g, lm) = setup(false);
    assert!(matches!(
        lm.forward(&mut g, &be, &[20]),
        Err(Error::IndexOutOfBounds { .. })
    ));
    assert!(lm.forward(&mut g, &be, &[]).is_err());
    assert!(lm.forward(&mut g, &be, &[0; 65]).is_err());
    assert!(lm.forward(&mut g, &be, &[0; 64]).is_ok());
}

#[test]
fn backward_gives_finite_grads_to_all_params() {
    let be = CpuBackend::new();
    for tie in [false, true] {
        let (mut g, lm) = setup(tie);
        let logits = lm.forward(&mut g, &be, &[1, 2, 3, 4]).unwrap();
        let loss = g.cross_entropy(&be, logits, &[2, 3, 4, 5]).unwrap();
        assert!(g.value(loss).unwrap().to_vec()[0].is_finite());
        g.backward(&be, loss).unwrap();
        for (name, id) in lm.named_params(&g) {
            let grad = g.grad(id).unwrap_or_else(|| panic!("no grad: {name}"));
            assert!(grad.to_vec().iter().all(|v| v.is_finite()), "{name}");
        }
    }
}

#[test]
fn tie_embeddings_param_count() {
    let (g1, untied) = setup(false);
    let (g2, tied) = setup(true);
    let (p1, p2) = (untied.params(), tied.params());
    assert_eq!(p1.len(), p2.len() + 1);
    assert_eq!(count(&g1, &p1), count(&g2, &p2) + 32 * 20);
    // 手計算: emb + pos_table + blocks + final_norm (+ head)
    let h = 32;
    let block =
        2 * h + 4 * (3 * h * (h / 4) + (h / 4) * h) + h + (h * 4 * h + 4 * h) + (4 * h * h + h);
    let pos = 64 * h;
    assert_eq!(count(&g2, &p2), 20 * h + pos + 2 * block + h);
}

#[test]
fn named_params_unique_and_match_params() {
    for tie in [false, true] {
        let (g, lm) = setup(tie);
        let named = lm.named_params(&g);
        let names: HashSet<_> = named.iter().map(|(n, _)| n.clone()).collect();
        assert_eq!(names.len(), named.len());
        let ids: Vec<_> = named.iter().map(|(_, i)| *i).collect();
        assert_eq!(ids, lm.params());
        assert_eq!(ids.iter().collect::<HashSet<_>>().len(), ids.len());
        assert_eq!(names.contains("head"), !tie);
        assert!(names.contains("pos_table"));
    }
}

/// 位置テーブルを書き換えると、その位置以降の logits だけが変わる。
#[test]
fn pos_embedding_shifts_logits_from_its_position() {
    let be = CpuBackend::new();
    let (mut g, lm) = setup(false);
    let tokens = [1u32, 2, 3, 4];
    let base = lm.forward(&mut g, &be, &tokens).unwrap();
    let base_rows = g.value(base).unwrap().to_vec();
    let vocab = lm.config().vocab_size;
    let h = lm.config().hidden_size;
    let row = |rows: &[f32], i: usize| rows[i * vocab..(i + 1) * vocab].to_vec();

    let (name, id) = lm
        .named_params(&g)
        .into_iter()
        .find(|(n, _)| n == "pos_table")
        .unwrap();
    assert_eq!(name, "pos_table");
    let tensor = g.value(id).unwrap().clone();
    let mut values = tensor.to_vec();
    for v in &mut values[2 * h..3 * h] {
        *v = 0.5;
    }
    g.set_value(
        id,
        Tensor::from_vec(tensor.shape().clone(), values).unwrap(),
    )
    .unwrap();

    let after = lm.forward(&mut g, &be, &tokens).unwrap();
    let after_rows = g.value(after).unwrap().to_vec();
    // 位置 0〜1 はテーブル行 0〜1 を使うので不変
    assert_eq!(row(&base_rows, 0), row(&after_rows, 0));
    assert_eq!(row(&base_rows, 1), row(&after_rows, 1));
    // 位置 2 は書き換えた行を使うので変化する
    assert_ne!(row(&base_rows, 2), row(&after_rows, 2));
    assert_ne!(row(&base_rows, 3), row(&after_rows, 3));
}

/// ゼロ初期化の位置テーブルは forward 結果を変えない（warm-start 互換）。
#[test]
fn pos_table_starts_at_zero() {
    let (g, lm) = setup(false);
    let (_, id) = lm
        .named_params(&g)
        .into_iter()
        .find(|(n, _)| n == "pos_table")
        .unwrap();
    assert!(g.value(id).unwrap().to_vec().iter().all(|v| *v == 0.0));
}

#[test]
fn one_sgd_step_reduces_or_keeps_finite_loss() {
    let be = CpuBackend::new();
    let (mut g, lm) = setup(false);
    let (inp, tgt) = ([1u32, 2, 3, 4], [2u32, 3, 4, 5]);
    let params = lm.params();
    let loss_of = |g: &mut Graph| {
        let l = lm.forward(g, &be, &inp).unwrap();
        g.cross_entropy(&be, l, &tgt).unwrap()
    };
    let mark = g.len();
    let l0 = loss_of(&mut g);
    let before = g.value(l0).unwrap().to_vec()[0];
    g.backward(&be, l0).unwrap();
    for &p in &params {
        let w = g.value(p).unwrap();
        let gr = g.grad(p).unwrap().to_vec();
        let new: Vec<f32> = w
            .to_vec()
            .iter()
            .zip(&gr)
            .map(|(a, b)| a - 0.1 * b)
            .collect();
        let t = Tensor::from_vec(w.shape().clone(), new).unwrap();
        g.set_value(p, t).unwrap();
    }
    g.truncate(mark);
    g.zero_grad();
    let l1 = loss_of(&mut g);
    let after = g.value(l1).unwrap().to_vec()[0];
    assert!(before.is_finite() && after.is_finite());
    assert!(after < before, "{before} -> {after}");
}

#[test]
fn forward_with_vulkan_backend_matches_cpu() {
    if !VulkanBackend::is_available() {
        return;
    }
    let (mut g, lm) = setup(false);
    let tokens = [1u32, 3, 2, 5];
    let cpu_node = lm.forward(&mut g, &CpuBackend::new(), &tokens).unwrap();
    let cpu = g.value(cpu_node).unwrap().to_vec();
    let gpu_node = lm
        .forward(&mut g, &VulkanBackend::new().unwrap(), &tokens)
        .unwrap();
    let gpu = g.value(gpu_node).unwrap().to_vec();
    assert_eq!(cpu.len(), gpu.len());
    let max_diff = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-3, "max diff {max_diff}");
}

#[test]
fn forward_step_batch_matches_individual() {
    let (mut g, lm) = setup(false);
    let seqs = [[1u32, 3, 2, 5], [4, 5, 6, 7], [0, 2, 8, 9]];
    let vocab = lm.config().vocab_size;
    let mut wanted: Vec<Vec<Vec<f32>>> = vec![Vec::new(); seqs.len()];
    let mut caches: Vec<LmCache> = (0..seqs.len()).map(|_| lm.new_cache()).collect();
    for step in 0..seqs[0].len() {
        for (s, seq) in seqs.iter().enumerate() {
            let node = lm
                .forward_step(&mut g, &CpuBackend::new(), &[seq[step]], &mut caches[s])
                .unwrap();
            wanted[s].push(g.value(node).unwrap().to_vec());
        }
    }

    let mut cache = lm.new_batch_cache(seqs.len());
    assert_eq!(cache.batch(), seqs.len());
    for step in 0..seqs[0].len() {
        let tokens: Vec<u32> = seqs.iter().map(|seq| seq[step]).collect();
        let node = lm
            .forward_step_batch(&mut g, &CpuBackend::new(), &tokens, &mut cache)
            .unwrap();
        let got = g.value(node).unwrap().to_vec();
        assert_eq!(got.len(), seqs.len() * vocab);
        assert_eq!(cache.positions().len(), seqs.len());
        assert!(cache.positions().iter().all(|&len| len == step + 1));
        for s in 0..seqs.len() {
            let row = &got[s * vocab..(s + 1) * vocab];
            let want = &wanted[s][step];
            let max_diff = row
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "step {step} seq {s}: {max_diff}");
        }
    }
    cache.reset();
    assert!(cache.positions().iter().all(|&len| len == 0));
}

#[test]
fn forward_step_batch_rejects_bad_input_and_rolls_back() {
    let (mut g, lm) = setup(false);
    let be = CpuBackend::new();
    let mut cache = lm.new_batch_cache(2);
    lm.forward_step_batch(&mut g, &be, &[1, 2], &mut cache)
        .unwrap();
    let positions = cache.positions().to_vec();
    let k_len = cache.layers[0][0].heads[0].k.len();

    assert!(lm
        .forward_step_batch(&mut g, &be, &[1], &mut cache)
        .is_err());
    assert!(lm
        .forward_step_batch(&mut g, &be, &[1, 20], &mut cache)
        .is_err());
    assert_eq!(cache.positions(), positions);
    assert_eq!(cache.layers[0][0].heads[0].k.len(), k_len);

    // max_seq_len を超える。
    let mut long = lm.new_batch_cache(2);
    long.lens = vec![lm.config().max_seq_len, 0];
    assert!(lm
        .forward_step_batch(&mut g, &be, &[1, 2], &mut long)
        .is_err());
}

#[test]
fn batch_cache_retain_keeps_selected_sequences() {
    let (mut g, lm) = setup(false);
    let be = CpuBackend::new();
    let mut cache = lm.new_batch_cache(3);
    lm.forward_step_batch(&mut g, &be, &[1, 2, 3], &mut cache)
        .unwrap();
    let k0 = cache.layers[0][0].heads[0].k.clone();
    let k2 = cache.layers[0][2].heads[0].k.clone();
    cache.retain(&[0, 2]);
    assert_eq!(cache.batch(), 2);
    assert!(cache.positions().iter().all(|&len| len == 1));
    assert_eq!(cache.layers[0][0].heads[0].k, k0);
    assert_eq!(cache.layers[0][1].heads[0].k, k2);
    lm.forward_step_batch(&mut g, &be, &[4, 5], &mut cache)
        .unwrap();
    assert!(cache.positions().iter().all(|&len| len == 2));
}

#[test]
fn batch_cache_collects_removed_sequences() {
    let (mut g, lm) = setup(false);
    let be = CpuBackend::new();
    let mut cache = lm.new_batch_cache(3);
    lm.forward_step_batch(&mut g, &be, &[1, 2, 3], &mut cache)
        .unwrap();
    let k0 = cache.layers[0][0].heads[0].k.clone();
    let k1 = cache.layers[0][1].heads[0].k.clone();
    let k2 = cache.layers[0][2].heads[0].k.clone();
    let removed = cache.keep_and_collect_removed(&[1]);
    assert_eq!(cache.batch(), 1);
    assert_eq!(cache.layers[0][0].heads[0].k, k1);
    assert_eq!(removed.len(), 2);
    assert_eq!(removed[0].len, 1);
    assert_eq!(removed[0].layers[0].heads[0].k, k0);
    assert_eq!(removed[1].layers[0].heads[0].k, k2);
}

#[test]
fn kv_cache_pool_reuses_empty_caches() {
    let (mut g, lm) = setup(false);
    let be = CpuBackend::new();
    let mut pool = KvCachePool::new(2);
    let mut cache = LmCache {
        layers: pool.take(&lm),
        len: 0,
    };
    assert_eq!(pool.misses(), 1);
    assert_eq!(pool.hits(), 0);
    lm.forward_step(&mut g, &be, &[1, 2, 3], &mut cache)
        .unwrap();
    let capacity = cache.layers[0].heads[0].k.capacity();
    assert!(capacity >= 3);
    pool.give(cache.layers);
    assert_eq!(pool.free_len(), 1);

    let reused = pool.take(&lm);
    assert_eq!(pool.hits(), 1);
    assert_eq!(pool.misses(), 1);
    assert_eq!(reused.len(), lm.config().num_layers);
    assert!(reused[0].heads[0].k.capacity() >= capacity);
    assert!(reused.iter().all(|layer| layer.len == 0));
    assert!(reused
        .iter()
        .all(|layer| layer.heads.iter().all(|h| h.k.is_empty() && h.len == 0)));

    // 上限 0 なら戻しても保持しない。
    let mut no_reuse = KvCachePool::new(0);
    no_reuse.give(reused);
    assert_eq!(no_reuse.free_len(), 0);
}

#[test]
fn lm_cache_truncate_keeps_prefix() {
    let (mut g, lm) = setup(false);
    let be = CpuBackend::new();
    let fixed = g.len();
    let mut full_cache = lm.new_cache();
    let full_node = lm
        .forward_step(&mut g, &be, &[1, 2, 3, 4, 5], &mut full_cache)
        .unwrap();
    let full = g.value(full_node).unwrap().to_vec();
    g.truncate(fixed);

    let mut cache = lm.new_cache();
    lm.forward_step(&mut g, &be, &[1, 2, 3, 4], &mut cache)
        .unwrap();
    cache.truncate(2);
    assert_eq!(cache.len(), 2);
    assert!(cache.layers.iter().all(|layer| layer.len == 2));
    g.truncate(fixed);
    let node = lm
        .forward_step(&mut g, &be, &[3, 4, 5], &mut cache)
        .unwrap();
    let got = g.value(node).unwrap().to_vec();
    let vocab = lm.config().vocab_size;
    let rows = got.len() / vocab;
    assert_eq!(&got[(rows - 1) * vocab..], &full[4 * vocab..]);

    // 長さ以上に切り詰めても変わらない。
    cache.truncate(100);
    assert_eq!(cache.len(), 5);
}

fn cache_for(g: &mut Graph, lm: &TransformerLm, tokens: &[u32]) -> LmCache {
    let be = CpuBackend::new();
    let fixed = g.len();
    let mut cache = lm.new_cache();
    lm.forward_step(g, &be, tokens, &mut cache).unwrap();
    g.truncate(fixed);
    cache
}

#[test]
fn prefix_cache_takes_longest_and_evicts() {
    let (mut g, lm) = setup(false);
    let mut pc = PrefixCache::new(2);
    let c = cache_for(&mut g, &lm, &[1, 2, 3]);
    assert!(pc.insert(vec![1, 2, 3], c).is_none());
    assert_eq!(pc.len(), 1);

    let bytes_before = pc.bytes();
    let taken = pc.clone_longest(&[1, 2, 3, 4]).expect("prefix hit");
    assert_eq!(taken.len(), 3);
    assert_eq!(pc.hits(), 1);
    assert_eq!(pc.reused_tokens(), 3);
    // エントリは残る（同時リクエストが共有するため）。バイト会計も変わらない。
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.bytes(), bytes_before);
    assert!(bytes_before > 0);
    assert!(pc.clone_longest(&[9]).is_none());
    assert_eq!(pc.misses(), 1);
    // 2 回目も同じ cache が返る。
    assert_eq!(pc.clone_longest(&[1, 2, 3, 4]).unwrap().len(), 3);
    assert_eq!(pc.len(), 1);
    pc.clear();

    let a = cache_for(&mut g, &lm, &[1, 2]);
    let b = cache_for(&mut g, &lm, &[3, 4]);
    let c = cache_for(&mut g, &lm, &[5, 6]);
    assert!(pc.insert(vec![1, 2], a).is_none());
    assert!(pc.insert(vec![3, 4], b).is_none());
    let evicted = pc.insert(vec![5, 6], c).expect("oldest evicted");
    assert_eq!(evicted.len(), 2);
    assert_eq!(pc.len(), 2);

    // 同じキーの置き換えも古い cache を返す。
    let d = cache_for(&mut g, &lm, &[1, 2]);
    let replaced = pc.insert(vec![1, 2], d).expect("replaced");
    assert_eq!(replaced.len(), 2);
    assert_eq!(pc.len(), 2);
}

#[test]
fn prefix_cache_evicts_by_byte_budget() {
    let (mut g, lm) = setup(false);
    let probe_cache = cache_for(&mut g, &lm, &[1, 2, 3]);
    // 1 件分のバイト数を測り、その大きさを予算にする。
    let mut probe = PrefixCache::new(1);
    assert!(probe.insert(vec![1, 2, 3], probe_cache).is_none());
    let one = probe.bytes();
    assert!(one > 0);

    // エントリ数には余裕があっても、バイト予算を超えたら古い順に追い出す。
    let mut pc = PrefixCache::with_bytes_budget(8, one);
    assert_eq!(pc.max_bytes(), one);
    let a = cache_for(&mut g, &lm, &[1, 2, 3]);
    assert!(pc.insert(vec![1, 2, 3], a).is_none());
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.bytes(), one);

    let b = cache_for(&mut g, &lm, &[4, 5, 6]);
    let evicted = pc
        .insert(vec![4, 5, 6], b)
        .expect("oldest evicted by bytes");
    assert_eq!(evicted.len(), 3);
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.bytes(), one);
    assert!(pc.clone_longest(&[1, 2, 3]).is_none());
    assert!(pc.clone_longest(&[4, 5, 6]).is_some());
    // 取り出しはエントリを消さないので、バイト数もそのまま。
    assert_eq!(pc.bytes(), one);

    // 1 件だけで予算を使い切る長い cache は保存せず、呼び出し側に返す。
    let mut small = PrefixCache::with_bytes_budget(8, one);
    let long = cache_for(&mut g, &lm, &[1, 2, 3, 4, 5]);
    let returned = small
        .insert(vec![1, 2, 3, 4, 5], long)
        .expect("too large to store");
    assert_eq!(returned.len(), 5);
    assert_eq!(small.len(), 0);
    assert_eq!(small.bytes(), 0);

    // clear でバイト数も 0 に戻る。
    pc.clear();
    let c = cache_for(&mut g, &lm, &[7, 8, 9]);
    assert!(pc.insert(vec![7, 8, 9], c).is_none());
    assert!(pc.bytes() > 0);
    pc.clear();
    assert_eq!(pc.bytes(), 0);
}

#[test]
fn prefix_cache_reuses_common_prefix_after_divergence() {
    let (mut g, lm) = setup(false);
    let mut pc = PrefixCache::new(2);
    let c = cache_for(&mut g, &lm, &[1, 2, 6, 6]);
    assert!(pc.insert(vec![1, 2, 6, 6], c).is_none());

    // 先頭 2 トークンだけ共通するプロンプトでも、その分は再利用できる。
    let taken = pc.clone_longest(&[1, 2, 3]).expect("shared prefix");
    assert_eq!(taken.len(), 2);
    assert_eq!(pc.hits(), 1);
    assert_eq!(pc.reused_tokens(), 2);

    // 共通部分が無ければミス。
    let c = cache_for(&mut g, &lm, &[1, 2, 3]);
    assert!(pc.insert(vec![1, 2, 3], c).is_none());
    assert!(pc.clone_longest(&[4, 5]).is_none());
    assert_eq!(pc.misses(), 1);
}

#[test]
fn prefix_cache_shares_entry_across_concurrent_users() {
    let (mut g, lm) = setup(false);
    let be = CpuBackend::new();
    let mut pc = PrefixCache::new(4);
    let c = cache_for(&mut g, &lm, &[1, 2, 3]);
    assert!(pc.insert(vec![1, 2, 3], c).is_none());

    // 取り出した cache に追記しても、エントリの cache は変わらない。
    let mut shared = pc.clone_longest(&[1, 2, 3, 4]).expect("hit");
    lm.forward_step(&mut g, &be, &[4], &mut shared).unwrap();
    assert_eq!(shared.len(), 4);
    let again = pc.clone_longest(&[1, 2, 3]).expect("entry intact");
    assert_eq!(again.len(), 3);

    // 同じ prefix を同時に 2 本取り出しても、どちらも独立に進む。
    let mut a = pc.clone_longest(&[1, 2, 3, 5]).expect("hit");
    let mut b = pc.clone_longest(&[1, 2, 3, 6]).expect("hit");
    lm.forward_step(&mut g, &be, &[5], &mut a).unwrap();
    lm.forward_step(&mut g, &be, &[6], &mut b).unwrap();
    assert_eq!((a.len(), b.len()), (4, 4));
    assert_eq!(pc.len(), 1);
    // 追記の影響がエントリに漏れていない。
    let check = pc.clone_longest(&[1, 2, 3]).expect("entry intact");
    assert_eq!(check.len(), 3);
}

#[test]
fn forward_step_matches_full_forward() {
    let be = CpuBackend::new();
    for tie in [false, true] {
        let (mut g, lm) = setup(tie);
        let toks = [3u32, 1, 4, 1, 5, 9];
        let full = lm.forward(&mut g, &be, &toks).unwrap();
        let full = g.value(full).unwrap().to_vec();
        let v = lm.config().vocab_size;
        let mut cache = lm.new_cache();
        let a = lm
            .forward_step(&mut g, &be, &toks[..5], &mut cache)
            .unwrap();
        assert_eq!(cache.len(), 5);
        assert!(cache.layers.iter().all(|l| l.len == 5));
        let a = g.value(a).unwrap().to_vec();
        let b = lm
            .forward_step(&mut g, &be, &toks[5..], &mut cache)
            .unwrap();
        let b = g.value(b).unwrap().to_vec();
        assert_eq!(cache.len(), 6);
        for (x, y) in b.iter().zip(&full[5 * v..]) {
            assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{x} vs {y}");
        }
        for (x, y) in a.iter().zip(&full[..5 * v]) {
            assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()));
        }
        cache.reset();
        assert!(cache.is_empty() && cache.layers.iter().all(|l| l.len == 0));
    }
}

#[test]
fn forward_step_errors_leave_cache_untouched() {
    let be = CpuBackend::new();
    let (mut g, lm) = setup(false);
    let mut cache = lm.new_cache();
    assert!(lm.forward_step(&mut g, &be, &[], &mut cache).is_err());
    assert!(lm.forward_step(&mut g, &be, &[99], &mut cache).is_err());
    let long = vec![1u32; lm.config().max_seq_len + 1];
    assert!(lm.forward_step(&mut g, &be, &long, &mut cache).is_err());
    assert_eq!(cache.len(), 0);
    let full = vec![1u32; lm.config().max_seq_len];
    lm.forward_step(&mut g, &be, &full, &mut cache).unwrap();
    assert!(lm.forward_step(&mut g, &be, &[1], &mut cache).is_err());
    assert_eq!(cache.len(), lm.config().max_seq_len);
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{x} vs {y}");
    }
}

#[test]
fn forward_batch_matches_individual_forwards() {
    let be = CpuBackend::new();
    for tie in [false, true] {
        let (mut g, lm) = setup(tie);
        let (a, b) = ([1u32, 2, 3, 4, 5], [7u32, 6, 5, 4, 3]);
        let mut expect = Vec::new();
        for s in [&a, &b] {
            let y = lm.forward(&mut g, &be, s).unwrap();
            expect.extend(g.value(y).unwrap().to_vec());
        }
        let toks: Vec<u32> = a.iter().chain(&b).copied().collect();
        let y = lm.forward_batch(&mut g, &be, &toks, 2, 5).unwrap();
        assert_eq!(g.value(y).unwrap().shape().dims(), &[10, 20]);
        close(&g.value(y).unwrap().to_vec(), &expect);
        // batch=1 は forward と一致
        let y1 = lm.forward_batch(&mut g, &be, &a, 1, 5).unwrap();
        let y0 = lm.forward(&mut g, &be, &a).unwrap();
        close(
            &g.value(y1).unwrap().to_vec(),
            &g.value(y0).unwrap().to_vec(),
        );
    }
}

#[test]
fn forward_batch_varlen_matches_individual_forwards() {
    let be = CpuBackend::new();
    let (mut g, lm) = setup(false);
    let a = [1u32, 2, 3, 4, 5];
    let b = [7u32, 6, 5];
    let (y, max_len) = lm.forward_batch_varlen(&mut g, &be, &[&a, &b]).unwrap();
    assert_eq!(max_len, 5);
    assert_eq!(g.value(y).unwrap().shape().dims(), &[10, 20]);
    let got = g.value(y).unwrap().to_vec();
    let ya = lm.forward(&mut g, &be, &a).unwrap();
    let yb = lm.forward(&mut g, &be, &b).unwrap();
    let want_a = g.value(ya).unwrap().to_vec();
    let want_b = g.value(yb).unwrap().to_vec();
    close(&got[..5 * 20], &want_a);
    close(&got[5 * 20..8 * 20], &want_b);
}

#[test]
fn forward_batch_varlen_errors() {
    let be = CpuBackend::new();
    let (mut g, lm) = setup(false);
    assert!(lm.forward_batch_varlen(&mut g, &be, &[]).is_err());
    assert!(lm.forward_batch_varlen(&mut g, &be, &[&[]]).is_err());
    let long = vec![1u32; 65];
    assert!(lm.forward_batch_varlen(&mut g, &be, &[&long]).is_err());
}

#[test]
fn forward_batch_errors() {
    let be = CpuBackend::new();
    let (mut g, lm) = setup(false);
    let toks = [1u32; 6];
    assert!(lm.forward_batch(&mut g, &be, &toks, 2, 4).is_err());
    assert!(lm.forward_batch(&mut g, &be, &[], 0, 0).is_err());
    let long = vec![1u32; 2 * 65];
    assert!(lm.forward_batch(&mut g, &be, &long, 2, 65).is_err());
    let mut bad = toks;
    bad[4] = 20;
    assert!(matches!(
        lm.forward_batch(&mut g, &be, &bad, 2, 3),
        Err(Error::IndexOutOfBounds { .. })
    ));
}
