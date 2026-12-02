use std::collections::HashMap;
use std::sync::Mutex;

use nexyra_autograd::Graph;
use nexyra_backend_cpu::CpuBackend;
use nexyra_lm::{LmConfig, TransformerLm};
use nexyra_optimizer::LrSchedule;
use nexyra_storage::{LocalStore, Store};

use super::*;

#[derive(Default)]
struct MemStore(Mutex<HashMap<String, Vec<u8>>>);

impl Store for MemStore {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<()> {
        self.0.lock().unwrap().insert(key.into(), bytes.to_vec());
        Ok(())
    }
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        Ok(self.0.lock().unwrap().get(key).cloned())
    }
    fn remove(&self, key: &str) -> Result<bool> {
        Ok(self.0.lock().unwrap().remove(key).is_some())
    }
    fn list(&self, prefix: &str) -> Result<Vec<String>> {
        let mut v: Vec<_> = self
            .0
            .lock()
            .unwrap()
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        v.sort();
        Ok(v)
    }
}

fn ds(n: u32) -> TokenDataset {
    TokenDataset::from_tokens((0..n).collect())
}

#[test]
fn windows_shape_and_targets() {
    // 20 tokens, seq 4: starts 0,4,8,12 (16+4=20 → start 16 needs 21 tokens, dropped)
    let w = ds(20).windows(4).unwrap();
    assert_eq!(w.len(), 4);
    assert_eq!(w[0], (vec![0, 1, 2, 3], vec![1, 2, 3, 4]));
    assert_eq!(w[3], (vec![12, 13, 14, 15], vec![13, 14, 15, 16]));
    assert!(w.iter().all(|(i, t)| i.len() == 4 && t.len() == 4));
}

#[test]
fn windows_too_short() {
    assert!(matches!(
        ds(4).windows(4),
        Err(Error::InvalidArgument { .. })
    ));
    assert!(ds(5).windows(4).is_ok());
    assert!(TokenDataset::default().windows(1).is_err());
    assert!(ds(10).windows(0).is_err());
}

#[test]
fn batches_shape_and_remainder_dropped() {
    let b = ds(41).batches(4, 3, 1, 0).unwrap(); // 10 windows -> 3 batches, 1 dropped
    assert_eq!(b.len(), 3);
    assert!(b.iter().all(|x| x.len() == 3));
    assert!(ds(41).batches(4, 11, 1, 0).unwrap().is_empty());
    assert!(ds(41).batches(4, 0, 1, 0).is_err());
    // no window repeated within an epoch
    let mut starts: Vec<u32> = b.iter().flatten().map(|(i, _)| i[0]).collect();
    starts.sort();
    starts.dedup();
    assert_eq!(starts.len(), 9);
}

#[test]
fn batches_deterministic_and_epoch_differs() {
    let d = ds(200);
    let a = d.batches(4, 5, 42, 0).unwrap();
    assert_eq!(a, d.batches(4, 5, 42, 0).unwrap());
    assert_ne!(a, d.batches(4, 5, 42, 1).unwrap());
    assert_ne!(a, d.batches(4, 5, 43, 0).unwrap());
}

#[test]
fn from_text_roundtrip() {
    let tok = nexyra_tokenizer::BpeTokenizer::byte_level();
    let d = TokenDataset::from_text(&tok, "hello").unwrap();
    assert_eq!(d.len(), 5);
    assert!(!d.is_empty());
}

#[test]
fn config_validation() {
    let ok = TrainConfig {
        seq_len: 8,
        batch_size: 2,
        steps: 1,
        learning_rate: 0.01,
        seed: 0,
        checkpoint_every: Some(1),
        schedule: LrSchedule::Constant,
        max_grad_norm: None,
    };
    assert!(ok.validate().is_ok());
    for bad in [
        TrainConfig {
            seq_len: 0,
            ..ok.clone()
        },
        TrainConfig {
            batch_size: 0,
            ..ok.clone()
        },
        TrainConfig {
            steps: 0,
            ..ok.clone()
        },
        TrainConfig {
            learning_rate: 0.0,
            ..ok.clone()
        },
        TrainConfig {
            checkpoint_every: Some(0),
            ..ok.clone()
        },
    ] {
        assert!(Trainer::new(bad).is_err());
    }
    for max in [0.0, -1.0, f32::NAN] {
        let bad = TrainConfig {
            max_grad_norm: Some(max),
            ..ok.clone()
        };
        assert!(Trainer::new(bad).is_err());
    }
    let bad = TrainConfig {
        schedule: LrSchedule::Cosine {
            warmup_steps: 0,
            min_lr: -1.0,
        },
        ..ok
    };
    assert!(Trainer::new(bad).is_err());
}

fn tiny_lm(g: &mut Graph) -> TransformerLm {
    let cfg = LmConfig {
        vocab_size: 16,
        hidden_size: 16,
        num_layers: 1,
        num_heads: 2,
        max_seq_len: 8,
        ..LmConfig::tiny(16)
    };
    TransformerLm::init(g, cfg, 3).unwrap()
}

fn cfg(steps: usize) -> TrainConfig {
    TrainConfig {
        seq_len: 8,
        batch_size: 2,
        steps,
        learning_rate: 0.02,
        seed: 5,
        checkpoint_every: None,
        schedule: LrSchedule::Constant,
        max_grad_norm: None,
    }
}

fn repeating() -> TokenDataset {
    TokenDataset::from_tokens((0..80u32).map(|i| i % 4).collect())
}

#[test]
fn training_reduces_loss() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut t = Trainer::new(cfg(40)).unwrap();
    let r = t.run(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    eprintln!("initial {} final {}", r.initial_loss, r.final_loss);
    assert_eq!(r.steps, 40);
    assert_eq!(r.losses.len(), 40);
    assert!(r.final_loss < r.initial_loss);
    assert!(r.final_loss < r.initial_loss * 0.5);
    assert_eq!(g.len(), fixed);
}

#[test]
fn run_errors_when_dataset_too_small_for_batch() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut t = Trainer::new(cfg(1)).unwrap();
    assert!(t.run(&mut g, &be, &lm, &ds(12), fixed).is_err());
}

fn logits(g: &mut Graph, be: &CpuBackend, lm: &TransformerLm) -> Vec<f32> {
    let l = lm.forward(g, be, &[0, 1, 2, 3, 0, 1]).unwrap();
    g.value(l).unwrap().to_vec()
}

#[test]
fn checkpoint_roundtrip() {
    let be = CpuBackend::new();
    let store = MemStore::default();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut t = Trainer::new(cfg(1)).unwrap();
    t.run(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    t.save(&g, &lm, &store, "ckpt/a").unwrap();
    let want = logits(&mut g, &be, &lm);
    g.truncate(fixed);

    let mut g2 = Graph::new();
    let lm2 = tiny_lm(&mut g2);
    assert_ne!(logits(&mut g2, &be, &lm2), want);
    g2.truncate(fixed);
    assert!(Trainer::load(&mut g2, &lm2, &store, "ckpt/a", true).unwrap());
    assert_eq!(logits(&mut g2, &be, &lm2), want);

    assert!(!Trainer::load(&mut g2, &lm2, &store, "nope", false).unwrap());
    assert!(Trainer::load(&mut g2, &lm2, &store, "nope", true).is_err());
}

#[test]
fn async_checkpoint_overlaps_training() {
    let be = CpuBackend::new();
    let dir = std::env::temp_dir().join(format!("nexyra-ckpt-async-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = LocalStore::new(&dir);

    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let before = logits(&mut g, &be, &lm);
    g.truncate(fixed);
    let mut t = Trainer::new(cfg(2)).unwrap();
    // 保存を開始してから学習を進める（保存内容は学習前のパラメータ）。
    let handle = t
        .save_async(&g, &lm, store, "async.ckpt".to_string())
        .unwrap();
    t.run(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    handle.join().unwrap().unwrap();

    g.truncate(fixed);
    let mut g2 = Graph::new();
    let lm2 = tiny_lm(&mut g2);
    g2.truncate(fixed);
    let store2 = LocalStore::new(&dir);
    assert!(Trainer::load(&mut g2, &lm2, &store2, "async.ckpt", true).unwrap());
    assert_eq!(logits(&mut g2, &be, &lm2), before);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_with_checkpoint_saves() {
    let be = CpuBackend::new();
    let store = MemStore::default();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut c = cfg(4);
    c.checkpoint_every = Some(2);
    let mut t = Trainer::new(c).unwrap();
    t.run_with_checkpoint(&mut g, &be, &lm, &repeating(), fixed, (&store, "k"))
        .unwrap();
    assert!(store.get("k").unwrap().is_some());
}

#[test]
fn batch_loss_matches_forward_batch_cross_entropy() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut c = cfg(1);
    c.batch_size = 1;
    let mut t = Trainer::new(c).unwrap();
    let r = t.run(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    // 同じ初期重みで再構築し、先頭バッチ（batch=1）の損失を直接計算して比較する
    let mut g2 = Graph::new();
    let lm2 = tiny_lm(&mut g2);
    let batches = repeating().batches(8, 1, 5, 0).unwrap();
    let (inp, tgt) = &batches[0][0];
    let logits = lm2.forward_batch(&mut g2, &be, inp, 1, 8).unwrap();
    let l = g2.cross_entropy(&be, logits, tgt).unwrap();
    let want = g2.value(l).unwrap().to_vec()[0];
    assert!(
        (r.initial_loss - want).abs() < 1e-5,
        "{} vs {want}",
        r.initial_loss
    );
}

#[test]
fn clip_and_cosine_schedule_still_reduce_loss() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut c = cfg(40);
    c.schedule = LrSchedule::Cosine {
        warmup_steps: 5,
        min_lr: 0.002,
    };
    c.max_grad_norm = Some(1.0);
    let mut t = Trainer::new(c).unwrap();
    let r = t.run(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    eprintln!(
        "clip+cosine initial {} final {}",
        r.initial_loss, r.final_loss
    );
    assert!(r.final_loss < r.initial_loss * 0.7);
    assert_eq!(r.learning_rates.len(), 40);
    // warmup 中は単調増加し、5 ステップ目でピーク
    for w in r.learning_rates[..5].windows(2) {
        assert!(w[0] < w[1]);
    }
    assert!((r.learning_rates[4] - 0.02).abs() < 1e-7);
    assert!((r.learning_rates[39] - 0.002).abs() < 1e-6);
    assert_eq!(g.len(), fixed);
}

#[test]
fn constant_schedule_reports_constant_rates() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut t = Trainer::new(cfg(3)).unwrap();
    let r = t.run(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    assert_eq!(r.learning_rates, vec![0.02; 3]);
}

fn snapshot(g: &Graph, lm: &TransformerLm) -> Vec<(Vec<f32>, Option<Vec<f32>>)> {
    lm.params()
        .into_iter()
        .map(|id| {
            (
                g.value(id).unwrap().to_vec(),
                g.grad(id).map(|t| t.to_vec()),
            )
        })
        .collect()
}

#[test]
fn evaluate_matches_manual_cross_entropy() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut c = cfg(1);
    c.batch_size = 2; // 9 窓 → 2,2,2,2,1 に分割される
    let mut t = Trainer::new(c).unwrap();
    let data = TokenDataset::from_tokens((0..73u32).map(|i| (i * 7 + i / 3) % 4).collect());
    let got = t.evaluate(&mut g, &be, &lm, &data, fixed).unwrap();
    assert_eq!(g.len(), fixed);

    let w = data.windows(8).unwrap();
    assert_eq!(w.len(), 9);
    let toks: Vec<u32> = w.iter().flat_map(|(i, _)| i.clone()).collect();
    let tgts: Vec<u32> = w.iter().flat_map(|(_, t)| t.clone()).collect();
    let logits = lm.forward_batch(&mut g, &be, &toks, w.len(), 8).unwrap();
    let mean = g.cross_entropy(&be, logits, &tgts).unwrap();
    let want = g.value(mean).unwrap().to_vec()[0];
    g.truncate(fixed);
    assert!((got - want).abs() < 1e-4, "{got} vs {want}");
    let rep = t.evaluate_report(&mut g, &be, &lm, &data, fixed).unwrap();
    assert_eq!(rep.tokens, 72);
    assert_eq!(rep.loss, got);
}

#[test]
fn evaluate_does_not_change_params_or_grads() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut t = Trainer::new(cfg(2)).unwrap();
    t.run(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    let before = snapshot(&g, &lm);
    let a = t.evaluate(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    let b = t.evaluate(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    assert_eq!(a, b);
    assert_eq!(before, snapshot(&g, &lm));
    assert_eq!(g.len(), fixed);
    assert!(t.evaluate(&mut g, &be, &lm, &ds(8), fixed).is_err());
    assert_eq!(g.len(), fixed);
}

#[test]
fn run_with_validation_records_and_calls_back() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut t = Trainer::new(cfg(5)).unwrap();
    let mut seen = Vec::new();
    let v = ValidationConfig { every: 2 };
    let r = t
        .run_with_validation(
            &mut g,
            &be,
            &lm,
            &repeating(),
            Some(&repeating()),
            fixed,
            Some(&v),
            |s, _, l| {
                seen.push((s, l));
                Ok(())
            },
        )
        .unwrap();
    let steps: Vec<usize> = r.val_losses.iter().map(|x| x.0).collect();
    assert_eq!(steps, vec![2, 4, 5]);
    assert_eq!(seen, r.val_losses);
    assert_eq!(r.losses.len(), 5);
    assert_eq!(g.len(), fixed);

    // validation なし（val のみ）は最終ステップだけ。
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let mut t = Trainer::new(cfg(3)).unwrap();
    let r = t
        .run_with_validation(
            &mut g,
            &be,
            &lm,
            &repeating(),
            Some(&repeating()),
            fixed,
            None,
            |_, _, _| Ok(()),
        )
        .unwrap();
    assert_eq!(r.val_losses.len(), 1);
    assert_eq!(r.val_losses[0].0, 3);
    // 通常の run は空。
    let r = t.run(&mut g, &be, &lm, &repeating(), fixed).unwrap();
    assert!(r.val_losses.is_empty());
}

#[test]
fn validation_config_and_inputs_rejected() {
    assert!(ValidationConfig { every: 0 }.validate().is_err());
    let be = CpuBackend::new();
    let mut g = Graph::new();
    let lm = tiny_lm(&mut g);
    let fixed = g.len();
    let mut t = Trainer::new(cfg(2)).unwrap();
    let bad = ValidationConfig { every: 0 };
    assert!(t
        .run_with_validation(
            &mut g,
            &be,
            &lm,
            &repeating(),
            Some(&repeating()),
            fixed,
            Some(&bad),
            |_, _, _| Ok(())
        )
        .is_err());
    // 短すぎる val
    assert!(t
        .run_with_validation(
            &mut g,
            &be,
            &lm,
            &repeating(),
            Some(&ds(8)),
            fixed,
            None,
            |_, _, _| Ok(())
        )
        .is_err());
    // on_eval のエラーは伝播する
    assert!(t
        .run_with_validation(
            &mut g,
            &be,
            &lm,
            &repeating(),
            Some(&repeating()),
            fixed,
            None,
            |_, _, _| Err(Error::invalid_argument("stop"))
        )
        .is_err());
}
