//! デコード 1 ステップの内訳を測る（手動）。
//!
//! モデル全体（`TransformerLm::forward_step_batch`）・ブロック単体・
//! Attention（射影 / KV 追記 / スコア / 出力投影）・FFN を同一プロセスで
//! 別々に計測し、どこに時間を使っているかを見る。
//! スコアは直列で複製しているので、`batch >= 2` では実際より大きい。
//!
//! ```text
//! cargo test --release -p nexyra-infer --test step_breakdown -- --ignored --nocapture
//! ```

use std::time::Instant;

use nexyra_autograd::{Graph, NodeId};
use nexyra_backend_cpu::CpuBackend;
use nexyra_lm::{LmBatchCache, LmConfig, TransformerLm};
use nexyra_neural::{Attention, Embedding, LayerCache, Linear, RmsNorm, TransformerBlock};
use nexyra_tensor::{Shape, Tensor};

/// 系列長。長いほどスコアと KV 追記の割合が増える。
const LEN: usize = 100;
/// 各計測のリピート数（最小値を採る）。
const REPS: usize = 64;

fn leaf(g: &mut Graph, dims: &[usize], data: Vec<f32>) -> NodeId {
    let shape = Shape::new(dims.to_vec()).expect("shape");
    let t = Tensor::from_vec(shape, data).expect("tensor");
    g.leaf(t, false)
}

/// cache を系列長 `len` に戻す（同じ条件で繰り返し計測するため）。
fn reset(caches: &mut [LayerCache], len: usize) {
    for c in caches.iter_mut() {
        c.len = len;
        for h in c.heads.iter_mut() {
            h.k.truncate(len);
            h.v.truncate(len);
            h.len = len;
        }
    }
}

fn cfg_vocab(name: &str) -> usize {
    if name == "small" {
        1024
    } else {
        2048
    }
}

fn cfg_layers(name: &str) -> usize {
    if name == "small" {
        4
    } else {
        6
    }
}

fn lm_configs() -> Vec<(&'static str, LmConfig)> {
    vec![
        (
            "small",
            LmConfig {
                vocab_size: 1024,
                hidden_size: 128,
                num_layers: 4,
                num_heads: 8,
                max_seq_len: 256,
                rms_eps: 1e-5,
                tie_embeddings: false,
            },
        ),
        (
            "medium",
            LmConfig {
                vocab_size: 2048,
                hidden_size: 256,
                num_layers: 6,
                num_heads: 8,
                max_seq_len: 256,
                rms_eps: 1e-5,
                tie_embeddings: false,
            },
        ),
    ]
}

#[test]
#[ignore = "manual breakdown of the attention step"]
fn step_breakdown() {
    println!(
        "model\tbatch\tlm_full\tblock\tattn\tffn\tproj\tscore_serial\toutproj\tattn_rest\tlm_rest\tembed\tfnorm\tlmhead\top_leaf\top_add\top_matmul\tprep"
    );
    for (name, hidden, num_heads) in [("small", 128usize, 8usize), ("medium", 256, 8)] {
        let hd = hidden / num_heads;
        for batch in [1usize, 8] {
            let be = CpuBackend::new();
            let xdata: Vec<f32> = (0..batch * hidden)
                .map(|i| (i % 17) as f32 * 0.01)
                .collect();

            // ---- グラフ演算 1 つあたりの費用（計算込み・1000 回の平均） ----
            let mut g5 = Graph::new();
            let xa = leaf(&mut g5, &[1, hidden], vec![0.01; hidden]);
            let wb = leaf(&mut g5, &[hidden, 32], vec![0.01; hidden * 32]);
            let fixed5 = g5.len();
            let iters = 1000usize;
            let mut op_leaf = 0.0f64;
            for _ in 0..iters {
                let t = Instant::now();
                std::hint::black_box(leaf(&mut g5, &[1, hidden], vec![0.01; hidden]));
                op_leaf += t.elapsed().as_secs_f64() * 1e6;
                g5.truncate(fixed5);
            }
            let mut op_add = 0.0f64;
            for _ in 0..iters {
                let t = Instant::now();
                std::hint::black_box(g5.add(&be, xa, xa).expect("add"));
                op_add += t.elapsed().as_secs_f64() * 1e6;
                g5.truncate(fixed5);
            }
            let mut op_matmul = 0.0f64;
            for _ in 0..iters {
                let t = Instant::now();
                std::hint::black_box(g5.matmul(&be, xa, wb).expect("matmul"));
                op_matmul += t.elapsed().as_secs_f64() * 1e6;
                g5.truncate(fixed5);
            }

            let (op_leaf, op_add, op_matmul) = (
                op_leaf / iters as f64,
                op_add / iters as f64,
                op_matmul / iters as f64,
            );

            // ---- モデル全体の 1 ステップ ----
            let cfg = lm_configs()
                .into_iter()
                .find(|(n, _)| *n == name)
                .expect("config")
                .1;
            let vocab = cfg.vocab_size;
            let mut g2 = Graph::new();
            let lm = TransformerLm::init(&mut g2, cfg, 7).expect("lm");
            let fixed2 = g2.len();
            let mut cache: LmBatchCache = lm.new_batch_cache(batch);
            for pos in 0..LEN {
                let tokens: Vec<u32> = (0..batch)
                    .map(|i| ((i * 31 + pos * 7 + 1) % vocab) as u32)
                    .collect();
                lm.forward_step_batch(&mut g2, &be, &tokens, &mut cache)
                    .expect("fill");
                g2.truncate(fixed2);
            }
            let tokens: Vec<u32> = (0..batch).map(|i| ((i * 13 + 5) % vocab) as u32).collect();
            let mut lm_full = f64::MAX;
            for _ in 0..REPS {
                let t = Instant::now();
                lm.forward_step_batch(&mut g2, &be, &tokens, &mut cache)
                    .expect("lm");
                lm_full = lm_full.min(t.elapsed().as_secs_f64() * 1e6);
                g2.truncate(fixed2);
            }

            // forward_step_batch の前処理（検証とロールバック用 `saved` の組み立て）
            let mut prep = 0.0f64;
            for _ in 0..iters {
                let t = Instant::now();
                let start = cache.lens.clone();
                let saved: Vec<Vec<Vec<(usize, usize, usize)>>> = cache
                    .layers
                    .iter()
                    .map(|layer| {
                        layer
                            .iter()
                            .map(|c| {
                                c.heads
                                    .iter()
                                    .map(|h| (h.len, h.k.len(), h.v.len()))
                                    .collect()
                            })
                            .collect()
                    })
                    .collect();
                std::hint::black_box((start, saved));
                prep += t.elapsed().as_secs_f64() * 1e6;
                let _ = cache
                    .lens
                    .iter()
                    .any(|&len| cache.layers.iter().any(|layer| layer[0].len != len));
            }
            let prep = prep / iters as f64;

            // ---- Attention ----
            let mut g = Graph::new();
            let attn = Attention::init(&mut g, hidden, num_heads, true, 7).expect("init");
            let fixed = g.len();
            let mut caches: Vec<LayerCache> = (0..batch).map(|_| attn.new_cache()).collect();
            let mut starts = vec![0usize; batch];
            for _ in 0..LEN {
                let x = leaf(&mut g, &[batch, hidden], xdata.clone());
                attn.forward_step_batch(&mut g, &be, x, &mut caches, &starts)
                    .expect("fill");
                for s in starts.iter_mut() {
                    *s += 1;
                }
                g.truncate(fixed);
            }

            // 全体
            let mut full = f64::MAX;
            for _ in 0..REPS {
                let x = leaf(&mut g, &[batch, hidden], xdata.clone());
                let t = Instant::now();
                attn.forward_step_batch(&mut g, &be, x, &mut caches, &starts)
                    .expect("full");
                full = full.min(t.elapsed().as_secs_f64() * 1e6);
                reset(&mut caches, LEN);
                g.truncate(fixed);
            }

            // 射影（q/k/v の 3 行列積と値の取り出し）
            let mut proj = f64::MAX;
            for _ in 0..REPS {
                let x = leaf(&mut g, &[batch, hidden], xdata.clone());
                let t = Instant::now();
                for head in attn.heads() {
                    let q = head.q().forward(&mut g, &be, x).expect("q");
                    let k = head.k().forward(&mut g, &be, x).expect("k");
                    let v = head.v().forward(&mut g, &be, x).expect("v");
                    std::hint::black_box(g.value(q).expect("q value").to_vec());
                    std::hint::black_box(g.value(k).expect("k value").to_vec());
                    std::hint::black_box(g.value(v).expect("v value").to_vec());
                }
                proj = proj.min(t.elapsed().as_secs_f64() * 1e6);
                g.truncate(fixed);
            }

            // スコア（直列の複製。q の射影は計測の外）
            let mut score = f64::MAX;
            let inv_sqrt = 1.0 / (hd as f32).sqrt();
            for _ in 0..REPS {
                let x = leaf(&mut g, &[batch, hidden], xdata.clone());
                let qs: Vec<Vec<f32>> = attn
                    .heads()
                    .iter()
                    .map(|h| {
                        let q = h.q().forward(&mut g, &be, x).expect("q");
                        g.value(q).expect("q value").to_vec()
                    })
                    .collect();
                let t = Instant::now();
                let mut sink = 0.0f32;
                for (hi, _) in attn.heads().iter().enumerate() {
                    for s in 0..batch {
                        let hc = &caches[s].heads[hi];
                        let total = hc.len;
                        let qv = &qs[hi][s * hd..(s + 1) * hd];
                        let k_all = hc.k.as_slice();
                        let v_all = hc.v.as_slice();
                        let mut probs = vec![0.0f32; total];
                        let mut max = f32::NEG_INFINITY;
                        for (j, prob) in probs.iter_mut().enumerate() {
                            let row = &k_all[j * hd..(j + 1) * hd];
                            let mut dot = 0.0f32;
                            for (a, b) in qv.iter().zip(row) {
                                dot += a * b;
                            }
                            let score = dot * inv_sqrt;
                            *prob = score;
                            if score > max {
                                max = score;
                            }
                        }
                        let mut sum = 0.0f32;
                        for p in &mut probs {
                            *p = (*p - max).exp();
                            sum += *p;
                        }
                        if sum > 0.0 {
                            for p in &mut probs {
                                *p /= sum;
                            }
                        }
                        for d in 0..hd {
                            let mut value = 0.0f32;
                            for (j, &prob) in probs.iter().enumerate() {
                                value += prob * v_all[j * hd + d];
                            }
                            sink += value;
                        }
                    }
                }
                std::hint::black_box(sink);
                score = score.min(t.elapsed().as_secs_f64() * 1e6);
                g.truncate(fixed);
            }

            // KV 追記
            let row = vec![0.01f32; hd];
            let mut kvext = f64::MAX;
            for _ in 0..REPS {
                let t = Instant::now();
                for c in caches.iter_mut() {
                    for h in c.heads.iter_mut() {
                        h.k.extend_from_slice(&row);
                        h.v.extend_from_slice(&row);
                        h.len += 1;
                    }
                    c.len += 1;
                }
                kvext = kvext.min(t.elapsed().as_secs_f64() * 1e6);
                reset(&mut caches, LEN);
            }

            // 出力投影（ヘッドごとの葉・行列積・加算の連鎖）
            let ctx: Vec<f32> = vec![0.01; num_heads * batch * hd];
            let mut outproj = f64::MAX;
            for _ in 0..REPS {
                let t = Instant::now();
                let mut acc: Option<NodeId> = None;
                for (hi, head) in attn.heads().iter().enumerate() {
                    let rows = ctx[hi * batch * hd..(hi + 1) * batch * hd].to_vec();
                    let node = leaf(&mut g, &[batch, hd], rows);
                    let out = head.o().forward(&mut g, &be, node).expect("o");
                    acc = Some(match acc {
                        None => out,
                        Some(prev) => g.add(&be, prev, out).expect("add"),
                    });
                }
                let sum = acc.expect("heads");
                std::hint::black_box(g.broadcast_add(&be, sum, attn.out_bias()).expect("bias"));
                outproj = outproj.min(t.elapsed().as_secs_f64() * 1e6);
                g.truncate(fixed);
            }

            // ---- ブロック単体（Attention + FFN + 残差） ----
            let mut g3 = Graph::new();
            let blk = TransformerBlock::init(&mut g3, hidden, num_heads, true, 7).expect("blk");
            let fixed3 = g3.len();
            let mut bcaches: Vec<LayerCache> = (0..batch).map(|_| blk.new_cache()).collect();
            let mut bstarts = vec![0usize; batch];
            for _ in 0..LEN {
                let x = leaf(&mut g3, &[batch, hidden], xdata.clone());
                blk.forward_step_batch(&mut g3, &be, x, &mut bcaches, &bstarts)
                    .expect("fill");
                for s in bstarts.iter_mut() {
                    *s += 1;
                }
                g3.truncate(fixed3);
            }
            let mut block_full = f64::MAX;
            for _ in 0..REPS {
                let x = leaf(&mut g3, &[batch, hidden], xdata.clone());
                let t = Instant::now();
                blk.forward_step_batch(&mut g3, &be, x, &mut bcaches, &bstarts)
                    .expect("block");
                block_full = block_full.min(t.elapsed().as_secs_f64() * 1e6);
                reset(&mut bcaches, LEN);
                g3.truncate(fixed3);
            }

            // FFN パスだけ（norm2 → feed-forward → 残差加算）
            let mut ffn = f64::MAX;
            for _ in 0..REPS {
                let x = leaf(&mut g3, &[batch, hidden], xdata.clone());
                let t = Instant::now();
                let n2 = blk.norm2().forward(&mut g3, &be, x).expect("norm2");
                let f = blk.ff().forward(&mut g3, &be, n2).expect("ff");
                std::hint::black_box(blk.norm1().forward(&mut g3, &be, x).expect("norm1"));
                std::hint::black_box(g3.add(&be, x, f).expect("residual"));
                ffn = ffn.min(t.elapsed().as_secs_f64() * 1e6);
                g3.truncate(fixed3);
            }

            // ---- 埋め込み・最終正規化・LM head ----
            let vocab = cfg_vocab(name);
            let mut g4 = Graph::new();
            let emb = Embedding::init(&mut g4, vocab, hidden, 7).expect("emb");
            let lhead = Linear::init_no_bias(&mut g4, hidden, vocab, 7).expect("head");
            let fnorm = RmsNorm::init(&mut g4, hidden, 7).expect("norm");
            let fixed4 = g4.len();
            let ids: Vec<u32> = (0..batch).map(|i| (i % vocab) as u32).collect();

            let mut embed_us = f64::MAX;
            for _ in 0..REPS {
                let t = Instant::now();
                let e = emb.forward(&mut g4, &be, &ids).expect("emb");
                std::hint::black_box(g4.value(e).expect("emb value").to_vec());
                embed_us = embed_us.min(t.elapsed().as_secs_f64() * 1e6);
                g4.truncate(fixed4);
            }

            let mut head_us = f64::MAX;
            for _ in 0..REPS {
                let x = leaf(&mut g4, &[batch, hidden], xdata.clone());
                let t = Instant::now();
                std::hint::black_box(lhead.forward(&mut g4, &be, x).expect("head"));
                head_us = head_us.min(t.elapsed().as_secs_f64() * 1e6);
                g4.truncate(fixed4);
            }

            let mut fnorm_us = f64::MAX;
            for _ in 0..REPS {
                let x = leaf(&mut g4, &[batch, hidden], xdata.clone());
                let t = Instant::now();
                std::hint::black_box(g4.rms_norm(&be, x, fnorm.weight(), 1e-5).expect("fnorm"));
                fnorm_us = fnorm_us.min(t.elapsed().as_secs_f64() * 1e6);
                g4.truncate(fixed4);
            }

            let attn_rest = full - proj - kvext - outproj;
            let layers = cfg_layers(name);
            let lm_rest = lm_full - layers as f64 * block_full;
            println!(
                "{name}\t{batch}\t{lm_full:.1}\t{block_full:.1}\t{full:.1}\t{ffn:.1}\t{proj:.1}\t{score:.1}\t{outproj:.1}\t{attn_rest:.1}\t{lm_rest:.1}\t{embed_us:.1}\t{fnorm_us:.1}\t{head_us:.1}\t{op_leaf:.3}\t{op_add:.3}\t{op_matmul:.3}\t{prep:.3}"
            );
        }
    }

    // 層数を振って、1 ステップの費用を「固定費 + 層あたりの費用」に分ける。
    println!("sweep\tbatch\tlayers\torder\tlm_full");
    for batch in [1usize, 8] {
        // 測定順の偏り（サーマル・キャッシュ）を消すため正逆 2 回回す。
        for (order, list) in [("fwd", vec![1usize, 2, 4, 6]), ("rev", vec![6, 4, 2, 1])] {
            for &layers in &list {
                let cfg = LmConfig {
                    vocab_size: 2048,
                    hidden_size: 256,
                    num_layers: layers,
                    num_heads: 8,
                    max_seq_len: 256,
                    rms_eps: 1e-5,
                    tie_embeddings: false,
                };
                let be = CpuBackend::new();
                let mut g = Graph::new();
                let lm = TransformerLm::init(&mut g, cfg, 7).expect("lm");
                let fixed = g.len();
                let mut cache: LmBatchCache = lm.new_batch_cache(batch);
                let vocab = 2048usize;
                for pos in 0..LEN {
                    let tokens: Vec<u32> = (0..batch)
                        .map(|i| ((i * 31 + pos * 7 + 1) % vocab) as u32)
                        .collect();
                    lm.forward_step_batch(&mut g, &be, &tokens, &mut cache)
                        .expect("fill");
                    g.truncate(fixed);
                }
                let tokens: Vec<u32> = (0..batch).map(|i| ((i * 13 + 5) % vocab) as u32).collect();
                let mut best = f64::MAX;
                for _ in 0..REPS {
                    let t = Instant::now();
                    lm.forward_step_batch(&mut g, &be, &tokens, &mut cache)
                        .expect("step");
                    best = best.min(t.elapsed().as_secs_f64() * 1e6);
                    g.truncate(fixed);
                }
                println!("sweep\t{batch}\t{layers}\t{order}\t{best:.1}");
            }
        }
    }
}
