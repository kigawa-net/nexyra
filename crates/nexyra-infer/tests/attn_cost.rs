//! Attention のバッチ・スコアループ単体の費用を測る（手動）。

use std::time::Instant;

#[test]
#[ignore = "manual benchmark of attention score loop"]
fn attn_cost() {
    let hd = 64usize;
    let heads = 6usize;
    let batch = 8usize;
    let total = 100usize;
    let inv_sqrt = 1.0f32 / (hd as f32).sqrt();

    let q: Vec<f32> = vec![0.01; batch * heads * hd];
    let k: Vec<f32> = vec![0.01; batch * heads * total * hd];
    let v: Vec<f32> = vec![0.01; batch * heads * total * hd];

    let mut best = f64::MAX;
    for _ in 0..32 {
        let s = Instant::now();
        let mut sink = 0.0f32;
        for h in 0..heads {
            let mut ctx = vec![0.0f32; batch * hd];
            for si in 0..batch {
                let qh = &q[(h * batch + si) * hd..(h * batch + si + 1) * hd];
                let kh = &k[(h * batch + si) * total * hd..(h * batch + si + 1) * total * hd];
                let vh = &v[(h * batch + si) * total * hd..(h * batch + si + 1) * total * hd];
                let mut probs = vec![0.0f32; total];
                let mut max = f32::NEG_INFINITY;
                for (j, prob) in probs.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kh[j * hd + d];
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
                        value += prob * vh[j * hd + d];
                    }
                    ctx[si * hd + d] = value;
                }
                sink += probs[0];
            }
            std::hint::black_box(&ctx);
        }
        std::hint::black_box(sink);
        best = best.min(s.elapsed().as_secs_f64() * 1e6);
    }
    println!("score loop (heads {heads} batch {batch} total {total}): {best:.1}us");

    // 系列長にどう伸びるか。
    for total in [32usize, 128, 256] {
        let k: Vec<f32> = vec![0.01; batch * heads * total * hd];
        let v: Vec<f32> = vec![0.01; batch * heads * total * hd];
        let mut best = f64::MAX;
        for _ in 0..32 {
            let s = Instant::now();
            let mut sink = 0.0f32;
            for h in 0..heads {
                for si in 0..batch {
                    let qh = &q[(h * batch + si) * hd..(h * batch + si + 1) * hd];
                    let kh = &k[(h * batch + si) * total * hd..(h * batch + si + 1) * total * hd];
                    let vh = &v[(h * batch + si) * total * hd..(h * batch + si + 1) * total * hd];
                    let mut probs = vec![0.0f32; total];
                    let mut max = f32::NEG_INFINITY;
                    for (j, prob) in probs.iter_mut().enumerate() {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qh[d] * kh[j * hd + d];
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
                            value += prob * vh[j * hd + d];
                        }
                        sink += value;
                    }
                }
            }
            std::hint::black_box(sink);
            best = best.min(s.elapsed().as_secs_f64() * 1e6);
        }
        println!("total {total}: {best:.1}us");
    }
}
