//! KV cache の表現（連続 `Vec` / `KvColumn`）の費用を比べる（手動）。
//!
//! 同一プロセス内で交互に測り、最小値を採る。`KvColumn` は連続 `Vec` を
//! `Arc` で包んだものなので、読み出しは同速であるべき。共有中の追記
//! （コピーオンライトで列全体を複製する）だけが差になる。
//!
//! ```text
//! cargo test --release -p nexyra-infer --test kv_cost -- --ignored --nocapture
//! ```

use std::time::Instant;

use nexyra_neural::KvColumn;

/// 1 ステップ分のスコア計算（内積・softmax・加重和）を `reps` 回繰り返す時間（µs）。
fn score_us(k: &[f32], v: &[f32], q: &[f32], hd: usize, total: usize, reps: usize) -> f64 {
    let inv_sqrt = 1.0 / (hd as f32).sqrt();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        let mut probs = vec![0.0f32; total];
        let mut max = f32::NEG_INFINITY;
        for (j, prob) in probs.iter_mut().enumerate() {
            let row = &k[j * hd..(j + 1) * hd];
            let mut dot = 0.0f32;
            for (q_d, k_d) in q.iter().zip(row) {
                dot += q_d * k_d;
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
        let mut out = vec![0.0f32; hd];
        for (d, slot) in out.iter_mut().enumerate() {
            let mut value = 0.0f32;
            for (j, &prob) in probs.iter().enumerate() {
                value += prob * v[j * hd + d];
            }
            *slot = value;
        }
        std::hint::black_box(&out);
        best = best.min(start.elapsed().as_secs_f64() * 1e6);
    }
    best
}

/// [`score_us`] を `KvColumn::as_slice()` で行う（実装と同じ経路）。
fn score_column_us(
    k: &KvColumn,
    v: &KvColumn,
    q: &[f32],
    hd: usize,
    total: usize,
    reps: usize,
) -> f64 {
    score_us(k.as_slice(), v.as_slice(), q, hd, total, reps)
}

/// トークンを 1 つずつ追記する費用（`tokens` トークン分の合計、µs）。
fn append_vec_us(tokens: usize, hd: usize, reps: usize) -> f64 {
    let row: Vec<f32> = (0..hd).map(|i| i as f32).collect();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        let mut v = Vec::with_capacity(tokens * hd);
        for _ in 0..tokens {
            v.extend_from_slice(&row);
        }
        std::hint::black_box(&v);
        best = best.min(start.elapsed().as_secs_f64() * 1e6);
    }
    best
}

/// [`append_vec_us`] を `KvColumn`（所有が 1 つの状態）で行う。
fn append_column_us(tokens: usize, hd: usize, reps: usize) -> f64 {
    let row: Vec<f32> = (0..hd).map(|i| i as f32).collect();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        let mut c = KvColumn::new(hd);
        for _ in 0..tokens {
            c.extend_from_slice(&row);
        }
        std::hint::black_box(&c);
        best = best.min(start.elapsed().as_secs_f64() * 1e6);
    }
    best
}

/// 共有中の列への 1 トークン追記（コピーオンライトで列全体を複製する）の費用。
///
/// prefix キャッシュから取り出した cache に最初の 1 トークンを追記する場面。
fn cow_append_us(tokens: usize, hd: usize, reps: usize) -> f64 {
    let row: Vec<f32> = (0..hd).map(|i| i as f32).collect();
    let mut filled = KvColumn::new(hd);
    for _ in 0..tokens {
        filled.extend_from_slice(&row);
    }
    let mut best = f64::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        let mut shared = filled.clone();
        shared.extend_from_slice(&row);
        std::hint::black_box(&shared);
        best = best.min(start.elapsed().as_secs_f64() * 1e6);
    }
    best
}

/// [`cow_append_us`] と同じことを連続 `Vec` で行う（比較用）。
fn cow_append_vec_us(tokens: usize, hd: usize, reps: usize) -> f64 {
    let row: Vec<f32> = (0..hd).map(|i| i as f32).collect();
    let mut filled = Vec::with_capacity((tokens + 1) * hd);
    for _ in 0..tokens {
        filled.extend_from_slice(&row);
    }
    let mut best = f64::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        let mut shared = filled.clone();
        shared.extend_from_slice(&row);
        std::hint::black_box(&shared);
        best = best.min(start.elapsed().as_secs_f64() * 1e6);
    }
    best
}

#[test]
#[ignore = "manual benchmark of KV cache representation"]
fn kv_cost() {
    let hd = 32usize;
    let total = 100usize;
    let reps = 64;
    let q: Vec<f32> = (0..hd).map(|i| (i % 7) as f32 * 0.01).collect();
    let k: Vec<f32> = (0..total * hd).map(|i| (i % 13) as f32 * 0.01).collect();
    let v: Vec<f32> = (0..total * hd).map(|i| (i % 17) as f32 * 0.01).collect();

    let mut kc = KvColumn::new(hd);
    kc.extend_from_slice(&k);
    let mut vc = KvColumn::new(hd);
    vc.extend_from_slice(&v);
    assert_eq!(kc.len(), total);
    assert_eq!(kc.gather(), k);

    let (mut s_vec, mut s_col, mut a_vec, mut a_col, mut cow, mut cow_vec) =
        (f64::MAX, f64::MAX, f64::MAX, f64::MAX, f64::MAX, f64::MAX);
    // 測定順の位置バイアスを消すため、ラウンドごとに順番を回転させる。
    for round in 0..31 {
        let mut vals = [0.0f64; 6];
        for slot in 0..6 {
            let which = (slot + round) % 6;
            vals[which] = match which {
                0 => score_us(&k, &v, &q, hd, total, reps),
                1 => score_column_us(&kc, &vc, &q, hd, total, reps),
                2 => append_vec_us(total, hd, reps),
                3 => append_column_us(total, hd, reps),
                4 => cow_append_us(total, hd, reps),
                _ => cow_append_vec_us(total, hd, reps),
            };
        }
        s_vec = s_vec.min(vals[0]);
        s_col = s_col.min(vals[1]);
        a_vec = a_vec.min(vals[2]);
        a_col = a_col.min(vals[3]);
        cow = cow.min(vals[4]);
        cow_vec = cow_vec.min(vals[5]);
    }
    println!(
        "score\ttotal={total}\tvec={s_vec:.2}us\tcolumn={s_col:.2}us\tcolumn/vec={:.3}",
        s_col / s_vec
    );
    println!(
        "append\ttokens={total}\tvec={a_vec:.2}us\tcolumn={a_col:.2}us\tcolumn/vec={:.3}",
        a_col / a_vec
    );
    println!(
        "cow\ttokens={total}\tvec_clone={cow_vec:.2}us\tcolumn_clone={cow:.2}us\tcolumn/vec={:.3}",
        cow / cow_vec
    );
}
