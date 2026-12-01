//! 独立したジョブの並行実行。
//!
//! 外部 crate を使わず、`std::thread` とチャネルだけで固定数のワーカーを回す。
//! 提出順に結果を返すため、呼び出し側は順序を気にせずに使える。
//! 学習ステップのデータ準備やチェックポイント保存など、依存のない処理向け。

use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use nexyra_core::{Error, Result};

/// `jobs` を最大 `workers` 個のワーカーで並行実行し、提出順に結果を返す。
///
/// `workers` が 0 ならエラー。ジョブが空なら空を返す。いずれかのワーカーが
/// パニックした場合は `Error::Unsupported`（結果は部分的なものになる）。
pub fn run_parallel<T, F>(jobs: Vec<F>, workers: usize) -> Result<Vec<T>>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    if workers == 0 {
        return Err(Error::invalid_argument(
            "async: workers must be greater than 0",
        ));
    }
    let total = jobs.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let workers = workers.min(total);
    let queue = Arc::new(Mutex::new(
        jobs.into_iter().enumerate().collect::<Vec<_>>().into_iter(),
    ));
    let (tx, rx) = mpsc::channel::<(usize, T)>();

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let queue = Arc::clone(&queue);
        let tx = tx.clone();
        handles.push(std::thread::spawn(move || loop {
            let next = {
                let mut q = match queue.lock() {
                    Ok(q) => q,
                    Err(_) => return,
                };
                q.next()
            };
            let Some((index, job)) = next else {
                return;
            };
            if tx.send((index, job())).is_err() {
                return;
            }
        }));
    }
    drop(tx);

    let mut out: Vec<Option<T>> = (0..total).map(|_| None).collect();
    let mut received = 0usize;
    for (index, value) in rx {
        out[index] = Some(value);
        received += 1;
    }
    for handle in handles {
        if handle.join().is_err() {
            return Err(Error::Unsupported("async: a worker panicked"));
        }
    }
    if received != total {
        return Err(Error::Unsupported("async: some jobs did not finish"));
    }
    Ok(out.into_iter().map(|v| v.expect("all set")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn preserves_submission_order() {
        let jobs: Vec<_> = (0..8u32).map(|i| move || i * i).collect();
        let out = run_parallel(jobs, 3).unwrap();
        assert_eq!(out, vec![0, 1, 4, 9, 16, 25, 36, 49]);
    }

    #[test]
    fn single_worker_and_empty() {
        let jobs: Vec<_> = (0..3u32).map(|i| move || i + 1).collect();
        assert_eq!(run_parallel(jobs, 1).unwrap(), vec![1, 2, 3]);
        let empty: Vec<fn() -> u32> = Vec::new();
        assert!(run_parallel(empty, 4).unwrap().is_empty());
        assert!(run_parallel(vec![|| 1u32], 0).is_err());
    }

    #[test]
    fn runs_all_jobs_concurrently() {
        let counter = Arc::new(AtomicUsize::new(0));
        let jobs: Vec<_> = (0..16)
            .map(|_| {
                let c = Arc::clone(&counter);
                move || c.fetch_add(1, Ordering::SeqCst)
            })
            .collect();
        let out = run_parallel(jobs, 4).unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 16);
        // 各ジョブは 0..16 の一意な値を返す。
        let mut sorted = out;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..16).collect::<Vec<_>>());
    }
}
