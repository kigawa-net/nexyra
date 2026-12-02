//! 疑似 WAN 遅延下の AllReduce スループット。
//!
//! `cargo run --release -p nexyra-collective --example wan_all_reduce`
//!
//! 3 ランクのリングをメモリ上のチャネルで作り、1 メッセージごとに遅延を
//! 入れて AllReduce の時間と実効スループットを表示する。実際の TCP や
//! パケット損失は含まない。

use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use nexyra_collective::{all_reduce_sum, RingLink};
use nexyra_core::Result;

struct SimLink {
    tx: Sender<Vec<f32>>,
    rx: Receiver<Vec<f32>>,
    delay: Duration,
}

impl RingLink for SimLink {
    fn send_next(&mut self, chunk: &[f32]) -> Result<()> {
        thread::sleep(self.delay);
        self.tx
            .send(chunk.to_vec())
            .map_err(|e| nexyra_core::Error::io(format!("wan send: {e}")))
    }

    fn recv_prev(&mut self) -> Result<Vec<f32>> {
        self.rx
            .recv()
            .map_err(|e| nexyra_core::Error::io(format!("wan recv: {e}")))
    }
}

fn run(world: usize, len: usize, delay: Duration) -> f64 {
    let mut senders = Vec::with_capacity(world);
    let mut receivers: Vec<Option<Receiver<Vec<f32>>>> = Vec::with_capacity(world);
    for _ in 0..world {
        let (tx, rx) = mpsc::channel();
        senders.push(tx);
        receivers.push(Some(rx));
    }
    let mut handles = Vec::with_capacity(world);
    for rank in 0..world {
        let tx = senders[rank].clone();
        let rx = receivers[(rank + world - 1) % world]
            .take()
            .expect("receiver");
        let mut link = SimLink { tx, rx, delay };
        let mut data: Vec<f32> = (0..len).map(|i| (rank * 1000 + i) as f32).collect();
        handles.push(thread::spawn(move || {
            all_reduce_sum(&mut link, rank, world, &mut data).unwrap();
            data
        }));
    }
    let start = Instant::now();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let elapsed = start.elapsed().as_secs_f64();
    let want: Vec<f32> = (0..len)
        .map(|i| (0..world).map(|r| (r * 1000 + i) as f32).sum())
        .collect();
    for data in results {
        for (a, b) in data.iter().zip(&want) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }
    elapsed
}

fn main() {
    let world = 3;
    let len = 48_000;
    println!(
        "world {world}, {len} floats ({} KiB per reduce)",
        len * 4 / 1024
    );
    for ms in [1u64, 5, 20, 50] {
        let delay = Duration::from_millis(ms);
        let runs = 3;
        let mut total = 0.0;
        for _ in 0..runs {
            total += run(world, len, delay);
        }
        let secs = total / runs as f64;
        // 全ランクが len 個の f32 を送受信する。実効はデータ量 / 時間。
        let bytes = (len * 4) as f64;
        println!(
            "delay {ms:>2} ms/message: {:8.3} ms  {:8.2} MiB/s",
            secs * 1e3,
            bytes / secs / (1024.0 * 1024.0)
        );
    }
}
