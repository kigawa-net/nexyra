# バッチ推論スループット（CPU）

`BatchRunner` のバッチサイズごとの生成スループットです。数値は環境依存なので、
条件を合わせて再測定してください。

## 条件

- 日付: 2026-12-05
- CPU: 12th Gen Intel(R) Core(TM) i7-12700
- OS: Linux 7.0.0-38-generic
- Rust: stable（`rust-toolchain.toml`）
- ビルド: `--release`
- 実装: `crates/nexyra-infer/tests/batch_bench.rs`
- モデル: ランダム初期化（学習なし）
- プロンプト: 8 トークン、greedy、prefill と decode を含む
- 各バッチで 3 回測り、最速を採用

## 実行

```bash
cargo test --release -p nexyra-infer --test batch_bench -- --ignored --nocapture
```

## 結果

### small（hidden 128・4 層・8 ヘッド・vocab 1024・max_new 32）

| batch | tokens | time (ms) | tokens/sec | batch 1 比 |
| --- | --- | --- | --- | --- |
| 1 | 32 | 8.5 | 3743 | 1.00x |
| 2 | 64 | 12.5 | 5118 | 1.37x |
| 4 | 128 | 20.5 | 6239 | 1.67x |
| 8 | 256 | 35.9 | 7135 | 1.91x |

### medium（hidden 256・6 層・8 ヘッド・vocab 2048・max_new 16）

| batch | tokens | time (ms) | tokens/sec | batch 1 比 |
| --- | --- | --- | --- | --- |
| 1 | 16 | 27.6 | 580 | 1.00x |
| 2 | 32 | 38.4 | 832 | 1.44x |
| 4 | 64 | 63.2 | 1012 | 1.75x |
| 8 | 128 | 113.6 | 1127 | 1.94x |

## 所見

> 2026-12-06 追記: AVX2 matmul を 4×16 タイルにした後の再測定は
> [`matmul_kernel.md`](matmul_kernel.md) を参照。下表は変更前の記録。

- batch 8 は batch 1 の約 1.9 倍。ADR 0005 の暫定目標（batch 8 で 3 倍）には
  届いていない。
- linear 層は `[batch, hidden]` でまとめて計算しているが、Attention のスコアと
  value の計算は系列ごとのループで、KV cache のコピーも系列ごとに残る。
- 小さなモデルでは 1 ステップあたりのグラフ構築・アロケーションの割合が大きい。
- 次の改善候補は Attention のバッチ化（系列長が違うためのマスク／集約）と、
  KV cache のブロック化によるコピー削減。
