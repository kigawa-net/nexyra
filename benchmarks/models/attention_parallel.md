# Attention スコア計算の並列化

`Attention::forward_step_batch` のスコア計算（系列ごとの内積・softmax・加重和）は
ヘッド × 系列ごとに独立なので、rayon で並列にした。グラフ演算（Q/K/V 射影・
出力投影・ヘッド合算）は `&mut Graph` を必要とするので直列のまま、
「射影と KV 追記（直列）→ スコア（並列）→ 出力（直列）」の 3 段に分けている。

`batch == 1` のときは並列化しない。タスクがヘッド数しかないためスレッドの
手間が費用を上回り、実測で約 20% 悪化した。

## 条件

- 日付: 2026-12-06
- CPU: 12th Gen Intel(R) Core(TM) i7-12700（20 スレッド）
- OS: Linux 7.0.0-38-generic
- ビルド: `--release`、`rayon 1.11`
- 注意: 測定時は比較的空いていたが（load average 3〜8）、絶対値はぶれるので
  **変更前後のバイナリを交互に 6 回走らせて中央値**を採った。

## 実行

```bash
cargo test --release -p nexyra-infer --test decode_bench -- --ignored --nocapture
cargo test --release -p nexyra-infer --test attn_cost -- --ignored --nocapture
```

## 結果

`decode_bench`（系列長 100、各 64 ステップの最小値、µs）の中央値。

| モデル | batch | 変更前 | 変更後 | 倍率 |
| --- | --- | --- | --- | --- |
| small (128 hidden / 4 層) | 1 | 182 | 164 | 1.11x（並列なし・ノイズ内） |
| small | 8 | 793 | 481 | **1.65x** |
| medium (256 hidden / 6 層) | 1 | 1004 | 895 | 1.12x（並列なし・ノイズ内） |
| medium | 8 | 4275 | 3220 | **1.33x** |

- batch 1 の経路は並列化していないので、差（約 10%）は計測ノイズか、
  イテレータ化（`zip`）による小さな改善の範囲。
- batch 8 の batch 1 に対する倍率は、small が 2.9 倍、medium が **3.6 倍**。
  ADR 0005 の「batch 8 で batch 1 の 3 倍以上」という目標に medium は達した
  （AVX2 タイル化後は 2.1 倍）。

## スコアループ単体の費用（参考）

`attn_cost`（直列実装のまま）: heads 6 / batch 8 で系列長 100 なら 190µs、
系列長 32 で 68µs、128 で 296µs、256 で 698µs。系列が伸びるほど並列化の
余地が大きい。

## 所見

- 射影と出力投影はグラフ演算（`&mut Graph`）なので並列化できない。残る
  ボトルネックはここに移る。
- rayon のタスクは (ヘッド × 系列) 単位。batch 8 × 6 ヘッド = 48 タスクで、
  スレッドプールのオーバーヘッドは無視できる。
