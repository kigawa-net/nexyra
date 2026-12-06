# CPU 量子化推論のカーネル（AVX2 dot と SSE2 アンパック）

`--quantized i8|i4 --backend cpu`（CLI / API）が使う `CpuBackend` の量子化行列積が
**スカラーの参照実装を経由していた**のを、AVX2 の `dot` と SSE2 のニブル展開に
変えた前後の計測です。

## 背景

- `QuantizedMatmul` の実装が 2 つあった。
  - `nexyra_compute::CpuQuantizedMatmul`: ポータブルな**スカラー三重ループ**（参照実装）
  - `nexyra_backend_cpu::int8`: AVX2 の `dot`（`vpmaddwd`）を持つが、
    `examples/int8_bench` だけから使われていた
- `CpuBackend::matmul_i8` / `matmul_i4_packed` は前者に委譲していたため、
  本番経路（`SelectedBackend::Cpu` → CLI / API）もスカラーだった。
- INT4 はさらに、出力行ごとにニブルを 1 つずつ展開するループが支配的だった
  （後述のとおりカーネル費用の 97%）。

## 変更

- `int8::matmul_nk` / `int8::matmul_i4_nk`: 量子化の重みは `[n, k]`
  （1 出力分が連続）なので**転置せず**、出力ごとに AVX2 の `dot` を呼ぶ。
  従来の `int8::matmul`（`[k, n]` 版）は毎回 B を転置していた。
- `unpack_i4_row`: SSE2 で 32 ニブルずつ展開する。
  下位ニブル / 上位ニブルを `_mm_unpacklo/hi_epi8` で interleave し、
  `_mm_cmpgt_epi8` + `_mm_sub_epi8` で 4 ビット符号拡張する
  （SSE2 にバイトシフトがないため）。`base` が奇数のときは先頭をスカラーで処理。
- `CpuBackend` がこれを呼び、`CpuQuantizedMatmul`（スカラー）は参照実装として残す。
  両者は整数演算なので**ビット一致**する（`quant_bench` の assert で照合）。

## 条件

- 日付: 2026-12-06
- CPU: 12th Gen Intel(R) Core(TM) i7-12700（AVX2 / FMA / SSE2、20 スレッド）
- OS: Linux 7.0.0-38-generic
- ビルド: `--release`
- 注意: 同じホストに別の推論ジョブが走っており load average が 7〜14 と高かった。
  カーネル単体は**同一プロセス内で交互に 31 ラウンド**回して最小値、
  エンドツーエンドは**変更前後のバイナリを交互に 11 回**走らせて中央値
  （偶数回は変更前を先、奇数回は変更後を先）を採った。

## 実行

```bash
# カーネル単体（参照実装と AVX2、アンパック費用の内訳）
cargo test --release -p nexyra-backend-cpu --test quant_bench -- --ignored --nocapture

# デコード 1 ステップ（系列長 100、最小値）
cargo test --release -p nexyra-infer --test quant_decode_bench -- --ignored --nocapture

# f32 のデコード（影響を受けないことの確認）
cargo test --release -p nexyra-infer --test decode_bench -- --ignored --nocapture
```

## 結果（カーネル単体、`quant_bench`、31 ラウンドの最小値）

`x[m,k] × w[n,k] → i32`（スカラー参照 vs AVX2 `dot`）:

| m | k | n | スカラー (µs) | AVX2 (µs) | 倍率 |
| --- | --- | --- | --- | --- | --- |
| 1 | 1024 | 256 | 39.97 | 7.58 | 5.27x |
| 1 | 256 | 1024 | 41.31 | 7.80 | 5.29x |
| 1 | 256 | 2048 | 82.71 | 15.44 | 5.36x |
| 1 | 256 | 32 | 1.32 | 0.27 | 4.86x |
| 1 | 32 | 256 | 2.10 | 1.00 | 2.09x |
| 8 | 256 | 1024 | 330.39 | 61.78 | 5.35x |

INT4 の内訳（`impl` = 行ごとの展開 + AVX2 `dot`、`dot_only` = 展開済み重みで
`dot` だけ、差がアンパック費用）:

| m | k | n | 変更前 impl | dot_only | アンパック | 変更後 impl | アンパック |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024 | 256 | 220.3 | 7.6 | **213.0 (97%)** | 31.3 | 14.4 |
| 1 | 256 | 1024 | 227.3 | 7.9 | **219.5 (97%)** | 32.0 | 13.6 |
| 1 | 256 | 2048 | 455.4 | 15.6 | **439.8 (97%)** | 64.0 | 27.2 |

- 変更前後の行は別の実行（後者の方が負荷が高い。`dot_only` が 7.6 → 16.9µs と
  約 2 倍ぶれている）なので、アンパックの改善は 14 倍以上と読む。

## 結果（デコード 1 ステップ、`quant_decode_bench`、11 回の中央値）

| モデル | mode | 変更前 (µs) | 変更後 (µs) | 倍率 |
| --- | --- | --- | --- | --- |
| small (128 hidden / 4 層) | i8 | 343.7 | 216.3 | 1.59x |
| small | i4 | 1116.1 | 305.5 | **3.65x** |
| medium (256 hidden / 6 層) | i8 | 1901.4 | 908.3 | 2.09x |
| medium | i4 | 5929.4 | 956.4 | **6.20x** |

別の実行（負荷が少し違う）: small i8 1.67x / small i4 3.58x / medium i8 2.85x /
medium i4 6.87x。

- カーネル単体は 5.3 倍だが、エンドツーエンドでは正規化・アテンション・グラフ構築が
  残るので i8 は 1.6〜2.9 倍。
- i4 はアンパックが費用の大半だったので、その除去がそのまま効いた。

## 所見

- **参照実装と本番経路を分けていたことが原因**。`CpuQuantizedMatmul` は
  「正しさの比較基準」として残し、速い経路は `CpuBackend` が持つ。両者は
  整数演算なのでテストでビット一致を確認できる（float と違い許容誤差が要らない）。
- 重みは `[n, k]`（出力行が連続）で保持されているので、転置は不要だった。
  `[k, n]` 版（`int8::matmul`）は毎回 B を転置するため、この経路では使わない。
- f32 のデコード（`decode_bench`）は影響を受けない。f32 の 1 ステップは
  重み読み出し（帯域）が支配的で、`step_breakdown` では
  射影・出力投影の融合は 2〜8% と見積もった。
