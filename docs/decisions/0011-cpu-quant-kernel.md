# 0011. CPU 量子化推論の行列積は AVX2 とし、参照実装と経路を分ける

- 日付: 2026-12-06
- 状態: 採用

## 背景

`QuantizedMatmul` の CPU 実装が 2 つあった。

- `nexyra_compute::CpuQuantizedMatmul`: ポータブルなスカラー三重ループ。
  クレートの説明は「バックエンド抽象」で、`#![forbid(unsafe_code)]` のため
  SIMD を置けない
- `nexyra_backend_cpu::int8`: AVX2 の `dot`（`vpmaddwd`）を持つが、
  `examples/int8_bench` からしか使われていない

`CpuBackend::matmul_i8` / `matmul_i4_packed` は前者に委譲していたので、
CLI / API の `--quantized`（本番経路）もスカラーだった。計測すると
**AVX2 版が 5.3 倍速く**、INT4 は出力行ごとのニブル展開がカーネル費用の
97% を占めていた（`benchmarks/models/quant_cpu.md`）。

## 決定

- **速い経路は `nexyra-backend-cpu` が持つ。** `CpuBackend::matmul_i8` /
  `matmul_i4_packed` は `int8::matmul_nk` / `int8::matmul_i4_nk` を呼ぶ。
  - `matmul_nk`: 量子化の重みは `[n, k]`（1 出力分が連続）なので転置せず、
    出力ごとに AVX2 の `dot` を呼ぶ
  - `matmul_i4_nk`: 行を SSE2 で 32 ニブルずつ展開してから `dot` を呼ぶ。
    SSE2 にバイトシフトがないため、下位 / 上位ニブルを
    `_mm_unpacklo/hi_epi8` で interleave し、`_mm_cmpgt_epi8` + `_mm_sub_epi8`
    で 4 ビット符号拡張する
- **`CpuQuantizedMatmul`（スカラー）は参照実装として残す。** 正しさの比較基準、
  および `unsafe` を持たない経路として必要なため。
- 本番経路の結果は参照実装と**ビット一致**する（整数演算なので許容誤差が要らない）。
  `quant_bench` と各クレートのテストで照合する。

## 代償

- `nexyra-compute`（抽象クレート）に速い実装が置けないため、経路が 2 つに分かれる。
  参照実装を渡し忘れると（`forward_with` に `&CpuQuantizedMatmul` を渡す）遅い側が
  使われる。既定の `QuantizedTransformerLm::forward` は参照実装を使う。
- `int8::matmul`（`[k, n]` 版）は毎回 B を転置するため、推論の経路では使わない。
  `[n, k]` 版を新設した。

## 検討した代替案

- `nexyra-compute` に SIMD を置く: `#![forbid(unsafe_code)]` を外す必要があり、
  抽象クレートの安全方針を緩める。却下
- `CpuQuantizedMatmul` を `nexyra-backend-cpu` に移し、`nexyra-lm` を
  バックエンドに依存させる: モデルクレートが具体的なバックエンドを掴むことになり、
  レイヤーが反転する。却下
- 毎回転置する `[k, n]` のまま最適化する: 重みを毎ステップ書き換える費用が
  残る。`[n, k]` なら転置自体が不要。却下
- INT4 を展開せずパックのまま内積する: カーネルが複雑になる。SSE2 の展開で
  アンパックが 213µs → 14µs になり経路全体が 6 倍になったので、当面は不要。
