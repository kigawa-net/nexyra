# benchmarks

性能測定を置きます。測定条件（CPU・GPU・メモリ・OS・コミット）を必ず記録します。

```text
benchmarks/
├── micro/          演算単位のマイクロベンチマーク（Phase 1）
├── models/         モデル規模のスループット（Phase 3）と行列積・グラフ演算・Attention のカーネル
└── distributed/    分散時のスケーリング効率（Phase 5）
```

指標は [docs/testing.md](../docs/testing.md) の検証マトリクスに合わせます。
結果は数値と単位、比較対象（前回・参照実装）をセットで残します。

## 実行

```bash
./scripts/bench.sh            # CPU の f32 matmul と INT8 カーネル
./scripts/bench.sh --vulkan   # Vulkan の matmul / add / add_batch も実行

# モデル規模のバッチ推論スループット（結果は benchmarks/models/ に残す）
cargo test --release -p nexyra-infer --test batch_bench -- --ignored --nocapture

# デコード 1 ステップの時間（系列長 64、最小値）
cargo test --release -p nexyra-infer --test decode_bench -- --ignored --nocapture

# AVX2 matmul のタイル vs 参照実装（同一プロセス内で交互に計測）
cargo test --release -p nexyra-backend-cpu --test kernel_bench -- --ignored --nocapture

# グラフ演算の費用（借用版の効果は変更前後の worktree で交互に）
cargo test --release -p nexyra-infer --test ops_bench -- --ignored --nocapture

# Attention のスコアループ単体の費用
cargo test --release -p nexyra-infer --test attn_cost -- --ignored --nocapture

# 量子化行列積（スカラー参照 vs AVX2、INT4 の展開費用）
cargo test --release -p nexyra-backend-cpu --test quant_bench -- --ignored --nocapture

# 量子化のデコード 1 ステップ（系列長 100、最小値）
cargo test --release -p nexyra-infer --test quant_decode_bench -- --ignored --nocapture

# 1 ステップの内訳（Attention / FFN / 埋め込み / LM head / グラフ演算の費用）
cargo test --release -p nexyra-infer --test step_breakdown -- --ignored --nocapture
```

`--release` でビルドされる。Vulkan はドライバとデバイスが必要で、
`libvulkan` を dlopen できなければ該当のベンチだけが失敗する。
