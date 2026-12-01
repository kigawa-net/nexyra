# benchmarks

性能測定を置きます。測定条件（CPU・GPU・メモリ・OS・コミット）を必ず記録します。

```text
benchmarks/
├── micro/          演算単位のマイクロベンチマーク（Phase 1）
├── models/         モデル規模のスループット（Phase 3）
└── distributed/    分散時のスケーリング効率（Phase 5）
```

指標は [docs/testing.md](../docs/testing.md) の検証マトリクスに合わせます。
結果は数値と単位、比較対象（前回・参照実装）をセットで残します。

## 実行

```bash
./scripts/bench.sh            # CPU の f32 matmul と INT8 カーネル
./scripts/bench.sh --vulkan   # Vulkan の matmul / add / add_batch も実行
```

`--release` でビルドされる。Vulkan はドライバとデバイスが必要で、
`libvulkan` を dlopen できなければ該当のベンチだけが失敗する。
