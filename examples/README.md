# examples

実行可能なサンプルを置きます。各サンプルは `cargo run -p <crate> --example <name>` で動く形にします。

| サンプル | 内容 | フェーズ |
| --- | --- | --- |
| `tensor_basics.rs` | テンソルの生成と基本演算 | 1 |
| `autograd_mlp.rs` | 小さな MLP の学習 | 2 |
| `train_tiny_lm.rs` | 小規模 LM の事前学習 | 3 |
| `generate.rs` | 自己回帰生成 | 3 |
| `distributed_train.rs` | 2 ノードでの分散学習 | 5 |

サンプルはテストとしても実行できるようにし、CI では短時間で終わるものだけを回します。
