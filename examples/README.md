# examples

実行可能なサンプルは各クレートの `examples/` に置きます。
`cargo run -p <crate> --example <name>` で実行できます。

| サンプル | クレート | 内容 | フェーズ |
| --- | --- | --- | --- |
| `tensor_basics` | `nexyra-tensor` | テンソルの生成・転置・整形 | 1 |
| `matmul` | `nexyra-backend-cpu` | 行列積・ReLU・softmax | 1 |
| `xor` | `nexyra-optimizer` | 2 層 MLP を AdamW で XOR 学習 | 2 |
| `train_tiny_lm` | `nexyra-train` | 小規模 LM の事前学習（予定） | 3 |
| `generate` | `nexyra-infer` | 自己回帰生成（予定） | 3 |
| `distributed_train` | `nexyra-train` | 2 ノードでの分散学習（予定） | 5 |

このディレクトリ自体にはコードを置かず、サンプルの一覧と方針だけを管理します。
