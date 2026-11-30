# examples

実行可能なサンプルは各クレートの `examples/` に置きます。
`cargo run -p <crate> --example <name>` で実行できます。

| サンプル | クレート | 内容 | フェーズ |
| --- | --- | --- | --- |
| `tensor_basics` | `nexyra-tensor` | テンソルの生成・転置・整形 | 1 |
| `matmul` | `nexyra-backend-cpu` | 行列積・ReLU・softmax | 1 |
| `xor` | `nexyra-optimizer` | 2 層 MLP を AdamW で XOR 学習 | 2 |
| `tiny_lm` | `nexyra-cli` | BPE 学習 → LM 学習 → 保存 → 生成（KV cache）の一気通貫 | 3 |
| `add` | `nexyra-backend-vulkan` | Vulkan Compute で a+b を実行（デバイス一覧付き） | 4 |
| `matmul_bench` | `nexyra-backend-vulkan` | Vulkan matmul の時間と GFLOP/s | 4 |
| `add_bench` | `nexyra-backend-vulkan` | Vulkan add の呼び出しあたり時間とプール統計 | 4 |
| `add_batch_bench` | `nexyra-backend-vulkan` | 単発 vs 一括 submit の比較 | 4 |
| `serve_echo` | `nexyra-api` | OpenAI 互換サーバー（固定応答） | 8 |
| `distributed_train` | `nexyra-train` | 2 ノードでの分散学習（予定） | 5 |

このディレクトリ自体にはコードを置かず、サンプルの一覧と方針だけを管理します。
