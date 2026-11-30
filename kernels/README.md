# kernels

GPU・SIMD 向けカーネルのソースを置きます。

| ディレクトリ | 内容 | フェーズ |
| --- | --- | --- |
| `cpu/` | スカラー / SIMD の参照実装 | 1 |
| `vulkan/` | GLSL / SPIR-V | 4 |
| `cuda/` | CUDA C（Driver API で読み込む） | 4 |
| `hip/` | HIP C++ | 7 |
| `levelzero/` | SPIR-V（Level Zero） | 7 |

カーネルは Rust 側の `nexyra-kernel` が記述するインターフェースと対応させます。
ビルド手順は各ディレクトリの README に書きます。
