# kernels/hip

HIP C++ のカーネルです。Rust 側は `hipcc --genco` で作った HSACO を
`hipModuleLoadData` で読み込みます（`nexyra-backend-hip`）。

## ビルド

```bash
hipcc --genco -O3 matmul_f32.hip -o matmul_f32.hsaco
```

## matmul_f32

`nexyra-backend-hip::MATMUL_CONTRACT` に対応します。

- シグネチャ: `matmul_f32(const float* a, const float* b, float* c, uint m, uint k, uint n)`
- `blockDim = (16, 16, 1)`、`gridDim = (ceil(n/16), ceil(m/16), 1)`
- `C[m,n] = A[m,k] * B[k,n]`（行優先、16×16 の共有メモリタイル）

## 実行と比較

```bash
NEXYRA_HIP_HSACO=kernels/hip/matmul_f32.hsaco \
    cargo test -p nexyra-backend-hip hsaco_matmul_matches_cpu_when_provided

NEXYRA_HIP_HSACO=kernels/hip/matmul_f32.hsaco \
    cargo run --release -p nexyra-backend-hip --example hsaco_matmul_bench -- \
    kernels/hip/matmul_f32.hsaco
```

`NEXYRA_HIP_HSACO` が無い環境ではテストは何もせず成功します。
