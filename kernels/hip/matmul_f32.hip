// nexyra の HIP matmul カーネル（参照実装）。
//
// 契約（nexyra-backend-hip::MATMUL_CONTRACT）:
//   kernel(A, B, C, uint m, uint k, uint n)
//   block = (16, 16, 1)、grid = (ceil(n/16), ceil(m/16), 1)
//   A/B/C は行優先の float、C[m,n] = A[m,k] * B[k,n]
//
// ビルド:
//   hipcc --genco -O3 matmul_f32.hip -o matmul_f32.hsaco

#include <hip/hip_runtime.h>

#define TILE 16

extern "C" __global__ void matmul_f32(const float* __restrict__ a,
                                      const float* __restrict__ b,
                                      float* __restrict__ c,
                                      unsigned int m,
                                      unsigned int k,
                                      unsigned int n) {
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];

    const unsigned int row = blockIdx.y * TILE + threadIdx.y;
    const unsigned int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (unsigned int kb = 0; kb < k; kb += TILE) {
        const unsigned int a_col = kb + threadIdx.x;
        const unsigned int b_row = kb + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();
        for (unsigned int j = 0; j < TILE; ++j) {
            sum += tile_a[threadIdx.y][j] * tile_b[j][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}
