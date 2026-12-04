// matmul_naive.metal:C[M×N] = A[M×K] · B[K×N],全部行主序。
// 最朴素的写法:一个线程算 C 的一个元素,用二维 grid。矩阵乘阶梯后面几级(smem、reg1d……)在它的基础上优化。
//
// 等价的 CUDA 写法:
//
//   __global__ void matmul_naive(unsigned int M, unsigned int N, unsigned int K,
//                                const float* A, const float* B, float* C)
//   {
//       unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;   // x 方向管列
//       unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;   // y 方向管行
//       if (row >= M || col >= N) return;                           // 边上的 block 会多出线程
//       float acc = 0.0f;
//       for (unsigned int k = 0; k < K; ++k)
//           acc += A[row * K + k] * B[k * N + col];
//       C[row * N + col] = acc;
//   }
//
//   // 主机端:16×16 的 block,block 个数向上取整。注意 dim3 是 (x, y),也就是 (列, 行)
//   dim3 block(16, 16);
//   dim3 grid((N + 15) / 16, (M + 15) / 16);
//   matmul_naive<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
//
// 让 x 方向管列:同一行里相邻的线程读 B 的相邻元素、写 C 的相邻元素,访存是连续的。

#include <metal_stdlib>
using namespace metal;

kernel void matmul_naive(constant uint&      M [[buffer(0)]],
                         constant uint&      N [[buffer(1)]],
                         constant uint&      K [[buffer(2)]],
                         device const float* A [[buffer(3)]],
                         device const float* B [[buffer(4)]],
                         device float*       C [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]])   // (x, y) = (列, 行)
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}
