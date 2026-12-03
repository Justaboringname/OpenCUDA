// matmul_smem.metal:矩阵乘第 2 级,线程组共享内存分块。对应 siboehm 的 kernel 3(SMEM caching)。
//
// 这一级的想法:朴素版里,C 同一行的 N 个线程各自从显存读一遍 A 的这一行,同一列的 M 个线程各自读一遍
// B 的这一列,同一个数被反复读。现在让一个 32×32 的 threadgroup 合作:每轮先把 A 的一块 32×32、
// B 的一块 32×32 搬进 threadgroup 内存(CUDA 的 __shared__,在芯片上,本组线程共用),每个线程只搬两个数;
// 全组搬完后,各线程在这两块里做 32 次乘加;全组算完,再搬下一块。沿 K 走完,C 的这一块就算好了。
// 每个数从显存读的次数降到朴素版的 1/32(朴素版有多少被缓存接住,Apple 没公开,这里没法算)。
//
// 两道屏障缺一不可:第一道保证开始读时整块都搬完了;第二道保证没有线程在别人还在读的时候,
// 就把下一块搬进来覆盖掉。屏障写在 if 外面,组里每个线程每轮都要走到(规矩同 reduce_sum.metal)。
// M、N、K 不是 32 的倍数时,出界的位置搬 0 进来:多乘几个 0 不改变结果,内层循环就不用判断边界。
// 出界的线程也不能提前 return,它要帮忙搬数、走到屏障,只在最后写 C 时判断。
// 搬数时 x 方向(tid.x)仍然对应内存里连续的那一维,A、B 都是相邻线程读相邻地址。
//
// TILE 试过 8、16、32,本机 32 最快。32×32 = 1024 个线程,正好是本机 threadgroup 的上限;
// 两块共占 8 KB threadgroup 内存,上限是 32 KB(MTLDevice.maxThreadgroupMemoryLength,本机查得)。
//
// 等价的 CUDA 写法:
//
//   #define TILE 32
//   __global__ void matmul_smem(unsigned int M, unsigned int N, unsigned int K,
//                               const float* A, const float* B, float* C)
//   {
//       __shared__ float As[TILE][TILE];
//       __shared__ float Bs[TILE][TILE];
//       unsigned int tx = threadIdx.x, ty = threadIdx.y;
//       unsigned int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
//       float acc = 0.0f;
//       for (unsigned int k0 = 0; k0 < K; k0 += TILE) {
//           As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.0f;
//           Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;
//           __syncthreads();
//           for (unsigned int k = 0; k < TILE; ++k)
//               acc += As[ty][k] * Bs[k][tx];
//           __syncthreads();
//       }
//       if (row < M && col < N) C[row * N + col] = acc;
//   }
//
//   matmul_smem<<<dim3((N + 31) / 32, (M + 31) / 32), dim3(32, 32)>>>(M, N, K, d_A, d_B, d_C);

#include <metal_stdlib>
using namespace metal;

constant constexpr uint TILE = 32;   // 主机端的 block 必须是 (TILE, TILE),见 layer3_blas.py

kernel void matmul_smem(constant uint&      M [[buffer(0)]],
                        constant uint&      N [[buffer(1)]],
                        constant uint&      K [[buffer(2)]],
                        device const float* A [[buffer(3)]],
                        device const float* B [[buffer(4)]],
                        device float*       C [[buffer(5)]],
                        uint2 tid [[thread_position_in_threadgroup]],   // threadIdx
                        uint2 bid [[threadgroup_position_in_grid]])     // blockIdx
{
    threadgroup float As[TILE][TILE];   // __shared__ float As[TILE][TILE];
    threadgroup float Bs[TILE][TILE];
    uint row = bid.y * TILE + tid.y;
    uint col = bid.x * TILE + tid.x;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += TILE) {
        As[tid.y][tid.x] = (row < M && k0 + tid.x < K) ? A[row * K + k0 + tid.x] : 0.0f;
        Bs[tid.y][tid.x] = (k0 + tid.y < K && col < N) ? B[(k0 + tid.y) * N + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);   // __syncthreads();
        for (uint k = 0; k < TILE; ++k)
            acc += As[tid.y][k] * Bs[k][tid.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
