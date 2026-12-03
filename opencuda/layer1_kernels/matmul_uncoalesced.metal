// matmul_uncoalesced.metal:反面教材。和 matmul_naive 只差一处:x 方向管行,y 方向管列。
//
// siboehm 的《How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance》从这个写法起步(他的
// kernel 1),下一步(kernel 2,global memory coalescing)把对应关系对调回来,在 A6000 上快了约 6 倍。
// 本项目的 matmul_naive 一开始就让 x 管列,这一步已经含在第 1 级里了(本文件算第 0 级,是反例)。这个文件留着,是为了量一量
// 写反了在 Apple GPU 上要付多少代价。
//
// x 管谁之所以要紧:同一个 SIMD-group(CUDA 叫 warp)的 32 个线程一起发出访存指令,而分组是按
// 线性编号 x + y·blockDim.x 每 32 个一组。CUDA 编程指南 3.2.2.2 节(按编号连续分 warp)和 2.3.2 节(x 变得最快,threadIdx.y 的步长是 blockDim.x)合起来写明了这一点;MSL 规范 4.1 第
// 5.2.3.6 节只说分组方式由实现决定,本机实测 16×16、32×32、12×5 的 block 都是这样分的。
// x 管列时,同组线程读 B 同一行里相邻的数、写 C 相邻的位置,一组的访存落在一小段连续内存上;
// x 管行时,同组线程读 A 的不同行(地址相隔 K 个 float),写 C 也相隔 N 个 float。
//
// 本机实测(M5 Max,256 到 2048 的方阵,按 GPU 时间):block 32×32(siboehm 的配置)的 GFLOP/s 比 matmul_naive
// 低 34% 到 42%,用时是它的 1.5 到 1.7 倍;同一个 kernel 换成 block 16×16 只低 0 到 8%(只在探索脚本里测过,
// 不在仓库里;后端表里用的是 32×32)。
// 为什么差这么多,没查明(Apple 没公开 GPU 怎样合并访存,也没公开各级缓存的大小)。
//
// 等价的 CUDA 写法(siboehm 的 kernel 1 去掉 alpha、beta):
//
//   __global__ void matmul_uncoalesced(unsigned int M, unsigned int N, unsigned int K,
//                                      const float* A, const float* B, float* C)
//   {
//       unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;   // x 方向管行
//       unsigned int col = blockIdx.y * blockDim.y + threadIdx.y;   // y 方向管列
//       if (row >= M || col >= N) return;
//       float acc = 0.0f;
//       for (unsigned int k = 0; k < K; ++k)
//           acc += A[row * K + k] * B[k * N + col];
//       C[row * N + col] = acc;
//   }
//
//   matmul_uncoalesced<<<dim3((M + 31) / 32, (N + 31) / 32), dim3(32, 32)>>>(M, N, K, d_A, d_B, d_C);

#include <metal_stdlib>
using namespace metal;

kernel void matmul_uncoalesced(constant uint&      M [[buffer(0)]],
                               constant uint&      N [[buffer(1)]],
                               constant uint&      K [[buffer(2)]],
                               device const float* A [[buffer(3)]],
                               device const float* B [[buffer(4)]],
                               device float*       C [[buffer(5)]],
                               uint2 gid [[thread_position_in_grid]])   // (x, y) = (行, 列)
{
    uint row = gid.x;
    uint col = gid.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}
