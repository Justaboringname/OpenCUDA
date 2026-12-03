// matmul_reg1d.metal:矩阵乘第 3 级,寄存器分块(一维):每个线程算 C 同一列上的 8 个元素。
// 对应 siboehm 的 kernel 4(1D blocktiling)。
//
// 这一级的想法:上一级每做一次乘加,要从 threadgroup 内存读两个数(As、Bs 各一个)。它比显存快,
// 但读它仍要占指令和带宽。如果一个线程负责同一列上下相邻的 TM = 8 个输出,每个 k 只要读一次
// Bs[k][列] 放进寄存器,就能和 As 的 8 个数各乘一次:每次乘加读 threadgroup 内存的次数从 2 降到
// (1 + 8) / 8 ≈ 1.1。累加器 acc[8] 是每个线程自己的局部数组(thread 地址空间),编译器尽量放进寄存器。
//
// 一个 threadgroup 算 C 的 BM × BN = 64 × 64 一块,每个线程 8 个,所以是 64·64/8 = 512 个线程,排成一维。
// 每轮沿 K 搬 BK = 8:As 是 64×8、Bs 是 8×64,都正好 512 个数,一个线程搬一个;搬的下标仍按
// 「相邻线程读相邻地址」排。边界的处理和上一级一样:出界搬 0,写 C 时再判断。
// BM、BN、BK、TM 取 siboehm 的值;本机试过 BM = 128、BK = 16、TM = 4 等几组,没有明显更快的。
//
// 等价的 CUDA 写法:
//
//   #define BM 64
//   #define BN 64
//   #define BK 8
//   #define TM 8
//   __global__ void matmul_reg1d(unsigned int M, unsigned int N, unsigned int K,
//                                const float* A, const float* B, float* C)
//   {
//       __shared__ float As[BM][BK];
//       __shared__ float Bs[BK][BN];
//       unsigned int tid = threadIdx.x;                  // 一维 block,512 个线程
//       unsigned int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
//       unsigned int tcol = tid % BN, trow = tid / BN;   // 管第 tcol 列的 trow*TM 到 trow*TM+7 行
//       unsigned int ar = tid / BK, ac = tid % BK;       // 搬 A 的哪个数
//       unsigned int br = tid / BN, bc = tid % BN;       // 搬 B 的哪个数
//       float acc[TM] = {};
//       for (unsigned int k0 = 0; k0 < K; k0 += BK) {
//           As[ar][ac] = (row0 + ar < M && k0 + ac < K) ? A[(row0 + ar) * K + k0 + ac] : 0.0f;
//           Bs[br][bc] = (k0 + br < K && col0 + bc < N) ? B[(k0 + br) * N + col0 + bc] : 0.0f;
//           __syncthreads();
//           for (unsigned int k = 0; k < BK; ++k) {
//               float b = Bs[k][tcol];                   // 读一次,用 TM 次
//               for (unsigned int i = 0; i < TM; ++i)
//                   acc[i] += As[trow * TM + i][k] * b;
//           }
//           __syncthreads();
//       }
//       for (unsigned int i = 0; i < TM; ++i) {
//           unsigned int r = row0 + trow * TM + i, c = col0 + tcol;
//           if (r < M && c < N) C[r * N + c] = acc[i];
//       }
//   }
//
//   matmul_reg1d<<<dim3((N + 63) / 64, (M + 63) / 64), 512>>>(M, N, K, d_A, d_B, d_C);

#include <metal_stdlib>
using namespace metal;

constant constexpr uint BM = 64, BN = 64, BK = 8, TM = 8;
constant constexpr uint THREADS = BM * BN / TM;   // 512。主机端的 block 必须是这个数,见 layer3_blas.py
static_assert(BM * BK == THREADS && BK * BN == THREADS, "每个线程正好搬 A、B 各一个数");

kernel void matmul_reg1d(constant uint&      M [[buffer(0)]],
                         constant uint&      N [[buffer(1)]],
                         constant uint&      K [[buffer(2)]],
                         device const float* A [[buffer(3)]],
                         device const float* B [[buffer(4)]],
                         device float*       C [[buffer(5)]],
                         uint  tid [[thread_index_in_threadgroup]],    // 一维 block 的 threadIdx.x
                         uint2 bid [[threadgroup_position_in_grid]])   // blockIdx
{
    threadgroup float As[BM][BK];
    threadgroup float Bs[BK][BN];
    uint row0 = bid.y * BM, col0 = bid.x * BN;
    uint tcol = tid % BN, trow = tid / BN;
    uint ar = tid / BK, ac = tid % BK;
    uint br = tid / BN, bc = tid % BN;
    float acc[TM] = {};
    for (uint k0 = 0; k0 < K; k0 += BK) {
        As[ar][ac] = (row0 + ar < M && k0 + ac < K) ? A[(row0 + ar) * K + k0 + ac] : 0.0f;
        Bs[br][bc] = (k0 + br < K && col0 + bc < N) ? B[(k0 + br) * N + col0 + bc] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < BK; ++k) {
            float b = Bs[k][tcol];
            for (uint i = 0; i < TM; ++i)
                acc[i] += As[trow * TM + i][k] * b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < TM; ++i) {
        uint r = row0 + trow * TM + i, c = col0 + tcol;
        if (r < M && c < N) C[r * N + c] = acc[i];
    }
}
