// matmul_reg2d.metal:矩阵乘第 4 级,寄存器分块(二维):每个线程算 C 的 4×4 一小块。
// 对应 siboehm 的 kernel 5(2D blocktiling)。
//
// 这一级的想法:上一级一个线程算一列 8 个,每个 k 从 threadgroup 内存读 1 + 8 = 9 个数,做 8 次乘加。
// 改成算 TM × TN = 4 × 4 的方块:每个 k 读 As 里本块的 4 行、Bs 里本块的 4 列,共 8 个数放进寄存器,
// 两两相乘(外积)是 16 次乘加,每次乘加只读 0.5 个数。输出一样多,排成方块能共用更多输入。
//
// 一个 threadgroup 算 64 × 64,每个线程 4×4 = 16 个,共 (64/4)·(64/4) = 256 个线程。
// 每轮沿 K 搬 BK = 16:As、Bs 各 64·16 = 1024 个数,线程比数少,所以每个线程隔 256 个搬一个,A、B 各搬 4 个。
//
// siboehm 用 TM = TN = 8(每个线程 64 个累加器)。本机实测这样反而比上一级还慢:同是 256 个线程,
// 每线程累加器 16、32、36 个时速度差不多,48、56、64 个时降到六分之一到四分之一(N = 2048、4096);
// 这期间 pipeline 报的 maxTotalThreadsPerThreadgroup 一直是 1024,没有因为寄存器用得多而变小。原因没查明(每线程寄存器
// 用得多是常见的解释,这里没有工具证实,Apple 也没公开每个 GPU 核的寄存器数)。
// 4×4 之外,64/128/8/4/8、128/64/8/8/4 这几组(BM/BN/BK/TM/TN)实测和它在测量波动之内,取了最对称的一组。
//
// 等价的 CUDA 写法:
//
//   #define BM 64
//   #define BN 64
//   #define BK 16
//   #define TM 4
//   #define TN 4
//   #define THREADS ((BM / TM) * (BN / TN))              // 256
//   __global__ void matmul_reg2d(unsigned int M, unsigned int N, unsigned int K,
//                                const float* A, const float* B, float* C)
//   {
//       __shared__ float As[BM][BK];
//       __shared__ float Bs[BK][BN];
//       unsigned int tid = threadIdx.x;
//       unsigned int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
//       unsigned int tcol = tid % (BN / TN), trow = tid / (BN / TN);   // 管 C 块里的第几个 4×4
//       float acc[TM][TN] = {}, a[TM], b[TN];
//       for (unsigned int k0 = 0; k0 < K; k0 += BK) {
//           for (unsigned int i = tid; i < BM * BK; i += THREADS) {
//               unsigned int r = i / BK, c = i % BK;
//               As[r][c] = (row0 + r < M && k0 + c < K) ? A[(row0 + r) * K + k0 + c] : 0.0f;
//           }
//           for (unsigned int i = tid; i < BK * BN; i += THREADS) {
//               unsigned int r = i / BN, c = i % BN;
//               Bs[r][c] = (k0 + r < K && col0 + c < N) ? B[(k0 + r) * N + col0 + c] : 0.0f;
//           }
//           __syncthreads();
//           for (unsigned int k = 0; k < BK; ++k) {
//               for (unsigned int i = 0; i < TM; ++i) a[i] = As[trow * TM + i][k];
//               for (unsigned int j = 0; j < TN; ++j) b[j] = Bs[k][tcol * TN + j];
//               for (unsigned int i = 0; i < TM; ++i)
//                   for (unsigned int j = 0; j < TN; ++j)
//                       acc[i][j] += a[i] * b[j];
//           }
//           __syncthreads();
//       }
//       for (unsigned int i = 0; i < TM; ++i)
//           for (unsigned int j = 0; j < TN; ++j) {
//               unsigned int r = row0 + trow * TM + i, c = col0 + tcol * TN + j;
//               if (r < M && c < N) C[r * N + c] = acc[i][j];
//           }
//   }
//
//   matmul_reg2d<<<dim3((N + 63) / 64, (M + 63) / 64), 256>>>(M, N, K, d_A, d_B, d_C);

#include <metal_stdlib>
using namespace metal;

constant constexpr uint BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
constant constexpr uint THREADS = (BM / TM) * (BN / TN);   // 256。主机端的 block 必须是这个数,见 layer3_blas.py

kernel void matmul_reg2d(constant uint&      M [[buffer(0)]],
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
    uint tcol = tid % (BN / TN), trow = tid / (BN / TN);
    float acc[TM][TN] = {}, a[TM], b[TN];
    for (uint k0 = 0; k0 < K; k0 += BK) {
        for (uint i = tid; i < BM * BK; i += THREADS) {
            uint r = i / BK, c = i % BK;
            As[r][c] = (row0 + r < M && k0 + c < K) ? A[(row0 + r) * K + k0 + c] : 0.0f;
        }
        for (uint i = tid; i < BK * BN; i += THREADS) {
            uint r = i / BN, c = i % BN;
            Bs[r][c] = (k0 + r < K && col0 + c < N) ? B[(k0 + r) * N + col0 + c] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < BK; ++k) {
            for (uint i = 0; i < TM; ++i) a[i] = As[trow * TM + i][k];
            for (uint j = 0; j < TN; ++j) b[j] = Bs[k][tcol * TN + j];
            for (uint i = 0; i < TM; ++i)
                for (uint j = 0; j < TN; ++j)
                    acc[i][j] += a[i] * b[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < TM; ++i)
        for (uint j = 0; j < TN; ++j) {
            uint r = row0 + trow * TM + i, c = col0 + tcol * TN + j;
            if (r < M && c < N) C[r * N + c] = acc[i][j];
        }
}
