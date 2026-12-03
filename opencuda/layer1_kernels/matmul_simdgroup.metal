// matmul_simdgroup.metal:矩阵乘第 5 级,SIMD-group 矩阵函数(simdgroup_matrix)。siboehm 的博客没有这一级。
//
// 这一级的想法:前几级每个线程各算 C 的一个或几个元素,一条 FMA 指令做一次乘加。现在让一整个 SIMD-group
// (32 个线程,CUDA 叫 warp)合起来当一个单位,一次 simdgroup_multiply_accumulate 调用算一个 8×8 小矩阵的
// D = A·B + C。这个 8×8 矩阵(simdgroup_float8x8)的 64 个元素分散在 32 个线程的寄存器里,谁拿哪几个
// 由实现决定,代码里不去猜:只用 simdgroup_load / simdgroup_store 整块搬进搬出。
//
// 其余结构和前两级一样:一个 threadgroup 算 C 的 64×64 一块,沿 K 每轮把 A 的 64×16、B 的 16×64 搬进
// threadgroup 内存,出界的位置填 0。一组 128 个线程,即 4 个 SIMD-group,排成 2×2,每个负责 32×32,
// 也就是 4×4 个 8×8 累加器,一直放在寄存器里。每轮的 BK = 16 分两步,每步取 A 的 4 个 8×8、B 的 4 个 8×8,
// 做 16 次 8×8 乘加。
// 边界:simdgroup_load 自己不查边界,但它只读 threadgroup 内存里那两块,出界的位置已经是 0。写 C 时,
// 整块在界内的 threadgroup 直接 simdgroup_store 到 device;碰到边的,每个 8×8 先存进一小块 threadgroup
// 内存,再由 32 个线程各写 2 个元素,写之前查越界。
// 128 个线程是写死的:搬数据的循环按 128 步进,2×2 的分工假定正好 4 个 SIMD-group(本机 SIMD-group 宽 32)。
// 少发线程不会报错,只会有输出没人算,所以主机端由 layer3_blas.py 保证按 128 发射。
//
// 精度:simdgroup_float8x8 的输入和累加都是 float。本机测过的形状上,结果和 matmul_naive 逐位相同
// (看起来每个输出仍是按 k 从小到大一个个乘加的),但规范没有保证这一点,测试按容差比。
//
// 对应的 CUDA 是 nvcuda::wmma(#include <mma.h>),CUDA 编程指南 5.4.11 节:"C++ warp matrix operations
// leverage Tensor Cores"。对应关系:simdgroup_float8x8 ↔ wmma::fragment,simdgroup_load ↔ load_matrix_sync,
// simdgroup_multiply_accumulate ↔ mma_sync,simdgroup_store ↔ store_matrix_sync,
// make_filled_simdgroup_matrix ↔ fill_fragment。不同之处:
//   1. 尺寸:MSL 只有 8×8×8;wmma 的 half 输入是 16×16×16、32×8×16、8×32×16。
//   2. 精度:wmma 没有 float × float。float 输入只能走 tf32(只有 16×16×8,输入要先用 __float_to_tf32
//      手动转);simdgroup_float8x8 是真的 float。所以下面的 CUDA 写法用 half 输入,和本文件数值上不等价。
//   3. 硬件:wmma 走 Tensor Core。Apple 的技术讲座 "Accelerate your machine learning workloads with the M5
//      and A19 GPUs" 的演示里,simdgroup_matrix 写的版本 "neural accelerator utilization is 0%",
//      全在 ALU 上算。下一级 matmul_mpp.metal 改用 MPP 的 matmul2d,那是 Apple 为 M5 的 Neural Accelerator
//      准备的接口(本项目只在 half 输入时从吞吐间接推断它用上了加速器)。
//
// 最接近的 CUDA 写法(half 输入;按编程指南写的,没有编译过,本机也没有 CUDA。mma_sync 等要整个 warp
// 的 32 个线程都走到):
//
//   #include <mma.h>
//   using namespace nvcuda;
//   __global__ void matmul_wmma_half(unsigned int M, unsigned int N, unsigned int K,
//                                    const float* A, const float* B, float* C)
//   {
//       __shared__ __align__(32) half As[64 * 16];          // A 块,64 行 × 16 列
//       __shared__ __align__(32) half Bs[16 * 64];          // B 块,16 行 × 64 列
//       __shared__ __align__(32) float Cs[4][16 * 16];      // 写 C 的中转,每个 warp 一块
//       unsigned int row0 = blockIdx.y * 64, col0 = blockIdx.x * 64;
//       unsigned int warp = threadIdx.x / 32;               // 4 个 warp 排成 2×2,各管 32×32
//       unsigned int wr = (warp / 2) * 32, wc = (warp % 2) * 32;
//       wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];   // 32×32 = 2×2 个 16×16
//       for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
//       for (unsigned int k0 = 0; k0 < K; k0 += 16) {
//           for (unsigned int i = threadIdx.x; i < 64 * 16; i += 128) {    // 出界填 0
//               unsigned int r = row0 + i / 16, c = k0 + i % 16;
//               As[i] = __float2half(r < M && c < K ? A[r * K + c] : 0.0f);
//               r = k0 + i / 64; c = col0 + i % 64;
//               Bs[i] = __float2half(r < K && c < N ? B[r * N + c] : 0.0f);
//           }
//           __syncthreads();
//           wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
//           wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[2];
//           #pragma unroll
//           for (int i = 0; i < 2; ++i) {
//               wmma::load_matrix_sync(a[i], As + (wr + 16 * i) * 16, 16);   // 最后一个参数是行距 ldm
//               wmma::load_matrix_sync(b[i], Bs + wc + 16 * i, 64);
//           }
//           #pragma unroll
//           for (int i = 0; i < 2; ++i)
//               #pragma unroll
//               for (int j = 0; j < 2; ++j)
//                   wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
//           __syncthreads();
//       }
//       #pragma unroll
//       for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {   // 先存进共享内存,再查越界写回
//           wmma::store_matrix_sync(Cs[warp], acc[i][j], 16, wmma::mem_row_major);
//           __syncwarp();
//           for (unsigned int e = threadIdx.x % 32; e < 256; e += 32) {
//               unsigned int r = row0 + wr + 16 * i + e / 16, c = col0 + wc + 16 * j + e % 16;
//               if (r < M && c < N) C[r * N + c] = Cs[warp][e];
//           }
//           __syncwarp();
//       }
//   }
//
//   matmul_wmma_half<<<dim3((N + 63) / 64, (M + 63) / 64), 128>>>(M, N, K, d_A, d_B, d_C);

#include <metal_stdlib>
using namespace metal;

constant constexpr uint BM = 64, BN = 64, BK = 16;
constant constexpr uint THREADS = 128;   // 4 个 SIMD-group。主机端的 block 必须是这个数,见 layer3_blas.py

// 次数固定的小循环都要展开。这不是可有可无的优化:a[4]、b[4]、acc[4][4] 是 simdgroup 矩阵的数组,循环不展开,
// 下标就不是编译期常量。本机实测不展开慢了一个数量级,推测是数组被放到了寄存器以外的内存里(Metal 不给
// 寄存器和溢出的统计,没查证)。CUDA 里同理:编程指南讲 local memory 时说,编译器 "cannot determine that they
// are indexed with constant quantities" 的数组会放进 local memory(在显存里),所以上面写了 #pragma unroll。
#define UNROLL _Pragma("clang loop unroll(full)")

kernel void matmul_simdgroup(constant uint&      M [[buffer(0)]],
                             constant uint&      N [[buffer(1)]],
                             constant uint&      K [[buffer(2)]],
                             device const float* A [[buffer(3)]],
                             device const float* B [[buffer(4)]],
                             device float*       C [[buffer(5)]],
                             uint2 bid  [[threadgroup_position_in_grid]],     // blockIdx
                             uint  tid  [[thread_index_in_threadgroup]],      // threadIdx.x,0 到 127
                             uint  sg   [[simdgroup_index_in_threadgroup]],   // warp 编号,0 到 3
                             uint  lane [[thread_index_in_simdgroup]])        // lane 编号,0 到 31
{
    threadgroup float As[BM * BK];
    threadgroup float Bs[BK * BN];
    threadgroup float Cs[4 * 64];                     // 碰到边时写 C 的中转,每个 SIMD-group 一块 8×8
    uint row0 = bid.y * BM, col0 = bid.x * BN;
    uint sg_row = (sg / 2) * 32, sg_col = (sg % 2) * 32;   // 本 SIMD-group 管块里的哪个 32×32

    simdgroup_float8x8 acc[4][4];
    UNROLL for (uint i = 0; i < 4; ++i)
        UNROLL for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += BK) {
        for (uint i = tid; i < BM * BK; i += THREADS) {   // 每个线程搬 A、B 各 8 个,相邻线程读相邻地址
            uint r = row0 + i / BK, c = k0 + i % BK;
            As[i] = (r < M && c < K) ? A[r * K + c] : 0.0f;
        }
        for (uint i = tid; i < BK * BN; i += THREADS) {
            uint r = k0 + i / BN, c = col0 + i % BN;
            Bs[i] = (r < K && c < N) ? B[r * N + c] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            UNROLL for (uint i = 0; i < 4; ++i)   // 从 As 的第 sg_row + 8i 行、第 kk 列起读 8×8,行距 BK
                simdgroup_load(a[i], As + (sg_row + 8 * i) * BK + kk, BK);
            UNROLL for (uint j = 0; j < 4; ++j)
                simdgroup_load(b[j], Bs + kk * BN + sg_col + 8 * j, BN);
            UNROLL for (uint i = 0; i < 4; ++i)
                UNROLL for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);   // acc = a·b + acc
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 + BM <= M && col0 + BN <= N) {           // 整块在界内:直接存,C 的行距是 N
        UNROLL for (uint i = 0; i < 4; ++i)
            UNROLL for (uint j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], C + (row0 + sg_row + 8 * i) * N + col0 + sg_col + 8 * j, N);
        return;                                        // 条件对全组一样,后面也没有屏障
    }
    threadgroup float* mine = Cs + sg * 64;
    UNROLL for (uint i = 0; i < 4; ++i)
        UNROLL for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], mine, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);   // 本 SIMD-group 存完才能读
            for (uint e = lane; e < 64; e += 32) {
                uint r = row0 + sg_row + 8 * i + e / 8, c = col0 + sg_col + 8 * j + e % 8;
                if (r < M && c < N) C[r * N + c] = mine[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);   // 读完了,下一块才能覆盖
        }
}
