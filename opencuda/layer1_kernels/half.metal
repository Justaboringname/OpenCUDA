// half.metal:混合精度训练用的矩阵乘。A、B 是 half,按 float 累加,C 是 float;可以带转置标志,可以一次算一批。
// 第 4 层打开混合精度(layer4_half.set_matmul("half"))后,Linear 和注意力的矩阵乘、连同它们的反向,都走这里。
// 和阶梯第 7 级 matmul_mpp_half(matmul_mpp.metal)是同一个 Metal 4 的 matmul2d,配置一样;多出来的是转置和批量。
// 要按 Metal 语言 4.0 编译。float → half 的转换不在这里,用 matmul_mpp.metal 的 float_to_half。
//
// 转置:matmul2d_descriptor 的第 4、5 个参数是 transpose_left、transpose_right。张量照「内存里怎么存」来描述,
// 标志说的是「取它的转置去乘」。头文件 MPPTensorOpsMatMul2d.h 的示例注释:K 在不转置(NN)时是
// "A.extents().extent(0) or B.extents().extent(1)",B 转置(NT)时是 "A.extents().extent(0) or B.extents().extent(0)"。
// 所以 op(A) 是 M×K 时,不转置的 A 存成 M 行 K 列,张量写 (K, M);转置的 A 存成 K 行 M 列,写 (M, K)。B 同理。
// slice 的起点也按存法给:C 的第 row0 行起,对应不转置 A 的第 row0 行、转置 A 的第 row0 列。头文件没写转置时
// slice 怎么取,上面这几条是读示例推出来、再和 numpy 对拍确认的:四种组合、批量、不整除 64 的边、K = 1 到 5000;
// 开发时每种组合跑过 220 次,tests/test_half.py 每种再连发 100 次,没有出过错。反向传播靠它省掉显式转置:
// dA = dC·Bᵀ、dB = Aᵀ·dC 直接读前向那份数据。
//
// 批量:grid 的第三维是第几组(和 attention.metal 的 bmm 一样),各组紧挨着存,第 g 组的 A 从 g·M·K 起,
// B 从 g·K·N 起,C 从 g·M·N 起。下标是 uint,要求 batch·M·N、batch·M·K、batch·K·N 都小于 2³²,代码里没查。
// grid 哪一维多发了(组号 ≥ batch,或者块的起点已经在 M、N 之外),那个 threadgroup 整组直接返回:同一个 threadgroup
// 的线程一起走,run() 仍是全组一起进入,头文件要求的 "execution scope uniform" 不受影响。不返回的话,组号多发的那一组
// 会写到 C 的末尾之后;行、列多发的结果没错,但 slice 的起点落在张量外面,shader 校验报 "Index out of bounds"。
//
// 安全配置和 matmul_mpp.metal 完全一样,别改(它有静默算错的历史,见那个文件的「已知的坑」):每组算 C 的 64×64 一块
// (tile 两边都不超过 128),execution_simdgroups<4>,主机端必须正好发 128 个线程(layer3_half.py 保证,有测试钉住);
// 张量元素类型不带 const。改任何写法都要先过 tests/test_half.py 的对拍和哨兵尾巴(GPU 校验不覆盖 matmul2d 的写入)。
//
// 用没用上 M5 的 Neural Accelerator,和 matmul_mpp.metal 一样只能间接推断,没有证实。开发时(2026-12-04,M5 Max)
// 量的单个 kernel 的 GPU 时间:16384×1536×384 这个形状 half 约 50 TFLOP/s,float 输入的 matmul_mpp 约 12;
// 转置的几种组合在同样形状上和不转置的相差不大。输出块少、K 很长的形状(384×384、K = 16384,只有 36 个 threadgroup)
// 只有 20 TFLOP/s 左右,不转置也一样慢,原因是并行度不够,不是转置。
//
// CUDA 一侧没有对应的 kernel 写法,本文件在方言测试的跳过表里。主机端一句算完的对应物是 cuBLAS 的
// cublasGemmStridedBatchedEx,A、B 取 CUDA_R_16F,C 取 CUDA_R_32F,computeType 取 CUBLAS_COMPUTE_32F
// (调用写法见 layer3_half.matmul);kernel 内部的块级 GEMM 最接近的是 cuBLASDx,示意见 matmul_mpp.metal。

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int TM = 64, TN = 64;   // 一个 threadgroup 算 C 的 64 行 × 64 列
constant constexpr int SIMDGROUPS = 4;     // 4 个 SIMD-group = 128 个线程

// 一个 threadgroup 的全部工作:第 bid.z 组的 C 里、从 (bid.y·64 行, bid.x·64 列) 起的一块。TA、TB 是转置标志。
template <bool TA, bool TB>
static void half_tile(uint batch, uint M, uint N, uint K, device half* A, device half* B, device float* C, uint3 bid)
{
    int row0 = int(bid.y) * TM, col0 = int(bid.x) * TN;
    if (bid.z >= batch || row0 >= int(M) || col0 >= int(N)) return;   // 多发的:整组返回
    A += bid.z * M * K;
    B += bid.z * K * N;
    C += bid.z * M * N;
    using E = dextents<int32_t, 2>;    // (列数, 行数),按内存里的存法写
    tensor<device half,  E, tensor_inline> tA(A, TA ? E(M, K) : E(K, M));
    tensor<device half,  E, tensor_inline> tB(B, TB ? E(K, N) : E(N, K));
    tensor<device float, E, tensor_inline> tC(C, E(N, M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), TA, TB);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    auto a = TA ? tA.slice(row0, 0) : tA.slice(0, row0);   // op(A) 的第 row0 行起
    auto b = TB ? tB.slice(0, col0) : tB.slice(col0, 0);   // op(B) 的第 col0 列起
    auto c = tC.slice(col0, row0);
    op.run(a, b, c);                   // 本组 128 个线程都要走到这里
}

// 四种转置组合各一个 kernel(转置标志要在编译期定)。参数都是 (batch, M, N, K, A, B, C),grid = (列块, 行块, 组)。
kernel void matmul_half_nn(constant uint& batch [[buffer(0)]], constant uint& M [[buffer(1)]],
                           constant uint& N [[buffer(2)]], constant uint& K [[buffer(3)]],
                           device half* A [[buffer(4)]], device half* B [[buffer(5)]], device float* C [[buffer(6)]],
                           uint3 bid [[threadgroup_position_in_grid]])
{
    half_tile<false, false>(batch, M, N, K, A, B, C, bid);
}

kernel void matmul_half_nt(constant uint& batch [[buffer(0)]], constant uint& M [[buffer(1)]],
                           constant uint& N [[buffer(2)]], constant uint& K [[buffer(3)]],
                           device half* A [[buffer(4)]], device half* B [[buffer(5)]], device float* C [[buffer(6)]],
                           uint3 bid [[threadgroup_position_in_grid]])
{
    half_tile<false, true>(batch, M, N, K, A, B, C, bid);
}

kernel void matmul_half_tn(constant uint& batch [[buffer(0)]], constant uint& M [[buffer(1)]],
                           constant uint& N [[buffer(2)]], constant uint& K [[buffer(3)]],
                           device half* A [[buffer(4)]], device half* B [[buffer(5)]], device float* C [[buffer(6)]],
                           uint3 bid [[threadgroup_position_in_grid]])
{
    half_tile<true, false>(batch, M, N, K, A, B, C, bid);
}

kernel void matmul_half_tt(constant uint& batch [[buffer(0)]], constant uint& M [[buffer(1)]],
                           constant uint& N [[buffer(2)]], constant uint& K [[buffer(3)]],
                           device half* A [[buffer(4)]], device half* B [[buffer(5)]], device float* C [[buffer(6)]],
                           uint3 bid [[threadgroup_position_in_grid]])
{
    half_tile<true, true>(batch, M, N, K, A, B, C, bid);
}

// out = s·x,一个线程一个元素。混合精度的反向从「loss 的梯度 = S」起步,参数拿到梯度时用它乘 1/S 换回来
// (见 layer4_half.py)。S 是 2 的幂,所以乘法是精确的,除非结果小到 float 的非规格化数。CUDA kernel 里是同样的一行
// if (i < n) out[i] = s * x[i];(这个文件在方言测试的跳过表里,没有逐位对过),主机端一句算完的是 cublasSscal。
kernel void scale(constant uint&      n   [[buffer(0)]],
                  constant float&     s   [[buffer(1)]],
                  device const float* x   [[buffer(2)]],
                  device float*       out [[buffer(3)]],
                  uint i [[thread_position_in_grid]])
{
    if (i < n) out[i] = s * x[i];
}
