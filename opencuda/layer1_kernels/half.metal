// half.metal:混合精度训练用的矩阵乘。A、B 是 half,按 float 累加,C 是 float;可以带转置标志,可以一次算一批。
// 第 4 层打开混合精度(layer4_half.set_matmul("half"))后,Linear 和注意力的矩阵乘、连同它们的反向,都走这里:
// GPT 里 Linear 的前向是文件后半的 linear_half*(矩阵乘的结果在寄存器里加 bias、加残差、过 relu 再写出,见「Linear 的
// epilogue」一节),其余是 matmul_half_*。文件最后一节是 half 路径反向里的按列求和(Linear 的 db 连同 relu 掩码、转 half
// 一遍做完,LayerNorm 的 dγ、dβ,梯度缩放除回去的那一乘),见「反向的按列求和」。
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

// ---------------------------------------------------------------- Linear 的 epilogue(linear_half*)
//
// C = act(A·B + bias + res):A 是 M×K 的 half(Linear 的输入 x),B 是 K×N 的 half(权重 W),bias 是 [N] 的 float,res 是
// M×N 的 float(残差),act 是 relu 或不做;写出 float 的 C,需要时同时写一份 half 的 C16(C 接下来要喂给另一个矩阵乘时,
// 省掉单独转 half 的那一遍)。bias、res、relu、C16 四样各自可有可无,16 种组合各是一个 kernel,名字是 linear_half 后面
// 按这个顺序接 _bias、_res、_relu、_h16(比如 linear_half_bias_relu_h16)。参数依次是 M、N、K、A、B,再按同样的顺序
// 接有的那几个:bias、res、C、C16(C 总有)。grid = (列块, 行块),每组正好 128 个线程,和上面的矩阵乘一样。
//
// 为什么:不融合时 Linear 的前向是「矩阵乘写出 C → add_bias 读 C 写一块新的 → relu 再读写一遍 → 残差的 add 再读写一遍
// → 转 half 再读一遍写一遍」,每一步都把整块激活在显存里搬一趟;GPT 的中、大配置卡在内存带宽上(见第 2 层的说明)。
// 这里 matmul2d 的结果不直接写进 C,先落在 cooperative_tensor 里:MPP 头文件 MPPTensorOpsMatMul2d.h 的原话是
// "User can apply post processing in-register where GEMM output is computed using cooperative_tensor"。它把这组线程
// 算的 64×64 块分给 128 个线程各管几格(怎么分由实现定),每个线程在寄存器里对自己那几格依次做:加 bias[列]、
// 加 res[行][列]、relu(fmax),写出 C,需要时写 C16。整块激活只写一遍(要 C16 再多写一份 half),不再读回来。
//
// 运算的顺序和不融合时逐位一致:(acc + bias) 对应 add_bias 的 x[i] + b[i % cols];res + 它 对应残差的 add(x, f(x));
// fmax(·, 0) 对应 relu;half(·) 对应 float_to_half。acc 就是 matmul_half_nn 写进 C 的那个 float(同一个 matmul2d、
// 同样的切法)。tests/test_half.py 把 16 种组合都和「不融合的那一串 kernel」逐位比过;第 4 层训练 GPT 的每一步 loss
// 也和不融合时逐位相同。relu 放在残差之后:这样输出 > 0 当且仅当 relu 的输入 > 0(fmax(NaN, 0) = 0,NaN 不放行,
// 和 relu_backward 拿输入判断时一样),反向可以直接拿输出当掩码,不用另存 relu 之前的那一块。
//
// 写法上的几处(开发时一处处试出来的):
//   * 头文件示例里判断「这一格有没有用」的 get_mask 在这一版叫 is_valid_element;示例里的 #pragma unroll full 编不过,不写。
//   * get_multidimensional_index(i) 返回 (列, 行):[0] 是列,[1] 是行,和张量 extents 的 (列数, 行数) 同一个顺序。
//     反过来的话 bias 加错列,结果差到 O(1)。
//   * run() 之前先把 cooperative_tensor 清零,照头文件示例。描述符是默认的 mode::multiply,开发时试过去掉清零:
//     tests/test_half.py 全过、和不融合的仍逐位相同,说明 run() 是覆盖写;仍然保留。
//   * 边上的块(M、N 不整除 64)里,有效的格子可能落在矩阵之外,所以写之前再按行、列判断一次。C、C16 是普通的 device
//     写入,shader 校验覆盖得到(matmul2d 自己的写入它不覆盖)。
//   * 配置和上面的矩阵乘一样(64×64、4 个 SIMD-group、元素类型不带 const):tile 到 256 的 cooperative_tensor 有静默算错的报告。
//
// CUDA 一侧没有对应的 kernel 写法(和本文件的矩阵乘一样,在方言测试的跳过表里)。主机端一句算完的对应物是 cuBLASLt 的
// cublasLtMatmul(2026-12-04 对着 cuBLAS 13.5 文档核过):它算 "D = alpha*(A*B) + beta*(C)",C 和 D 可以是不同的矩阵
// (out-of-place),所以残差就是 beta = 1、C 传残差;bias 用 CUBLASLT_MATMUL_DESC_EPILOGUE 设成 CUBLASLT_EPILOGUE_BIAS
// (文档:bias 向量长度 "must match matrix D rows",并且 "broadcast to all columns"),向量由 CUBLASLT_MATMUL_DESC_BIAS_POINTER
// 给;bias 加 relu 是 CUBLASLT_EPILOGUE_RELU_BIAS("Apply bias and then ReLU transform")。行主序照 layer3_half.matmul 的
// 换算把 A、B 对调,cuBLAS 的 D 是这里 C 的转置,所以「D 的行」就是这里的列(输出特征),bias 正好每列一个。两处对不上:
// 文档没写 beta·C 和 bias、relu 谁先谁后;同时写一份 half 的 C16 在 cuBLASLt 里没找到对应(RELU_AUX 写出的是 relu 的
// 位掩码,不是一份副本)。
template <bool BIAS, bool RES, bool RELU, bool H16>
static void linear_tile(uint M, uint N, uint K, device half* A, device half* B, device const float* bias,
                        device const float* res, device float* C, device half* C16, uint2 bid)
{
    int row0 = int(bid.y) * TM, col0 = int(bid.x) * TN;
    if (row0 >= int(M) || col0 >= int(N)) return;   // 多发的:整组返回
    using E = dextents<int32_t, 2>;
    tensor<device half, E, tensor_inline> tA(A, E(K, M));
    tensor<device half, E, tensor_inline> tB(B, E(N, K));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, false);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    auto a = tA.slice(0, row0);
    auto b = tB.slice(col0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    op.run(a, b, acc);                 // 本组 128 个线程都要走到这里;结果留在各线程的寄存器里
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);   // [0] 是列,[1] 是行(块内)
        uint row = uint(row0 + int(idx[1])), col = uint(col0 + int(idx[0]));
        if (row >= M || col >= N) continue;             // 边上的块:落在矩阵外的格子不写
        uint at = row * N + col;
        float v = acc[i];
        if (BIAS) v = v + bias[col];
        if (RES)  v = res[at] + v;
        if (RELU) v = fmax(v, 0.0f);
        C[at] = v;
        if (H16) C16[at] = half(v);
    }
}

// 16 个 kernel:参数表只含用到的那几个(buffer 编号要从 0 起连续)。
#define LINEAR_DIMS constant uint& M [[buffer(0)]], constant uint& N [[buffer(1)]], constant uint& K [[buffer(2)]], \
                    device half* A [[buffer(3)]], device half* B [[buffer(4)]]
#define LINEAR_BID  uint2 bid [[threadgroup_position_in_grid]]
#define BIAS_ARG    device const float* bias [[buffer(5)]]
kernel void linear_half(LINEAR_DIMS, device float* C [[buffer(5)]], LINEAR_BID)
{ linear_tile<false, false, false, false>(M, N, K, A, B, nullptr, nullptr, C, nullptr, bid); }
kernel void linear_half_h16(LINEAR_DIMS, device float* C [[buffer(5)]], device half* C16 [[buffer(6)]], LINEAR_BID)
{ linear_tile<false, false, false, true>(M, N, K, A, B, nullptr, nullptr, C, C16, bid); }
kernel void linear_half_relu(LINEAR_DIMS, device float* C [[buffer(5)]], LINEAR_BID)
{ linear_tile<false, false, true, false>(M, N, K, A, B, nullptr, nullptr, C, nullptr, bid); }
kernel void linear_half_relu_h16(LINEAR_DIMS, device float* C [[buffer(5)]], device half* C16 [[buffer(6)]], LINEAR_BID)
{ linear_tile<false, false, true, true>(M, N, K, A, B, nullptr, nullptr, C, C16, bid); }
kernel void linear_half_res(LINEAR_DIMS, device const float* res [[buffer(5)]], device float* C [[buffer(6)]], LINEAR_BID)
{ linear_tile<false, true, false, false>(M, N, K, A, B, nullptr, res, C, nullptr, bid); }
kernel void linear_half_res_h16(LINEAR_DIMS, device const float* res [[buffer(5)]], device float* C [[buffer(6)]],
                                device half* C16 [[buffer(7)]], LINEAR_BID)
{ linear_tile<false, true, false, true>(M, N, K, A, B, nullptr, res, C, C16, bid); }
kernel void linear_half_res_relu(LINEAR_DIMS, device const float* res [[buffer(5)]], device float* C [[buffer(6)]], LINEAR_BID)
{ linear_tile<false, true, true, false>(M, N, K, A, B, nullptr, res, C, nullptr, bid); }
kernel void linear_half_res_relu_h16(LINEAR_DIMS, device const float* res [[buffer(5)]], device float* C [[buffer(6)]],
                                     device half* C16 [[buffer(7)]], LINEAR_BID)
{ linear_tile<false, true, true, true>(M, N, K, A, B, nullptr, res, C, C16, bid); }
kernel void linear_half_bias(LINEAR_DIMS, BIAS_ARG, device float* C [[buffer(6)]], LINEAR_BID)
{ linear_tile<true, false, false, false>(M, N, K, A, B, bias, nullptr, C, nullptr, bid); }
kernel void linear_half_bias_h16(LINEAR_DIMS, BIAS_ARG, device float* C [[buffer(6)]], device half* C16 [[buffer(7)]], LINEAR_BID)
{ linear_tile<true, false, false, true>(M, N, K, A, B, bias, nullptr, C, C16, bid); }
kernel void linear_half_bias_relu(LINEAR_DIMS, BIAS_ARG, device float* C [[buffer(6)]], LINEAR_BID)
{ linear_tile<true, false, true, false>(M, N, K, A, B, bias, nullptr, C, nullptr, bid); }
kernel void linear_half_bias_relu_h16(LINEAR_DIMS, BIAS_ARG, device float* C [[buffer(6)]], device half* C16 [[buffer(7)]],
                                      LINEAR_BID)
{ linear_tile<true, false, true, true>(M, N, K, A, B, bias, nullptr, C, C16, bid); }
kernel void linear_half_bias_res(LINEAR_DIMS, BIAS_ARG, device const float* res [[buffer(6)]], device float* C [[buffer(7)]],
                                 LINEAR_BID)
{ linear_tile<true, true, false, false>(M, N, K, A, B, bias, res, C, nullptr, bid); }
kernel void linear_half_bias_res_h16(LINEAR_DIMS, BIAS_ARG, device const float* res [[buffer(6)]], device float* C [[buffer(7)]],
                                     device half* C16 [[buffer(8)]], LINEAR_BID)
{ linear_tile<true, true, false, true>(M, N, K, A, B, bias, res, C, C16, bid); }
kernel void linear_half_bias_res_relu(LINEAR_DIMS, BIAS_ARG, device const float* res [[buffer(6)]],
                                      device float* C [[buffer(7)]], LINEAR_BID)
{ linear_tile<true, true, true, false>(M, N, K, A, B, bias, res, C, nullptr, bid); }
kernel void linear_half_bias_res_relu_h16(LINEAR_DIMS, BIAS_ARG, device const float* res [[buffer(6)]],
                                          device float* C [[buffer(7)]], device half* C16 [[buffer(8)]], LINEAR_BID)
{ linear_tile<true, true, true, true>(M, N, K, A, B, bias, res, C, C16, bid); }

// out = s·x,一个线程一个元素。混合精度的反向从「loss 的梯度 = S」起步,参数拿到梯度时乘 1/S 换回来
// (见 layer4_half.py)。S 是 2 的幂,所以乘法是精确的,除非结果小到 float 的非规格化数。CUDA kernel 里是同样的一行
// if (i < n) out[i] = s * x[i];(这个文件在方言测试的跳过表里,没有逐位对过),主机端一句算完的是 cublasSscal。
// 大部分参数的梯度不再用它:乘 1/S 并进了产出梯度的那个求和的最后一轮(下面 column_sum_scale 的 s),只有不拆 K 的
// 权重梯度(大配置的 fc、out)和叶子收到的其他梯度还单独乘一次。
kernel void scale(constant uint&      n   [[buffer(0)]],
                  constant float&     s   [[buffer(1)]],
                  device const float* x   [[buffer(2)]],
                  device float*       out [[buffer(3)]],
                  uint i [[thread_position_in_grid]])
{
    if (i < n) out[i] = s * x[i];
}

// ---------------------------------------------------------------- 反向的按列求和(column_sum_scale、linear_grad*、layernorm_*)
//
// 反向里要按列求和的有三处:Linear 的 db = gz 按列加,LayerNorm 的 dγ = Σ dy·x̂、dβ = Σ dy,拆 K 时 8 段部分和相加。
// 分段和 bias.metal 的 column_sum 完全一样(每列 256 行一段,一个线程从上往下加一段,写出 [段数 × cols] 的部分和,
// 第 3 层一轮轮做到只剩一段),所以每个和、每个部分和都和 column_sum 逐位相同。不同的是三处:
//
// 1. 读法。column_sum 的一个线程每次读一个数、加上去、再读下一个。行数 4096、128 列时第一轮只有 16 × 128 = 2048 个线程
//    (8 个 256 线程的 threadgroup,M5 Max 的 40 个核大多闲着),每个线程顺着读 256 次,读的延迟藏不住:2026-12-04 在
//    M5 Max 上量,这一轮 118 µs,搬的字节只要 5 µs;小配置一步训练里这个形状的 column_sum 占 GPU 时间约三成。这里每次先把
//    U = 16 行的数读进寄存器(16 个读同时在路上),再按行号从小到大一个个加。加法的顺序和一行行读时一模一样,结果逐位相同;
//    同一个形状 9 µs 左右。不满 16 行的尾巴一行行来。threadgroup 用 128 个线程(线程多少不影响谁加哪几个数,只影响
//    分到几个核;128 和 64、256 相比在几个形状上互有快慢,差别在一成以内)。
// 2. 并进 Linear 反向的第一遍(linear_grad*)。不并的话 relu 层是「relu_backward 读 grad 和输出、写 gz → float_to_half 读 gz
//    写 half → column_sum 再读一遍 gz」;这里一个线程读进 grad(relu 时连同前向的输出 y),套掩码(y > 0 才放行,和
//    relu_backward 一样),写出 half 的 g16(给 dx、dW 两个矩阵乘),顺手把这一段加进部分和。只有残差那一路还要 float 的 gz
//    时才写它(_gz;不过 relu 时那一路的梯度就是 grad 本身,不用写)。
// 3. 最后一轮乘 s(column_sum_scale 和 linear_grad* 的 s):混合精度的梯度缩放除回去那一步(原来是 scale 单独一次 launch)。
//    s = 1 时原样写出(不乘);只有求和的最后一轮(段数 = 1)才传 1/S。S 是 2 的幂,「加完再乘」和「加完、写出、再用 scale 乘」
//    算的是同一个乘法,逐位相同;乘在前几轮的话,部分和小到 float 的非规格化区时会差在末位(测试专门钉住这一点)。
//
// layernorm_param_grads 把 dγ、dβ 的第一轮合成一个 kernel:x̂ = (x - μ)·rstd 照 layernorm_backward 的写法现算,dy·x̂ 单独
// 一句算完再加(同一句里写成 acc += dy·x̂ 的话,编译器可以把乘加合成一次 FMA,少舍入一次,就和先写出 dy·x̂ 再加的不一样了)。
// 于是 LayerNorm 的反向不用再写出、读回 dy·x̂ 那一整块(layernorm_backward_dx 就是不写它的 layernorm_backward)。
//
// 等价的 CUDA 写法(这个文件在方言测试的跳过表里,下面没有逐位对过;U 行先读后加的写法略去,只写加法顺序):
//
//   __global__ void linear_grad_relu(unsigned int rows, unsigned int cols, float s, const float* grad,
//                                    const float* y, __half* g16, float* part)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;   // 第 i / cols 段的第 i % cols 列
//       unsigned int segments = (rows + 255) / 256;
//       if (i >= segments * cols) return;
//       unsigned int first = i / cols * 256, c = i % cols;
//       unsigned int end = first + 256;
//       if (end > rows) end = rows;
//       float acc = 0.0f;
//       for (unsigned int r = first; r < end; ++r) {
//           float v = y[r * cols + c] > 0.0f ? grad[r * cols + c] : 0.0f;
//           g16[r * cols + c] = __float2half(v);
//           acc += v;
//       }
//       part[i] = s == 1.0f ? acc : acc * s;
//   }
//
//   linear_grad_relu<<<((rows + 255) / 256 * cols + 127) / 128, 128>>>(rows, cols, s, d_grad, d_y, d_g16, d_part);
//
// cuBLASLt 里和 linear_grad* 最像的是 epilogue CUBLASLT_EPILOGUE_DRELU_BGRAD(relu 的梯度和 bias 的梯度一次出),但它挂在
// 一次矩阵乘的输出上、掩码另给,这里是在两个矩阵乘之前单独一遍;对照的原文见 layer3_half.linear_grad。

constant constexpr uint SEG = 256;   // 每段 256 行,和 bias.metal 的 column_sum 一样(段长一变,加法顺序就变)
constant constexpr uint U = 16;      // 一次先读 16 行进寄存器

// 第 i 个线程:第 i / cols 段、第 i % cols 列。in 是要按列加的数(Linear 反向时是 grad);RELU 时用 y > 0 当掩码;
// GZ、H16 时把套过掩码的值写进 gz(float)、g16(half)。out[i] 是这一段的和,s ≠ 1 时乘上 s。
template <bool RELU, bool GZ, bool H16>
static void column_pass(uint rows, uint cols, float s, device const float* in, device const float* y,
                        device half* g16, device float* gz, device float* out, uint i)
{
    uint segments = (rows + SEG - 1) / SEG;
    if (i >= segments * cols) return;
    uint first = i / cols * SEG, c = i % cols;
    uint end = first + SEG;
    if (end > rows) end = rows;
    float acc = 0.0f;
    uint r = first;
    for (; r + U <= end; r += U) {
        float v[U];
        for (uint k = 0; k < U; ++k) {           // 先读:16 个读一起发出去
            uint at = (r + k) * cols + c;
            v[k] = in[at];
            if (RELU) v[k] = y[at] > 0.0f ? v[k] : 0.0f;
        }
        for (uint k = 0; k < U; ++k) {           // 再按行号从小到大加,顺序和一行行读时一样
            uint at = (r + k) * cols + c;
            if (GZ)  gz[at] = v[k];
            if (H16) g16[at] = half(v[k]);
            acc += v[k];
        }
    }
    for (; r < end; ++r) {                       // 不满 16 行的尾巴
        uint at = r * cols + c;
        float v = in[at];
        if (RELU) v = y[at] > 0.0f ? v : 0.0f;
        if (GZ)  gz[at] = v;
        if (H16) g16[at] = half(v);
        acc += v;
    }
    out[i] = s == 1.0f ? acc : acc * s;
}

#define PASS_DIMS constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]], constant float& s [[buffer(2)]]
#define PASS_I    uint i [[thread_position_in_grid]]
// 按列求和的一轮,最后一轮可以顺手乘 s。和 column_sum 一样,第 3 层一轮轮调它。
kernel void column_sum_scale(PASS_DIMS, device const float* in [[buffer(3)]], device float* out [[buffer(4)]], PASS_I)
{ column_pass<false, false, false>(rows, cols, s, in, nullptr, nullptr, nullptr, out, i); }
// Linear 反向的第一遍:不带 relu(只写 g16)、带 relu(读 y 当掩码)、带 relu 并写出 float 的 gz(残差那一路要)。
kernel void linear_grad(PASS_DIMS, device const float* grad [[buffer(3)]], device half* g16 [[buffer(4)]],
                        device float* part [[buffer(5)]], PASS_I)
{ column_pass<false, false, true>(rows, cols, s, grad, nullptr, g16, nullptr, part, i); }
kernel void linear_grad_relu(PASS_DIMS, device const float* grad [[buffer(3)]], device const float* y [[buffer(4)]],
                             device half* g16 [[buffer(5)]], device float* part [[buffer(6)]], PASS_I)
{ column_pass<true, false, true>(rows, cols, s, grad, y, g16, nullptr, part, i); }
kernel void linear_grad_relu_gz(PASS_DIMS, device const float* grad [[buffer(3)]], device const float* y [[buffer(4)]],
                                device half* g16 [[buffer(5)]], device float* gz [[buffer(6)]], device float* part [[buffer(7)]],
                                PASS_I)
{ column_pass<true, true, true>(rows, cols, s, grad, y, g16, gz, part, i); }

// LayerNorm 的 dγ、dβ 的第一轮:part_g[i] = Σ dy·x̂,part_b[i] = Σ dy(这一段、这一列),各自 s ≠ 1 时乘 s。分段、顺序同上。
kernel void layernorm_param_grads(constant uint&      rows   [[buffer(0)]],
                                  constant uint&      cols   [[buffer(1)]],
                                  constant float&     s_g    [[buffer(2)]],
                                  constant float&     s_b    [[buffer(3)]],
                                  device const float* x      [[buffer(4)]],
                                  device const float* mean   [[buffer(5)]],
                                  device const float* rstd   [[buffer(6)]],
                                  device const float* dy     [[buffer(7)]],
                                  device float*       part_g [[buffer(8)]],
                                  device float*       part_b [[buffer(9)]],
                                  uint i [[thread_position_in_grid]])
{
    uint segments = (rows + SEG - 1) / SEG;
    if (i >= segments * cols) return;
    uint first = i / cols * SEG, c = i % cols;
    uint end = first + SEG;
    if (end > rows) end = rows;
    float acc_g = 0.0f, acc_b = 0.0f;
    uint r = first;
    for (; r + U <= end; r += U) {
        float d[U], xhat[U];
        for (uint k = 0; k < U; ++k) {
            uint at = (r + k) * cols + c;
            d[k] = dy[at];
            xhat[k] = (x[at] - mean[r + k]) * rstd[r + k];   // 和 layernorm_backward 同一句
        }
        for (uint k = 0; k < U; ++k) {
            float p = d[k] * xhat[k];                         // 单独一句:不和下面的加法合成 FMA
            acc_g += p;
            acc_b += d[k];
        }
    }
    for (; r < end; ++r) {
        uint at = r * cols + c;
        float d = dy[at];
        float xhat = (x[at] - mean[r]) * rstd[r];
        float p = d * xhat;
        acc_g += p;
        acc_b += d;
    }
    part_g[i] = s_g == 1.0f ? acc_g : acc_g * s_g;
    part_b[i] = s_b == 1.0f ? acc_b : acc_b * s_b;
}

// LayerNorm 反向的 dx,和 layernorm.metal 的 layernorm_backward 是同一套算法、一字不差的写法,逐位相同,多两个开关:
//   XHAT:照旧写出每格的 dy·x̂(给 column_sum 求 dγ);不写的版本(layernorm_backward_dx*)配上面的 layernorm_param_grads 用。
//   RES:另收一块 res(x 从别的路已经收到的梯度:残差连接汇合处),写出 res + dx。和「先写出 dx、再 add(res, dx)」逐位相同
//        (dx 那一句单独算完再加,不和加法合成 FMA),省掉单独那次 add 的一写两读。
template <bool RES, bool XHAT>
static void ln_backward(uint rows, uint cols, device const float* x, device const float* gamma, device const float* mean,
                        device const float* rstd, device const float* dy, device const float* res, device float* dx,
                        device float* dy_xhat, uint r)
{
    if (r >= rows) return;
    uint o = r * cols;
    float a = 0.0f, b = 0.0f;
    for (uint j = 0; j < cols; ++j) {
        float xhat = (x[o + j] - mean[r]) * rstd[r];
        a += dy[o + j] * gamma[j];
        b += dy[o + j] * gamma[j] * xhat;
    }
    a = a / (float)cols;
    b = b / (float)cols;
    for (uint j = 0; j < cols; ++j) {
        float xhat = (x[o + j] - mean[r]) * rstd[r];
        float d = rstd[r] * (dy[o + j] * gamma[j] - a - xhat * b);
        if (RES) d = res[o + j] + d;
        dx[o + j] = d;
        if (XHAT) dy_xhat[o + j] = dy[o + j] * xhat;
    }
}

#define LN_DX_ARGS constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]], device const float* x [[buffer(2)]], \
                   device const float* gamma [[buffer(3)]], device const float* mean [[buffer(4)]], \
                   device const float* rstd [[buffer(5)]], device const float* dy [[buffer(6)]]
kernel void layernorm_backward_dx(LN_DX_ARGS, device float* dx [[buffer(7)]], uint r [[thread_position_in_grid]])
{ ln_backward<false, false>(rows, cols, x, gamma, mean, rstd, dy, nullptr, dx, nullptr, r); }
kernel void layernorm_backward_dx_res(LN_DX_ARGS, device const float* res [[buffer(7)]], device float* dx [[buffer(8)]],
                                      uint r [[thread_position_in_grid]])
{ ln_backward<true, false>(rows, cols, x, gamma, mean, rstd, dy, res, dx, nullptr, r); }
kernel void layernorm_backward_res(LN_DX_ARGS, device const float* res [[buffer(7)]], device float* dx [[buffer(8)]],
                                   device float* dy_xhat [[buffer(9)]], uint r [[thread_position_in_grid]])
{ ln_backward<true, true>(rows, cols, x, gamma, mean, rstd, dy, res, dx, dy_xhat, r); }

// dC = res + A·Bᵀ(matmul_half_nt 的结果在寄存器里先加上 res 再写出,和上面 Linear 的 epilogue 同样的写法):Linear 反向的
// dx = dC·Wᵀ 要累加到 x 已经收到的梯度上时(注意力里 q、k、v 三个 Linear 共用同一个输入),省掉单独那次 add。
// A 是 M×K、B 存成 N×K(取转置)的 half,res、C 是 M×N 的 float。和 matmul_half_nt 写出 C、再 add(res, C) 逐位相同。
kernel void matmul_half_nt_res(constant uint& M [[buffer(0)]], constant uint& N [[buffer(1)]], constant uint& K [[buffer(2)]],
                               device half* A [[buffer(3)]], device half* B [[buffer(4)]], device const float* res [[buffer(5)]],
                               device float* C [[buffer(6)]], uint2 bid [[threadgroup_position_in_grid]])
{
    int row0 = int(bid.y) * TM, col0 = int(bid.x) * TN;
    if (row0 >= int(M) || col0 >= int(N)) return;   // 多发的:整组返回
    using E = dextents<int32_t, 2>;
    tensor<device half, E, tensor_inline> tA(A, E(K, M));
    tensor<device half, E, tensor_inline> tB(B, E(K, N));   // 存成 N 行 K 列,取转置
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    auto a = tA.slice(0, row0);
    auto b = tB.slice(0, col0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    op.run(a, b, acc);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);   // [0] 是列,[1] 是行(块内)
        uint row = uint(row0 + int(idx[1])), col = uint(col0 + int(idx[0]));
        if (row >= M || col >= N) continue;
        uint at = row * N + col;
        C[at] = res[at] + acc[i];
    }
}
