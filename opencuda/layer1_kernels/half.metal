// half.metal:混合精度训练用的矩阵乘。A、B 是 half,按 float 累加,C 是 float;可以带转置标志,可以一次算一批。
// 第 4 层打开混合精度(layer4_half.set_matmul("half"))后,Linear 和注意力的矩阵乘、连同它们的反向,都走这里:
// GPT 里 Linear 的前向是文件后半的 linear_half*(矩阵乘的结果在寄存器里加 bias、加残差、过 relu 再写出,见「Linear 的
// epilogue」一节),其余是 matmul_half_*。「反向的按列求和」一节是 half 路径反向里的按列求和(Linear 的 db 连同 relu 掩码、
// 转 half 一遍做完,LayerNorm 的 dγ、dβ,梯度缩放除回去的那一乘);紧跟着的两节(第 6 版)是为了少发 launch:按列求和的
// 几轮在一次 launch 里做完(*_once),注意力节点反向里形状相同的几份一次做(*_x4)。最后几节(第 5 版)是注意力合成一个节点用的:在
// [B·T × C] 排布上按头取子矩阵的矩阵乘、只写 half 的 softmax 和 LayerNorm、打分并进 softmax、q/k/v 的几处一次做完。
// 第 7 版(只存 half 的中间量)的 kernel 散在各节里、跟着它们的近亲写,总的说明在文件末尾「只存 half 的中间量」一节。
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
// F32 = false(只有 linear_half_bias_h16only 这样用):不写 float 的 C,只写 C16。注意力合成一个节点之后(见文件最后一节),
// q、k、v 三个 Linear 的结果只喂给矩阵乘,float 那一份没人读。half(v) 和「写出 float 再 float_to_half」是同一个舍入,逐位相同。
template <bool BIAS, bool RES, bool RELU, bool H16, bool F32 = true>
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
        if (F32) C[at] = v;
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
// 只写 half 的那一个(参数里没有 C):注意力节点里 q、k、v 的 Linear 用。
kernel void linear_half_bias_h16only(LINEAR_DIMS, BIAS_ARG, device half* C16 [[buffer(6)]], LINEAR_BID)
{ linear_tile<true, false, false, true, false>(M, N, K, A, B, bias, nullptr, nullptr, C16, bid); }
// 带 relu、只写 half(第 7 版,MLP 合成一个节点之后 fc 的前向,layer4_half 的 FUSE_MLP):fc 的输出只喂给 out 那个矩阵乘,反向的
// relu 掩码也从这份 half 读(half(v) > 0 和 v > 0 只在 0 < v ≤ 2⁻²⁵ 时不同,见文件末尾「只存 half 的中间量」),float 那一份不写。
// 和 linear_half_bias_relu_h16 写出的 C16 逐位相同。
kernel void linear_half_bias_relu_h16only(LINEAR_DIMS, BIAS_ARG, device half* C16 [[buffer(6)]], LINEAR_BID)
{ linear_tile<true, false, true, true, false>(M, N, K, A, B, bias, nullptr, nullptr, C16, bid); }
// 同一个输入 A 乘三套权重(q、k、v 三个 Linear 一次 launch,layer4_half 的 FUSE_QKV):grid 的第三维是第几套,
// 每套和单独发一次 linear_half_bias_h16only 一模一样(同样的块、同样的 matmul2d),结果逐位相同,只是少发两次 launch。
kernel void linear_half_bias_h16only_x3(constant uint& M [[buffer(0)]], constant uint& N [[buffer(1)]], constant uint& K [[buffer(2)]],
                                        device half* A [[buffer(3)]], device half* B0 [[buffer(4)]], device half* B1 [[buffer(5)]],
                                        device half* B2 [[buffer(6)]], device const float* bias0 [[buffer(7)]],
                                        device const float* bias1 [[buffer(8)]], device const float* bias2 [[buffer(9)]],
                                        device half* C0 [[buffer(10)]], device half* C1 [[buffer(11)]], device half* C2 [[buffer(12)]],
                                        uint3 bid [[threadgroup_position_in_grid]])
{
    if (bid.z >= 3) return;   // 多发的:整组返回
    device half* B = bid.z == 0 ? B0 : bid.z == 1 ? B1 : B2;
    device const float* bias = bid.z == 0 ? bias0 : bid.z == 1 ? bias1 : bias2;
    device half* C16 = bid.z == 0 ? C0 : bid.z == 1 ? C1 : C2;
    linear_tile<true, false, false, true, false>(M, N, K, A, B, bias, nullptr, nullptr, C16, bid.xy);
}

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

// 第 c 列从第 first 行加到第 end - 1 行(一段),返回这一段的和。in 是要按列加的数(Linear 反向时是 grad);RELU 时用 y > 0
// 当掩码;GZ、H16 时把套过掩码的值写进 gz(float)、g16(half)。column_pass(一轮一段)和下面的 column_once(一次做完)都调它。
// IT、YT 是 in、y 的元素类型(第 7 版):原来的 kernel 都取 float,和原来一字不差;IT = half 时读进来先转成 float(half → float 是精确的)
// 再照原顺序加(column_sum_h16*:按列加只存 half 的梯度);YT = half 时掩码是 half(y) > 0(linear_grad_relu16*:MLP 节点里
// fc 的输出只存 half,见 layer4_half 的 FUSE_MLP)。
template <bool RELU, bool GZ, bool H16, typename IT, typename YT>
static float segment_sum(uint cols, uint first, uint end, uint c, device const IT* in, device const YT* y,
                         device half* g16, device float* gz)
{
    float acc = 0.0f;
    uint r = first;
    for (; r + U <= end; r += U) {
        float v[U];
        for (uint k = 0; k < U; ++k) {           // 先读:16 个读一起发出去
            uint at = (r + k) * cols + c;
            v[k] = float(in[at]);
            if (RELU) v[k] = y[at] > YT(0) ? v[k] : 0.0f;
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
        float v = float(in[at]);
        if (RELU) v = y[at] > YT(0) ? v : 0.0f;
        if (GZ)  gz[at] = v;
        if (H16) g16[at] = half(v);
        acc += v;
    }
    return acc;
}

// 第 i 个线程:第 i / cols 段、第 i % cols 列。out[i] 是这一段的和,s ≠ 1 时乘上 s。
template <bool RELU, bool GZ, bool H16, typename IT, typename YT>
static void column_pass(uint rows, uint cols, float s, device const IT* in, device const YT* y,
                        device half* g16, device float* gz, device float* out, uint i)
{
    uint segments = (rows + SEG - 1) / SEG;
    if (i >= segments * cols) return;
    uint first = i / cols * SEG, c = i % cols;
    uint end = first + SEG;
    if (end > rows) end = rows;
    float acc = segment_sum<RELU, GZ, H16, IT, YT>(cols, first, end, c, in, y, g16, gz);
    out[i] = s == 1.0f ? acc : acc * s;
}

#define PASS_DIMS constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]], constant float& s [[buffer(2)]]
#define PASS_I    uint i [[thread_position_in_grid]]
// 按列求和的一轮,最后一轮可以顺手乘 s。和 column_sum 一样,第 3 层一轮轮调它。
kernel void column_sum_scale(PASS_DIMS, device const float* in [[buffer(3)]], device float* out [[buffer(4)]], PASS_I)
{ column_pass<false, false, false, float, float>(rows, cols, s, in, nullptr, nullptr, nullptr, out, i); }
// Linear 反向的第一遍:不带 relu(只写 g16)、带 relu(读 y 当掩码)、带 relu 并写出 float 的 gz(残差那一路要)。
kernel void linear_grad(PASS_DIMS, device const float* grad [[buffer(3)]], device half* g16 [[buffer(4)]],
                        device float* part [[buffer(5)]], PASS_I)
{ column_pass<false, false, true, float, float>(rows, cols, s, grad, nullptr, g16, nullptr, part, i); }
kernel void linear_grad_relu(PASS_DIMS, device const float* grad [[buffer(3)]], device const float* y [[buffer(4)]],
                             device half* g16 [[buffer(5)]], device float* part [[buffer(6)]], PASS_I)
{ column_pass<true, false, true, float, float>(rows, cols, s, grad, y, g16, nullptr, part, i); }
kernel void linear_grad_relu_gz(PASS_DIMS, device const float* grad [[buffer(3)]], device const float* y [[buffer(4)]],
                                device half* g16 [[buffer(5)]], device float* gz [[buffer(6)]], device float* part [[buffer(7)]],
                                PASS_I)
{ column_pass<true, true, true, float, float>(rows, cols, s, grad, y, g16, gz, part, i); }
// 第 7 版(见文件末尾「只存 half 的中间量」一节):掩码读 half 的 y(linear_grad_relu16),按列加只存 half 的输入(column_sum_h16)。
kernel void linear_grad_relu16(PASS_DIMS, device const float* grad [[buffer(3)]], device const half* y [[buffer(4)]],
                               device half* g16 [[buffer(5)]], device float* part [[buffer(6)]], PASS_I)
{ column_pass<true, false, true, float, half>(rows, cols, s, grad, y, g16, nullptr, part, i); }
kernel void column_sum_h16(PASS_DIMS, device const half* in [[buffer(3)]], device float* out [[buffer(4)]], PASS_I)
{ column_pass<false, false, false, half, float>(rows, cols, s, in, nullptr, nullptr, nullptr, out, i); }

// LayerNorm 的 dγ、dβ 一段的和:第 c 列从第 first 行到第 end - 1 行,acc_g = Σ dy·x̂,acc_b = Σ dy。
static void ln_segment_sums(uint cols, uint first, uint end, uint c, device const float* x, device const float* mean,
                            device const float* rstd, device const float* dy, thread float& acc_g, thread float& acc_b)
{
    acc_g = 0.0f;
    acc_b = 0.0f;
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
}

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
    float acc_g, acc_b;
    ln_segment_sums(cols, first, end, c, x, mean, rstd, dy, acc_g, acc_b);
    part_g[i] = s_g == 1.0f ? acc_g : acc_g * s_g;
    part_b[i] = s_b == 1.0f ? acc_b : acc_b * s_b;
}

// ---------------------------------------------------------------- 按列求和一次做完(*_once,第 6 版,layer4_half 的 COLSUM_ONE_LAUNCH)
//
// 上面三种 kernel 一次只做第一轮:写出 [段数 × cols] 的部分和,第 3 层再发一次 column_sum_scale 把它们加起来(段数 ≤ 256 时
// 那就是最后一轮)。小配置(4096 行,16 段)一步训练里这样的「第二轮」有 33 次 launch,每次每列只加 16 个数,GPU 上几微秒,
// 主机上一次 launch 的开销却一样不少。*_once 把第二轮并进同一个 kernel:
//   * 一个 threadgroup 管 cpt 列的全部段,线程数 = 段数 × cpt(第 3 层算好)。第 t 个线程管第 t / cpt 段、
//     第 tg·cpt + t % cpt 列:相邻线程管同一行的相邻列,读还是连续的。每个线程照上面的写法(segment_sum、ln_segment_sums)
//     加完自己那一段,部分和写进 threadgroup 内存。
//   * barrier 之后,每列由管第 0 段的那个线程按段号从小到大把部分和加起来:从 0 起、一个一个加,和 column_sum_scale 的
//     第二轮同一个顺序(那一轮先读 16 个进寄存器再按顺序加,结果一样);最后乘 s,写出这一列的最终结果。
//   * 只有 1 段时不再从 0 加一遍,直接用这一段的和(和旧做法只有一轮时一样)。
// 分段(每段 256 行)、段内的加法顺序、段间的加法顺序都没变,s 也照旧只乘在最后(部分和不乘),所以和「第一轮 + 第二轮」逐位
// 相同。只用于段数 ≤ 256:更多段时旧做法要三轮(第二轮每 256 个部分和一组先加),一个线程顺着加全部部分和的顺序不一样,
// 第 3 层退回旧做法;段数 × cpt 也不能超过 pipeline 的线程上限(第 3 层查 max_threads_per_block)。
// barrier 之前没有按线程分叉的 return:列号越界的线程(cols 不整除 cpt)、多发的 threadgroup 也走到 barrier,只是不读不写
// (barrier 不是全组都到的话行为未定义)。
// CUDA 里同样的写法是 __shared__ float part[1024] 加 __syncthreads()(这个文件在方言测试的跳过表里,没有逐位对过)。

constant constexpr uint ONCE_MAX = 1024;   // 一个 threadgroup 最多 1024 个线程,部分和一个线程一格

template <bool RELU, bool GZ, bool H16, typename IT, typename YT>
static void column_once(uint rows, uint cols, uint cpt, float s, device const IT* in, device const YT* y,
                        device half* g16, device float* gz, device float* out, threadgroup float* part, uint t, uint tg)
{
    uint segments = (rows + SEG - 1) / SEG;
    uint seg = t / cpt, c = tg * cpt + t % cpt;
    float acc = 0.0f;
    if (seg < segments && c < cols) {
        uint first = seg * SEG, end = first + SEG;
        if (end > rows) end = rows;
        acc = segment_sum<RELU, GZ, H16, IT, YT>(cols, first, end, c, in, y, g16, gz);
    }
    part[t] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (seg == 0 && c < cols) {   // 管第 0 段的线程:t 就是 t % cpt
        float total = acc;
        if (segments > 1) {
            total = 0.0f;
            for (uint k = 0; k < segments; ++k) total += part[k * cpt + t];
        }
        out[c] = s == 1.0f ? total : total * s;
    }
}

#define ONCE_DIMS constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]], constant uint& cpt [[buffer(2)]], \
                  constant float& s [[buffer(3)]]
#define ONCE_IDS  uint t [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]
// 按列求和一次做完,结果乘 s:out[c] = s·Σ_r in[r][c]。
kernel void column_sum_once(ONCE_DIMS, device const float* in [[buffer(4)]], device float* out [[buffer(5)]], ONCE_IDS)
{
    threadgroup float part[ONCE_MAX];
    column_once<false, false, false, float, float>(rows, cols, cpt, s, in, nullptr, nullptr, nullptr, out, part, t, tg);
}
// Linear 反向的第一遍连同 db 的全部求和:和 linear_grad、linear_grad_relu、linear_grad_relu_gz 一样写 g16(和 gz),db 直接是最终结果。
kernel void linear_grad_once(ONCE_DIMS, device const float* grad [[buffer(4)]], device half* g16 [[buffer(5)]],
                             device float* db [[buffer(6)]], ONCE_IDS)
{
    threadgroup float part[ONCE_MAX];
    column_once<false, false, true, float, float>(rows, cols, cpt, s, grad, nullptr, g16, nullptr, db, part, t, tg);
}
kernel void linear_grad_relu_once(ONCE_DIMS, device const float* grad [[buffer(4)]], device const float* y [[buffer(5)]],
                                  device half* g16 [[buffer(6)]], device float* db [[buffer(7)]], ONCE_IDS)
{
    threadgroup float part[ONCE_MAX];
    column_once<true, false, true, float, float>(rows, cols, cpt, s, grad, y, g16, nullptr, db, part, t, tg);
}
kernel void linear_grad_relu_gz_once(ONCE_DIMS, device const float* grad [[buffer(4)]], device const float* y [[buffer(5)]],
                                     device half* g16 [[buffer(6)]], device float* gz [[buffer(7)]], device float* db [[buffer(8)]],
                                     ONCE_IDS)
{
    threadgroup float part[ONCE_MAX];
    column_once<true, true, true, float, float>(rows, cols, cpt, s, grad, y, g16, gz, db, part, t, tg);
}
// 第 7 版:linear_grad_relu16、column_sum_h16 的一次做完版(掩码读 half 的 y;按列加只存 half 的输入)。
kernel void linear_grad_relu16_once(ONCE_DIMS, device const float* grad [[buffer(4)]], device const half* y [[buffer(5)]],
                                    device half* g16 [[buffer(6)]], device float* db [[buffer(7)]], ONCE_IDS)
{
    threadgroup float part[ONCE_MAX];
    column_once<true, false, true, float, half>(rows, cols, cpt, s, grad, y, g16, nullptr, db, part, t, tg);
}
kernel void column_sum_h16_once(ONCE_DIMS, device const half* in [[buffer(4)]], device float* out [[buffer(5)]], ONCE_IDS)
{
    threadgroup float part[ONCE_MAX];
    column_once<false, false, false, half, float>(rows, cols, cpt, s, in, nullptr, nullptr, nullptr, out, part, t, tg);
}

// LayerNorm 的 dγ、dβ 一次做完:dgamma[c] = s_g·Σ dy·x̂,dbeta[c] = s_b·Σ dy,和 layernorm_param_grads 再加一轮逐位相同。
kernel void layernorm_param_grads_once(constant uint&      rows   [[buffer(0)]],
                                       constant uint&      cols   [[buffer(1)]],
                                       constant uint&      cpt    [[buffer(2)]],
                                       constant float&     s_g    [[buffer(3)]],
                                       constant float&     s_b    [[buffer(4)]],
                                       device const float* x      [[buffer(5)]],
                                       device const float* mean   [[buffer(6)]],
                                       device const float* rstd   [[buffer(7)]],
                                       device const float* dy     [[buffer(8)]],
                                       device float*       dgamma [[buffer(9)]],
                                       device float*       dbeta  [[buffer(10)]],
                                       ONCE_IDS)
{
    threadgroup float part_g[ONCE_MAX], part_b[ONCE_MAX];
    uint segments = (rows + SEG - 1) / SEG;
    uint seg = t / cpt, c = tg * cpt + t % cpt;
    float acc_g = 0.0f, acc_b = 0.0f;
    if (seg < segments && c < cols) {
        uint first = seg * SEG, end = first + SEG;
        if (end > rows) end = rows;
        ln_segment_sums(cols, first, end, c, x, mean, rstd, dy, acc_g, acc_b);
    }
    part_g[t] = acc_g;
    part_b[t] = acc_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (seg == 0 && c < cols) {
        float total_g = acc_g, total_b = acc_b;
        if (segments > 1) {
            total_g = 0.0f;
            total_b = 0.0f;
            for (uint k = 0; k < segments; ++k) {
                total_g += part_g[k * cpt + t];
                total_b += part_b[k * cpt + t];
            }
        }
        dgamma[c] = s_g == 1.0f ? total_g : total_g * s_g;
        dbeta[c] = s_b == 1.0f ? total_b : total_b * s_b;
    }
}

// ---------------------------------------------------------------- 几份一起求和(*_x4,第 6 版,layer4_half 的 BATCH_NODE_GRADS)
//
// 注意力节点的反向里,形状相同、互不相干的几次按列求和原来各发一次 launch:v、k、q 三个 Linear 的 db(连同转 half 的那一遍),
// 四个权重 Wo、Wv、Wk、Wq 拆 K 之后各自那次 rows = 8 的相加。*_x4 一次 launch 做最多 4 份:grid 的第三维是第几份
// (第 w 份用第 w 组的输入、输出、s),count 份以外(grid 第三维多发的)什么都不做。每一份里的线程照上面同名的 kernel
// (column_sum_scale、linear_grad、linear_grad_once)一字不差地做,所以和分开发逐位相同。不满 4 份时,主机把最后一份的
// buffer 重复绑在空着的槽上(Metal 要求声明的 buffer 都绑了),count 让它们不被碰到。
// CUDA 里同样的写法是 kernel 多收几组指针、用 blockIdx.z 挑(这个文件在方言测试的跳过表里,没有逐位对过)。

#define X4_SCALES constant float& s0 [[buffer(3)]], constant float& s1 [[buffer(4)]], constant float& s2 [[buffer(5)]], \
                  constant float& s3 [[buffer(6)]]

// count 份按列求和的一轮:第 w 份是 column_sum_scale(rows, cols, s_w, in_w, out_w)。
kernel void column_sum_scale_x4(constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]],
                                constant uint& count [[buffer(2)]], X4_SCALES,
                                device const float* in0 [[buffer(7)]], device const float* in1 [[buffer(8)]],
                                device const float* in2 [[buffer(9)]], device const float* in3 [[buffer(10)]],
                                device float* out0 [[buffer(11)]], device float* out1 [[buffer(12)]],
                                device float* out2 [[buffer(13)]], device float* out3 [[buffer(14)]],
                                uint3 gid [[thread_position_in_grid]])
{
    uint w = gid.z;
    if (w >= count || w >= 4) return;
    device const float* const ins[4] = {in0, in1, in2, in3};
    device float* const outs[4] = {out0, out1, out2, out3};
    const float ss[4] = {s0, s1, s2, s3};
    column_pass<false, false, false, float, float>(rows, cols, ss[w], ins[w], nullptr, nullptr, nullptr, outs[w], gid.x);
}

// count 个(不带 relu 的)Linear 反向的第一遍:第 w 份是 linear_grad(rows, cols, s_w, grad_w, g16_w, part_w)。
kernel void linear_grad_x4(constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]],
                           constant uint& count [[buffer(2)]], X4_SCALES,
                           device const float* grad0 [[buffer(7)]], device const float* grad1 [[buffer(8)]],
                           device const float* grad2 [[buffer(9)]], device const float* grad3 [[buffer(10)]],
                           device half* g0 [[buffer(11)]], device half* g1 [[buffer(12)]],
                           device half* g2 [[buffer(13)]], device half* g3 [[buffer(14)]],
                           device float* part0 [[buffer(15)]], device float* part1 [[buffer(16)]],
                           device float* part2 [[buffer(17)]], device float* part3 [[buffer(18)]],
                           uint3 gid [[thread_position_in_grid]])
{
    uint w = gid.z;
    if (w >= count || w >= 4) return;
    device const float* const grads[4] = {grad0, grad1, grad2, grad3};
    device half* const gs[4] = {g0, g1, g2, g3};
    device float* const parts[4] = {part0, part1, part2, part3};
    const float ss[4] = {s0, s1, s2, s3};
    column_pass<false, false, true, float, float>(rows, cols, ss[w], grads[w], nullptr, gs[w], nullptr, parts[w], gid.x);
}

// 同上,db 的全部求和也在这一次里(linear_grad_once 的 count 份):第 w 份是 linear_grad_once(rows, cols, cpt, s_w, …)。
// 这里的 return 在 barrier 之前,但整个 threadgroup 的 w 相同(第三维是 threadgroup 的下标),要走一起走,不会只有部分线程到 barrier。
kernel void linear_grad_once_x4(constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]],
                                constant uint& count [[buffer(2)]], X4_SCALES, constant uint& cpt [[buffer(7)]],
                                device const float* grad0 [[buffer(8)]], device const float* grad1 [[buffer(9)]],
                                device const float* grad2 [[buffer(10)]], device const float* grad3 [[buffer(11)]],
                                device half* g0 [[buffer(12)]], device half* g1 [[buffer(13)]],
                                device half* g2 [[buffer(14)]], device half* g3 [[buffer(15)]],
                                device float* db0 [[buffer(16)]], device float* db1 [[buffer(17)]],
                                device float* db2 [[buffer(18)]], device float* db3 [[buffer(19)]],
                                uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]])
{
    threadgroup float part[ONCE_MAX];
    uint w = tg.z;
    if (w >= count || w >= 4) return;
    device const float* const grads[4] = {grad0, grad1, grad2, grad3};
    device half* const gs[4] = {g0, g1, g2, g3};
    device float* const dbs[4] = {db0, db1, db2, db3};
    const float ss[4] = {s0, s1, s2, s3};
    column_once<false, false, true, float, float>(rows, cols, cpt, ss[w], grads[w], nullptr, gs[w], nullptr, dbs[w], part, t, tg.x);
}

// 第 7 版(layer4_half 的 HALF_DQKV):注意力节点反向的 dV、dK、dQ 只存 half 之后,v、k、q 三个 bias 的梯度改由这三块 half 按列求和。
// column_sum_h16_x4 是 count 份 column_sum_h16 的一轮,column_sum_h16_once_x4 是 count 份 column_sum_h16_once;其余照上面两个 *_x4。
kernel void column_sum_h16_x4(constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]],
                              constant uint& count [[buffer(2)]], X4_SCALES,
                              device const half* in0 [[buffer(7)]], device const half* in1 [[buffer(8)]],
                              device const half* in2 [[buffer(9)]], device const half* in3 [[buffer(10)]],
                              device float* out0 [[buffer(11)]], device float* out1 [[buffer(12)]],
                              device float* out2 [[buffer(13)]], device float* out3 [[buffer(14)]],
                              uint3 gid [[thread_position_in_grid]])
{
    uint w = gid.z;
    if (w >= count || w >= 4) return;
    device const half* const ins[4] = {in0, in1, in2, in3};
    device float* const outs[4] = {out0, out1, out2, out3};
    const float ss[4] = {s0, s1, s2, s3};
    column_pass<false, false, false, half, float>(rows, cols, ss[w], ins[w], nullptr, nullptr, nullptr, outs[w], gid.x);
}

// 同 linear_grad_once_x4:return 在 barrier 之前,但整个 threadgroup 的 w 相同,要走一起走。
kernel void column_sum_h16_once_x4(constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]],
                                   constant uint& count [[buffer(2)]], X4_SCALES, constant uint& cpt [[buffer(7)]],
                                   device const half* in0 [[buffer(8)]], device const half* in1 [[buffer(9)]],
                                   device const half* in2 [[buffer(10)]], device const half* in3 [[buffer(11)]],
                                   device float* out0 [[buffer(12)]], device float* out1 [[buffer(13)]],
                                   device float* out2 [[buffer(14)]], device float* out3 [[buffer(15)]],
                                   uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]])
{
    threadgroup float part[ONCE_MAX];
    uint w = tg.z;
    if (w >= count || w >= 4) return;
    device const half* const ins[4] = {in0, in1, in2, in3};
    device float* const outs[4] = {out0, out1, out2, out3};
    const float ss[4] = {s0, s1, s2, s3};
    column_once<false, false, false, half, float>(rows, cols, cpt, ss[w], ins[w], nullptr, nullptr, nullptr, outs[w], part, t, tg.x);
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
// matmul_half_nt_h16only 是同一个写法的另一种 epilogue:不加 res、不写 float,只写 half 的 C16 = half(A·Bᵀ)(注意力节点里输出
// 投影的反向 dx 只喂给后面两个矩阵乘,见文件最后一节),和 matmul_half_nt 写出 C、再 float_to_half 逐位相同。
// MASK(第 7 版,matmul_half_nt_relu16_h16only,layer4_half 的 HALF_DC):只写 half,写之前套 relu 的掩码 Y16 > 0(Y16 是 M×N 的
// half,MLP 节点里 fc 只写 half 的输出):C16 = half(Y16 > 0 ? A·Bᵀ : 0)。和「matmul_half_nt 写出 float、linear_grad_relu16 拿 Y16
// 套掩码再转 half」那一串的 g16 逐位相同(同一个 matmul2d、同一个三元式、同一次舍入),只是 float 的那一块不写不读。
template <bool RES, bool F32, bool MASK = false>
static void nt_epilogue_tile(uint M, uint N, uint K, device half* A, device half* B, device const float* res,
                             device float* C, device half* C16, uint2 bid, device const half* Y16 = nullptr)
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
        if (F32)       C[at] = RES ? res[at] + acc[i] : acc[i];
        else if (MASK) C16[at] = half(Y16[at] > half(0) ? acc[i] : 0.0f);
        else           C16[at] = half(acc[i]);
    }
}

kernel void matmul_half_nt_res(constant uint& M [[buffer(0)]], constant uint& N [[buffer(1)]], constant uint& K [[buffer(2)]],
                               device half* A [[buffer(3)]], device half* B [[buffer(4)]], device const float* res [[buffer(5)]],
                               device float* C [[buffer(6)]], uint2 bid [[threadgroup_position_in_grid]])
{ nt_epilogue_tile<true, true>(M, N, K, A, B, res, C, nullptr, bid); }

kernel void matmul_half_nt_h16only(constant uint& M [[buffer(0)]], constant uint& N [[buffer(1)]], constant uint& K [[buffer(2)]],
                                   device half* A [[buffer(3)]], device half* B [[buffer(4)]], device half* C16 [[buffer(5)]],
                                   uint2 bid [[threadgroup_position_in_grid]])
{ nt_epilogue_tile<false, false>(M, N, K, A, B, nullptr, nullptr, C16, bid); }

kernel void matmul_half_nt_relu16_h16only(constant uint& M [[buffer(0)]], constant uint& N [[buffer(1)]],
                                          constant uint& K [[buffer(2)]], device half* A [[buffer(3)]], device half* B [[buffer(4)]],
                                          device const half* Y16 [[buffer(5)]], device half* C16 [[buffer(6)]],
                                          uint2 bid [[threadgroup_position_in_grid]])
{ nt_epilogue_tile<false, false, true>(M, N, K, A, B, nullptr, nullptr, C16, bid, Y16); }

// ---------------------------------------------------------------- 注意力合成一个节点(attention_*、causal_softmax_*、layernorm_forward_h16)
//
// half 模式下第 4 层把整段注意力(q、k、v 三个 Linear → 打分 → 因果 softmax → 乘 v → 输出投影加残差)合成计算图里的一个节点
// (layer4_half.attention),中间量不建 Tensor,也不再拆头、并头:q、k、v 的 Linear 只写 half(linear_half_bias_h16only),
// 留在 [B·T × C](C = H·D)的排布里;注意力的矩阵乘直接在这个排布上按头取子矩阵。第 g = b·H + h 组(第 b 条序列的第 h 个头)
// 是从第 b·T 行、第 h·D 列起的 T 行 D 列,行距 C:元素 (i, j) 在 (b·T + i)·C + h·D + j(head_offset 算起点)。
// matmul2d 的张量用「指针 + extents + 行距」构造:tensor_inline(p, dextents(D, T), array<int32_t, 2>{1, C}),第 0 维(列)
// 步长 1、第 1 维(行)步长 C。头文件没写 matmul2d 收不收带行距的张量,下面几条是实测钉住的:开发时(2026-12-04,M5 Max)
// 四种矩阵乘在 13 个形状上(含 T = 1、17、65、257、300,D = 1、5、7、33、65、128,B·H 到 384)和「先 permute 成 (n, T, D)
// 紧挨着存、再用上面的 matmul_half_*」逐位相同,输出后面的哨兵没被动;tests/test_half.py 每次都比。时间也一样(L 配置
// n = 384、T = 256、D = 64:打分 417 对 428 µs,nn 244 对 244,tn 214 对 215)。
//
// 六次矩阵乘(n = B·H 组,每组 T×T 或 T×D;转置不搬数据,见文件开头):
//   前向 打分   S_g = Q_g·K_gᵀ             attention_nt         两个输入都是带行距的子矩阵,输出 (n, T, T) 紧挨着存的 float
//        输出   O_g = P16_g·V_g            attention_nn_h16only P16 是 softmax 写出的 (n, T, T) half;只写 half,直接写进
//                                                              [B·T × C](并头之后的排布,只喂给输出投影)
//   反向 dP_g = dO_g·V_gᵀ                  attention_nt         同打分
//        dV_g = P16_gᵀ·dO_g                attention_tn         float 写进 [B·T × C](V 的 Linear 反向要 float:db 是按列和)
//        dQ_g = dS16_g·K_g                 attention_nn         同上
//        dK_g = dS16_gᵀ·Q_g                attention_tn         同上
// float 输出用 matmul2d 直接写带行距的 device 张量(和 cooperative_tensor 再逐格写相比,S 配置 8.6 对 19.5 µs);只写 half 的
// 那个只能走 cooperative_tensor(和上面 Linear 的 epilogue 同样写法)。直接写的那几个 shader 校验看不到(matmul2d 自己的写入
// 它不覆盖),越界写到别的头的列上也不会出 buffer:测试里只发一组,别的头的列和行尾都填哨兵,确认一个都没被动。
// 参数都是 (n, H, T, D, A, B, C),grid = (列块, 行块, 组),每组 128 个线程;多发的整组返回。下标是 uint,要求 n·T·T、B·T·C
// 都小于 2³²,代码里没查。
//
// softmax:causal_softmax_h16 和 attention.metal 的 causal_softmax_forward 一字不差,只是每格算出的 v 写两份:float 的 y(反向
// 要用)和 half 的 y16(两次矩阵乘要用),等于原来「写出 y、再 float_to_half」;causal_softmax_h16only 是 no_grad() 里用的,
// 只写 y16。causal_softmax_backward_h16only 同样照抄 causal_softmax_backward,只写 half 的 dx(它只喂给 dQ、dK 两个矩阵乘)。
// layernorm_forward_h16 照抄 layernorm.metal 的 layernorm_forward,另写 half 的 y16(LayerNorm 的结果接着喂给矩阵乘时用:ln1 →
// q、k、v,ln2 → fc,ln_f → head)。表达式和语句的分法都不能改:「乘完再加」写在一句里时编译器会合成 FMA(比如
// s += exp(scale·x - m)、dot += y·dy、γ·x̂ + β),原 kernel 怎么写这里就怎么写,两边合成得一样,结果才逐位相同。
// 这几个按 Metal 4.0 编(本文件的编法),原来的按默认版本编;开发时在很宽的值域(到 ±3e38)、非规格化数、NaN、±inf 上
// 和原 kernel 逐位比过,没有差别;tests/test_half.py 每次都比。
//
// CUDA 一侧:matmul2d 的四个没有对应的 kernel 写法(本文件在方言测试的跳过表里)。主机端的对应物是带指针数组的批量 GEMM:
// cublasSgemmBatched 的 Aarray、Barray、Carray 是「arrays of pointers to matrices」,lda 是「Leading dimension of two-dimensional
// array used to store each matrix A[i]」(2026-12-04 对着 cuBLAS 文档核过),由这两条定义推出:第 g 组的指针取子矩阵的起点、lda = C 就是
// 这里的取法(推出来的,不是原话);half 输入、float 累加的应该是 cublasGemmBatchedEx(文档目录里有,正文这次没核)。strided-batched 那一族不行:相邻两组的
// 起点差(同一序列里差 D,跨序列差 T·C - (H-1)·D)不是常数。softmax、LayerNorm 的 CUDA 写法和 attention.metal、layernorm.metal
// 头部的一样,只是最后那个循环把 v 先算进变量,再 y[...] = v; y16[...] = __float2half(v);(没有逐位对过)。

static inline uint head_offset(uint g, uint H, uint T, uint D) { return (g / H) * T * (H * D) + (g % H) * D; }

#define ATTN_ARGS constant uint& n [[buffer(0)]], constant uint& H [[buffer(1)]], constant uint& T [[buffer(2)]], \
                  constant uint& D [[buffer(3)]], device half* A [[buffer(4)]], device half* B [[buffer(5)]]
#define ATTN_BID  uint3 bid [[threadgroup_position_in_grid]]

// C_g = A_g·B_gᵀ:A_g、B_g 都是 [B·T × C] 里第 g 组的子矩阵(T 行 D 列,行距 C),C 是 (n, T, T) 紧挨着存的 float。
kernel void attention_nt(ATTN_ARGS, device float* C [[buffer(6)]], ATTN_BID)
{
    int row0 = int(bid.y) * TM, col0 = int(bid.x) * TN;
    if (bid.z >= n || row0 >= int(T) || col0 >= int(T)) return;   // 多发的:整组返回
    using E = dextents<int32_t, 2>;
    int ld = int(H * D);
    uint off = head_offset(bid.z, H, T, D);
    tensor<device half,  E, tensor_inline> tA(A + off, E(D, T), array<int32_t, 2>{1, ld});
    tensor<device half,  E, tensor_inline> tB(B + off, E(D, T), array<int32_t, 2>{1, ld});   // 存成 T 行 D 列,取转置
    tensor<device float, E, tensor_inline> tC(C + bid.z * T * T, E(T, T));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    auto a = tA.slice(0, row0);
    auto b = tB.slice(0, col0);
    auto c = tC.slice(col0, row0);
    op.run(a, b, c);                   // 本组 128 个线程都要走到这里
}

// C_g = op(A_g)·B_g,写进 [B·T × C] 里第 g 组的子矩阵:A 是 (n, T, T) 紧挨着存的 half(TA 时取第 g 块的转置),B_g 是 [B·T × C]
// 里第 g 组的子矩阵(T 行 D 列,行距 C)。H16ONLY 时只写 half 的 C16(走 cooperative_tensor 逐格写),否则 matmul2d 直接写 float
// 的 C(带行距的张量)。
template <bool TA, bool H16ONLY>
static void attention_mix_tile(uint n, uint H, uint T, uint D, device half* A, device half* B, device float* C,
                               device half* C16, uint3 bid)
{
    int row0 = int(bid.y) * TM, col0 = int(bid.x) * TN;
    if (bid.z >= n || row0 >= int(T) || col0 >= int(D)) return;   // 多发的:整组返回
    using E = dextents<int32_t, 2>;
    int ld = int(H * D);
    uint off = head_offset(bid.z, H, T, D);
    tensor<device half, E, tensor_inline> tA(A + bid.z * T * T, E(T, T));
    tensor<device half, E, tensor_inline> tB(B + off, E(D, T), array<int32_t, 2>{1, ld});   // K = T 行、N = D 列
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), TA, false);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    auto a = TA ? tA.slice(row0, 0) : tA.slice(0, row0);
    auto b = tB.slice(col0, 0);
    if (!H16ONLY) {
        tensor<device float, E, tensor_inline> tC(C + off, E(D, T), array<int32_t, 2>{1, ld});
        auto c = tC.slice(col0, row0);
        op.run(a, b, c);
        return;
    }
    auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    op.run(a, b, acc);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);   // [0] 是列,[1] 是行(块内)
        uint row = uint(row0 + int(idx[1])), col = uint(col0 + int(idx[0]));
        if (row >= T || col >= D) continue;             // 边上的块:落在这一组之外的格子不写
        C16[off + row * uint(ld) + col] = half(acc[i]);
    }
}

kernel void attention_nn(ATTN_ARGS, device float* C [[buffer(6)]], ATTN_BID)
{ attention_mix_tile<false, false>(n, H, T, D, A, B, C, nullptr, bid); }
kernel void attention_tn(ATTN_ARGS, device float* C [[buffer(6)]], ATTN_BID)
{ attention_mix_tile<true, false>(n, H, T, D, A, B, C, nullptr, bid); }
kernel void attention_nn_h16only(ATTN_ARGS, device half* C16 [[buffer(6)]], ATTN_BID)
{ attention_mix_tile<false, true>(n, H, T, D, A, B, nullptr, C16, bid); }
// 第 7 版(layer4_half 的 HALF_DQKV):反向的 dV = P16ᵀ·dO、dK = dS16ᵀ·Q 只写 half(dQ = dS16·K 用上面的 attention_nn_h16only)。
// 它们只喂给 v、k、q 三个 Linear 的反向(两个矩阵乘和 db 的按列和),和 attention_tn 写出 float 再转 half 逐位相同。
kernel void attention_tn_h16only(ATTN_ARGS, device half* C16 [[buffer(6)]], ATTN_BID)
{ attention_mix_tile<true, true>(n, H, T, D, A, B, nullptr, C16, bid); }

// 因果 softmax 的前向,和 attention.metal 的 causal_softmax_forward 一字不差(一个线程一行,第 r 行只看 j ≤ r % cols),
// 每格的值写 float 的 y(F32 时)和 half 的 y16。
template <bool F32>
static void softmax_rows(uint rows, uint cols, float scale, device const float* x, device float* y, device half* y16, uint r)
{
    if (r >= rows) return;
    uint last = r % cols;
    device const float* xr = x + r * cols;
    float m = scale * xr[0];
    for (uint j = 1; j <= last; ++j) m = fmax(m, scale * xr[j]);
    float s = 0.0f;
    for (uint j = 0; j <= last; ++j) s += exp(scale * xr[j] - m);
    for (uint j = 0; j < cols; ++j) {
        float v = j <= last ? exp(scale * xr[j] - m) / s : 0.0f;
        if (F32) y[r * cols + j] = v;
        y16[r * cols + j] = half(v);
    }
}

kernel void causal_softmax_h16(constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]],
                               constant float& scale [[buffer(2)]], device const float* x [[buffer(3)]],
                               device float* y [[buffer(4)]], device half* y16 [[buffer(5)]],
                               uint r [[thread_position_in_grid]])
{ softmax_rows<true>(rows, cols, scale, x, y, y16, r); }
kernel void causal_softmax_h16only(constant uint& rows [[buffer(0)]], constant uint& cols [[buffer(1)]],
                                   constant float& scale [[buffer(2)]], device const float* x [[buffer(3)]],
                                   device half* y16 [[buffer(4)]], uint r [[thread_position_in_grid]])
{ softmax_rows<false>(rows, cols, scale, x, nullptr, y16, r); }

// 因果 softmax 的反向,和 causal_softmax_backward 一字不差,dx 只写 half。YT 是 y 的元素类型(第 7 版):float 时和原来一字不差;
// half 时(causal_softmax_backward_y16,layer4_half 的 HALF_P 且 FUSE_SCORES 关着)前向只存了 half 的权重 P16,这里拿它当 y:
// 读进来先转成 float(精确),式子和语句照旧,所以结果和「把 half(y) 转回 float 喂给 float 的版本」逐位相同,差别只在 y 舍入成了 half。
template <typename YT>
static void softmax_backward_rows(uint rows, uint cols, float scale, device const YT* y, device const float* dy,
                                  device half* dx16, uint r)
{
    if (r >= rows) return;
    uint last = r % cols;
    float dot = 0.0f;
    for (uint j = 0; j <= last; ++j) dot += float(y[r * cols + j]) * dy[r * cols + j];
    for (uint j = 0; j < cols; ++j) {
        float v = j <= last ? scale * float(y[r * cols + j]) * (dy[r * cols + j] - dot) : 0.0f;
        dx16[r * cols + j] = half(v);
    }
}

kernel void causal_softmax_backward_h16only(constant uint&      rows  [[buffer(0)]],
                                            constant uint&      cols  [[buffer(1)]],
                                            constant float&     scale [[buffer(2)]],
                                            device const float* y     [[buffer(3)]],
                                            device const float* dy    [[buffer(4)]],
                                            device half*        dx16  [[buffer(5)]],
                                            uint r [[thread_position_in_grid]])
{ softmax_backward_rows<float>(rows, cols, scale, y, dy, dx16, r); }
kernel void causal_softmax_backward_y16(constant uint&      rows  [[buffer(0)]],
                                        constant uint&      cols  [[buffer(1)]],
                                        constant float&     scale [[buffer(2)]],
                                        device const half*  y16   [[buffer(3)]],
                                        device const float* dy    [[buffer(4)]],
                                        device half*        dx16  [[buffer(5)]],
                                        uint r [[thread_position_in_grid]])
{ softmax_backward_rows<half>(rows, cols, scale, y16, dy, dx16, r); }

// LayerNorm 的前向,和 layernorm.metal 的 layernorm_forward 一字不差(ε 同样是 1e-5),另写 half 的 y16。
constant constexpr float LN_EPS = 1e-5f;
kernel void layernorm_forward_h16(constant uint&      rows  [[buffer(0)]],
                                  constant uint&      cols  [[buffer(1)]],
                                  device const float* x     [[buffer(2)]],
                                  device const float* gamma [[buffer(3)]],
                                  device const float* beta  [[buffer(4)]],
                                  device float*       y     [[buffer(5)]],
                                  device float*       mean  [[buffer(6)]],
                                  device float*       rstd  [[buffer(7)]],
                                  device half*        y16   [[buffer(8)]],
                                  uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    device const float* xr = x + r * cols;
    float mu = 0.0f;
    for (uint j = 0; j < cols; ++j) mu += xr[j];
    mu = mu / (float)cols;
    float var = 0.0f;
    for (uint j = 0; j < cols; ++j) var += (xr[j] - mu) * (xr[j] - mu);
    float rs = 1.0f / sqrt(var / (float)cols + LN_EPS);
    for (uint j = 0; j < cols; ++j) {
        float v = gamma[j] * ((xr[j] - mu) * rs) + beta[j];
        y[r * cols + j] = v;
        y16[r * cols + j] = half(v);
    }
    mean[r] = mu;
    rstd[r] = rs;
}

// 四块一样大的 float 一次转成 half(注意力节点的 Wq、Wk、Wv、Wo,layer4_half 的 FUSE_QKV):第 i 个线程转第 i / n 块的第 i % n 个,
// 和 matmul_mpp.metal 的 float_to_half 同一个转换(舍入到最近、一样近取偶),逐位相同,只是四次 launch 变一次。参数是叶子,
// 每次前向现转(不缓存,规矩见 layer4_half._half)。等价的 CUDA 写法(没有逐位对过):
//   __global__ void float_to_half_x4(unsigned int n, const float* x0, const float* x1, const float* x2, const float* x3,
//                                    __half* y0, __half* y1, __half* y2, __half* y3)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i >= 4 * n) return;
//       unsigned int which = i / n, k = i % n;
//       const float* x = which == 0 ? x0 : which == 1 ? x1 : which == 2 ? x2 : x3;
//       __half* y = which == 0 ? y0 : which == 1 ? y1 : which == 2 ? y2 : y3;
//       y[k] = __float2half(x[k]);
//   }
//   float_to_half_x4<<<(4 * n + 255) / 256, 256>>>(n, d_x0, d_x1, d_x2, d_x3, d_y0, d_y1, d_y2, d_y3);
kernel void float_to_half_x4(constant uint&      n  [[buffer(0)]],
                             device const float* x0 [[buffer(1)]], device const float* x1 [[buffer(2)]],
                             device const float* x2 [[buffer(3)]], device const float* x3 [[buffer(4)]],
                             device half*        y0 [[buffer(5)]], device half*        y1 [[buffer(6)]],
                             device half*        y2 [[buffer(7)]], device half*        y3 [[buffer(8)]],
                             uint i [[thread_position_in_grid]])
{
    if (i >= 4 * n) return;
    uint which = i / n, k = i % n;
    device const float* x = which == 0 ? x0 : which == 1 ? x1 : which == 2 ? x2 : x3;
    device half* y = which == 0 ? y0 : which == 1 ? y1 : which == 2 ? y2 : y3;
    y[k] = half(x[k]);
}

// ---------------------------------------------------------------- 打分并进 softmax(attention_softmax*,layer4_half 的 FUSE_SCORES)
//
// 上一节的做法里,打分 S = Q·Kᵀ 写出一整块 float (n, T, T)(L 配置每层 100 MB),softmax 再读回来;反向的 dP = dO·Vᵀ 也是写一块、
// softmax 的反向读一块。这两处每层各多搬约 200 MB,而这两个矩阵乘本身很便宜(K = D)。这里把矩阵乘并进 softmax:一个
// threadgroup 管一组的 64 行,沿列一块块(64 列)现算 S 或 dP,用完就扔,不写出去。对角线上的那一块(最后一块)算一次、结果
// 一直留在寄存器里(hold);其余的块每一遍现算一次(前向三遍,反向两遍;矩阵乘便宜,搬字节贵)。
//
// 逐位相同的要求:softmax 的 max、Σ exp、Σ y·dy 都是「一个线程顺着 j = 0, 1, … 加一整行」,加法的顺序一变末位就变。所以
// 按行的那一步照原样一个线程管一行(64 个线程,另外 64 个等着):矩阵乘的结果先放进 threadgroup 内存(64 × 65 个 float,
// 多一列错开 bank),那 64 个线程再顺着 j 读、照原来的写法加(先读 16 个进寄存器再按顺序加,和 column_sum_scale 一样,
// 顺序不变)。只和每格自己有关的那几步(前向的 scale·s、exp(scale·s - max),写 y = exp(scale·s - max)/sum,写
// dS = scale·y·(dP - dot))不用排队,128 个线程从 cooperative_tensor 各算各的。反向的 y·dP 不能先乘好:原 kernel 把它和加法
// 写在一句里(可能合成 FMA),所以 dP 原样放进 threadgroup 内存,乘加由管这一行的线程照原句做。式子和语句的分法照抄
// causal_softmax_forward / causal_softmax_backward。同一块算几遍结果都一样(同一个 matmul2d、同一块输入);和上一节
// attention_nt 写出来再读的那份也逐位相同(cooperative_tensor 和直接写 device 张量的结果一样,tests/test_half.py 比)。
//
// 第 r 行(组内第 i 行)只看 j ≤ i:列块 cb 的起点 cb·64 大于这一行块的最后一行时整块都被遮住,不算矩阵乘,直接写 0。
// 前向三遍:① 求每行的 max,② 求 Σ exp(scale·s - max),③ 写 y(F32 时)和 y16;反向两遍:① 求每行的 dot = Σ y·dP(y 从
// 前向写出的 float P 里读),② 写 dS16。grid = (1, 行块, 组),每组 128 个线程(matmul2d 要 4 个 SIMD-group)。
// 快不快看形状(2026-12-04,M5 Max,n = 384,连发 40 次的平均):T = 256、D = 64 时前向 819 µs,分开做(attention_nt 加
// causal_softmax_h16)1,287;T = 512 时 1,502 对 2,904;T = 128 时 248 对 205、T = 64 时 70 对 39,反而慢(按行的那一步只有
// 64 个线程、一块块之间要等 barrier,短的行藏不住延迟)。试过把 threadgroup 内存按 16 列分段放(多放几个 threadgroup),更慢。
// 端到端(只开 FUSE_ATTENTION 对再开 FUSE_SCORES,同一进程交替量 3 轮,set_isolate_large 关 / 开):L +10.3% / +9.9%,
// M -0.7% / -0.2%,S +1.5% / +0.9%(S 受发射次数限制,每层少两次 launch 抵掉了)。M 的损失在量的误差附近,所以不按形状分开,
// 一律用它;形状再小、T 再短的模型上可能变慢。
// 没有 CUDA 的 kernel 写法(用到 matmul2d)。思路和 FlashAttention 一样是「不写出打分矩阵」,但 FlashAttention 用在线 softmax
// (边算边改 max 和分母),加法的顺序和这里不同,做不到和分开算逐位相同,这里不用。

constant constexpr uint SROW = 65;   // threadgroup 内存里一行 65 个 float(64 列 + 1,错开 bank)

// 第 cb 个列块(64 列)的 S(或 dP):这 64 行的 A 乘 B 的第 cb·64 列起的那几行的转置,结果留在 acc 里(每个线程拿着其中几格)。
#define TILE_RUN(acc, tB, cb)                                                                       \
    {                                                                                               \
        auto b = tB.slice(0, int(cb) * TN);                                                         \
        for (uint16_t e = 0; e < acc.get_capacity(); ++e)                                           \
            if (acc.is_valid_element(e)) acc[e] = 0.0f;                                             \
        op.run(a, b, acc);                                                                          \
    }

template <bool F32>
static void attention_softmax_rows(uint n, uint H, uint T, uint D, float scale, device half* Q, device half* K,
                                   device float* y, device half* y16, threadgroup float* S, threadgroup float* stats,
                                   uint3 bid, uint tid)
{
    int row0 = int(bid.y) * TM;
    if (bid.x != 0 || bid.z >= n || row0 >= int(T)) return;   // 多发的(grid 的 x 只要 1):整组返回
    using E = dextents<int32_t, 2>;
    int ld = int(H * D);
    uint off = head_offset(bid.z, H, T, D);
    tensor<device half, E, tensor_inline> tQ(Q + off, E(D, T), array<int32_t, 2>{1, ld});
    tensor<device half, E, tensor_inline> tK(K + off, E(D, T), array<int32_t, 2>{1, ld});   // 存成 T 行 D 列,取转置
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    auto a = tQ.slice(0, row0);
    auto b0 = tK.slice(0, 0);
    // last 是最后一个(对角线上的)列块,它的结果三遍都留在 hold 里不重算;其余列块每遍在 tmp 里现算
    auto hold = op.get_destination_cooperative_tensor<decltype(a), decltype(b0), float>();
    auto tmp = op.get_destination_cooperative_tensor<decltype(a), decltype(b0), float>();
    uint blocks = bid.y + 1, last = bid.y;             // 没被整块遮住的列块:0 … bid.y
    uint i = uint(row0) + tid;                         // tid < 64 的线程管组内第 i 行,只看 j ≤ i
    bool mine = tid < uint(TM) && i < T;
    device half* y16g = y16 + bid.z * T * T;
    device float* yg = y + bid.z * T * T;
    float m = 0.0f, s = 0.0f;
    // ① max、② Σ exp:每格要加进去的那个数(① scale·s,② exp(scale·s - max))只和这一格有关,128 个线程从 cooperative_tensor
    // 各算各的、放进 threadgroup 内存;按行顺着 j 的那一步(fmax、+=)才由一个线程管一行,顺序照 causal_softmax_forward。
    for (uint pass = 0; pass < 2; ++pass) {
        if (pass == 1) {                               // 第二遍要每行的 max
            if (mine) stats[tid] = m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint cb = 0; cb < blocks; ++cb) {
            thread auto& acc = cb == last ? hold : tmp;
            if (pass == 0 || cb != last) TILE_RUN(acc, tK, cb)
            for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                if (!acc.is_valid_element(e)) continue;
                auto idx = acc.get_multidimensional_index(e);
                uint r = uint(idx[1]), c = uint(idx[0]);
                S[r * SROW + c] = pass == 0 ? scale * acc[e] : exp(scale * acc[e] - stats[r]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (mine) {
                uint count = min(uint(TN), i + 1 - cb * TN);   // 这一块里 j ≤ i 的那几列(cb ≤ bid.y,所以至少 1)
                threadgroup const float* Sr = S + tid * SROW;
                uint jj = 0;
                if (pass == 0 && cb == 0) { m = Sr[0]; jj = 1; }   // 第 0 列:m 从它起步,和原 kernel 一样
                for (; jj + U <= count; jj += U) {             // 先读 16 个进寄存器,再按 j 从小到大加(顺序不变)
                    float v[U];
                    for (uint k = 0; k < U; ++k) v[k] = Sr[jj + k];
                    for (uint k = 0; k < U; ++k) {
                        if (pass == 0) m = fmax(m, v[k]);
                        else           s += v[k];
                    }
                }
                for (; jj < count; ++jj) {
                    if (pass == 0) m = fmax(m, Sr[jj]);
                    else           s += Sr[jj];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);   // 下一块要覆盖 S
        }
    }
    if (mine) stats[TM + tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint cb = 0; cb < blocks; ++cb) {             // ③ 写:每格只和自己有关,128 个线程各写各的
        thread auto& acc = cb == last ? hold : tmp;
        if (cb != last) TILE_RUN(acc, tK, cb)
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            uint r = uint(idx[1]), row = uint(row0) + r, j = cb * TN + uint(idx[0]);
            if (row >= T || j >= T) continue;
            float v = j <= row ? exp(scale * acc[e] - stats[r]) / stats[TM + r] : 0.0f;
            if (F32) yg[row * T + j] = v;
            y16g[row * T + j] = half(v);
        }
    }
    uint rows = min(uint(TM), T - uint(row0));
    for (uint r = 0; r < rows; ++r)                    // 整块被遮住的列(j ≥ blocks·64):写 0
        for (uint j = blocks * TN + tid; j < T; j += 128) {
            if (F32) yg[(uint(row0) + r) * T + j] = 0.0f;
            y16g[(uint(row0) + r) * T + j] = half(0.0f);
        }
}

kernel void attention_softmax(ATTN_ARGS, constant float& scale [[buffer(6)]], device float* y [[buffer(7)]],
                              device half* y16 [[buffer(8)]], ATTN_BID, uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float S[TM * SROW];
    threadgroup float stats[2 * TM];
    attention_softmax_rows<true>(n, H, T, D, scale, A, B, y, y16, S, stats, bid, tid);
}
kernel void attention_softmax_h16only(ATTN_ARGS, constant float& scale [[buffer(6)]], device half* y16 [[buffer(7)]],
                                      ATTN_BID, uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float S[TM * SROW];
    threadgroup float stats[2 * TM];
    attention_softmax_rows<false>(n, H, T, D, scale, A, B, nullptr, y16, S, stats, bid, tid);
}

// 反向:dP = dO·Vᵀ 一块块现算,dS16 = half(scale·y·(dP - dot)),dot = Σ_j y·dP(顺着 j 加,照 causal_softmax_backward)。
// A 是 dO、B 是 V(都是 [B·T × C] 里的子矩阵),y 是前向写出的 float P((n, T, T)),dS16 是 (n, T, T) 的 half。
// 「y·dP 加进 dot」写在一句里(和原 kernel 一样,可能合成 FMA),所以不能先由 128 个线程各自乘好:dP 原样放进 threadgroup 内存。
// YT 是 y 的元素类型(第 7 版):float 时(attention_softmax_backward)和原来一字不差;half 时(attention_softmax_backward_y16,
// layer4_half 的 HALF_P)y 就是前向写出的 half 权重 P16(前向不再写 float 的 P),读进来先转成 float(精确),其余照旧,所以结果和
// 「half(y) 转回 float 喂给 float 的版本」逐位相同,和 float 的 y 比只差在 y 舍入成了 half。
template <typename YT>
static void softmax_backward_tile(uint n, uint H, uint T, uint D, device half* A, device half* B, float scale,
                                  device const YT* y, device half* dS16, threadgroup float* S, threadgroup float* stats,
                                  uint3 bid, uint tid)
{
    int row0 = int(bid.y) * TM;
    if (bid.x != 0 || bid.z >= n || row0 >= int(T)) return;   // 多发的(grid 的 x 只要 1):整组返回
    using E = dextents<int32_t, 2>;
    int ld = int(H * D);
    uint off = head_offset(bid.z, H, T, D);
    tensor<device half, E, tensor_inline> tO(A + off, E(D, T), array<int32_t, 2>{1, ld});
    tensor<device half, E, tensor_inline> tV(B + off, E(D, T), array<int32_t, 2>{1, ld});
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    auto a = tO.slice(0, row0);
    auto b0 = tV.slice(0, 0);
    auto hold = op.get_destination_cooperative_tensor<decltype(a), decltype(b0), float>();   // 对角线上那一块,两遍都用
    auto tmp = op.get_destination_cooperative_tensor<decltype(a), decltype(b0), float>();
    uint blocks = bid.y + 1, last = bid.y;
    uint i = uint(row0) + tid;
    bool mine = tid < uint(TM) && i < T;
    device const YT* yg = y + bid.z * T * T;
    device half* dg = dS16 + bid.z * T * T;
    float dot = 0.0f;
    for (uint cb = 0; cb < blocks; ++cb) {             // ① dot,照 causal_softmax_backward 的顺序
        thread auto& acc = cb == last ? hold : tmp;
        TILE_RUN(acc, tV, cb)
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            S[uint(idx[1]) * SROW + uint(idx[0])] = acc[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mine) {
            uint count = min(uint(TN), i + 1 - cb * TN);
            threadgroup const float* Sr = S + tid * SROW;
            device const YT* yr = yg + i * T + cb * TN;
            uint jj = 0;
            for (; jj + U <= count; jj += U) {                 // 先读 16 对,再按 j 从小到大加(和原 kernel 同一句,顺序不变)
                float yv[U], pv[U];
                for (uint k = 0; k < U; ++k) { yv[k] = float(yr[jj + k]); pv[k] = Sr[jj + k]; }
                for (uint k = 0; k < U; ++k) dot += yv[k] * pv[k];
            }
            for (; jj < count; ++jj)
                dot += float(yr[jj]) * Sr[jj];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (mine) stats[tid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint cb = 0; cb < blocks; ++cb) {             // ② 写 dS16
        thread auto& acc = cb == last ? hold : tmp;
        if (cb != last) TILE_RUN(acc, tV, cb)
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto idx = acc.get_multidimensional_index(e);
            uint r = uint(idx[1]), row = uint(row0) + r, j = cb * TN + uint(idx[0]);
            if (row >= T || j >= T) continue;
            float v = j <= row ? scale * float(yg[row * T + j]) * (acc[e] - stats[r]) : 0.0f;
            dg[row * T + j] = half(v);
        }
    }
    uint rows = min(uint(TM), T - uint(row0));
    for (uint r = 0; r < rows; ++r)                    // 整块被遮住的列:写 0
        for (uint j = blocks * TN + tid; j < T; j += 128)
            dg[(uint(row0) + r) * T + j] = half(0.0f);
}

kernel void attention_softmax_backward(ATTN_ARGS, constant float& scale [[buffer(6)]], device const float* y [[buffer(7)]],
                                       device half* dS16 [[buffer(8)]], ATTN_BID, uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float S[TM * SROW];
    threadgroup float stats[TM];
    softmax_backward_tile<float>(n, H, T, D, A, B, scale, y, dS16, S, stats, bid, tid);
}
kernel void attention_softmax_backward_y16(ATTN_ARGS, constant float& scale [[buffer(6)]], device const half* y16 [[buffer(7)]],
                                           device half* dS16 [[buffer(8)]], ATTN_BID, uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float S[TM * SROW];
    threadgroup float stats[TM];
    softmax_backward_tile<half>(n, H, T, D, A, B, scale, y16, dS16, S, stats, bid, tid);
}

// ---------------------------------------------------------------- q、k、v 三路的 dx 一次加完(matmul_half_nt_sum3*,layer4_half 的 FUSE_DX)
//
// 注意力节点的反向里,h 从 v、k、q 三个 Linear 收到的梯度原来是一条链:dx_v = g_v·Wvᵀ(写出 float)→ dx_k = dx_v + g_k·Wkᵀ
// (matmul_half_nt_res 读回 dx_v、再写)→ dx_q = dx_k + g_q·Wqᵀ。这里一个 kernel 做完:三个 matmul2d 依次算进 cooperative_tensor,
// 在寄存器里按同样的先后加((res + v) + k) + q,只写一次。三次加法和原来是同样的 float 加法、同样的顺序(res、链上前一个总在
// 左边),逐位相同;L 配置每层少写读约 100 MB、少两次 launch。A_i 是 M×K 的 half,B_i 存成 N×K(取转置),res、C 是 M×N 的 float。
// 两个 cooperative_tensor 来自同一个 matmul2d,类型一样,第 e 格对应同一个 (行, 列)。没有 CUDA 的 kernel 写法(用到 matmul2d);
// cuBLAS 里是三次 gemm 都取 beta = 1、写进同一个 C(第一次 beta 看有没有 res)。
template <bool RES>
static void nt_sum3_tile(uint M, uint N, uint K, device half* A0, device half* A1, device half* A2, device half* B0,
                         device half* B1, device half* B2, device const float* res, device float* C, uint2 bid)
{
    int row0 = int(bid.y) * TM, col0 = int(bid.x) * TN;
    if (row0 >= int(M) || col0 >= int(N)) return;   // 多发的:整组返回
    using E = dextents<int32_t, 2>;
    tensor<device half, E, tensor_inline> tA0(A0, E(K, M)), tA1(A1, E(K, M)), tA2(A2, E(K, M));
    tensor<device half, E, tensor_inline> tB0(B0, E(K, N)), tB1(B1, E(K, N)), tB2(B2, E(K, N));   // 存成 N 行 K 列,取转置
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    auto a0 = tA0.slice(0, row0), a1 = tA1.slice(0, row0), a2 = tA2.slice(0, row0);
    auto b0 = tB0.slice(0, col0), b1 = tB1.slice(0, col0), b2 = tB2.slice(0, col0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    auto part = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    op.run(a0, b0, acc);                               // 本组 128 个线程都要走到这里
    if (RES) {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);   // [0] 是列,[1] 是行(块内)
            uint row = uint(row0 + int(idx[1])), col = uint(col0 + int(idx[0]));
            if (row < M && col < N) acc[i] = res[row * N + col] + acc[i];
        }
    }
    for (uint16_t i = 0; i < part.get_capacity(); ++i)
        if (part.is_valid_element(i)) part[i] = 0.0f;
    op.run(a1, b1, part);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = acc[i] + part[i];
    for (uint16_t i = 0; i < part.get_capacity(); ++i)
        if (part.is_valid_element(i)) part[i] = 0.0f;
    op.run(a2, b2, part);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        uint row = uint(row0 + int(idx[1])), col = uint(col0 + int(idx[0]));
        if (row >= M || col >= N) continue;
        C[row * N + col] = acc[i] + part[i];
    }
}

#define SUM3_ARGS constant uint& M [[buffer(0)]], constant uint& N [[buffer(1)]], constant uint& K [[buffer(2)]], \
                  device half* A0 [[buffer(3)]], device half* A1 [[buffer(4)]], device half* A2 [[buffer(5)]], \
                  device half* B0 [[buffer(6)]], device half* B1 [[buffer(7)]], device half* B2 [[buffer(8)]]
kernel void matmul_half_nt_sum3(SUM3_ARGS, device float* C [[buffer(9)]], uint2 bid [[threadgroup_position_in_grid]])
{ nt_sum3_tile<false>(M, N, K, A0, A1, A2, B0, B1, B2, nullptr, C, bid); }
kernel void matmul_half_nt_sum3_res(SUM3_ARGS, device const float* res [[buffer(9)]], device float* C [[buffer(10)]],
                                    uint2 bid [[threadgroup_position_in_grid]])
{ nt_sum3_tile<true>(M, N, K, A0, A1, A2, B0, B1, B2, res, C, bid); }

// ---------------------------------------------------------------- 只存 half 的中间量(第 7 版,layer4_half 的 HALF_P、FUSE_MLP、HALF_DC、HALF_DQKV)
//
// 大配置每步绑定的字节里还有几块 float 的中间量,读它的只有矩阵乘(本来就先转 half),或者只拿它当掩码、当 softmax 反向的 y。第 7 版把它们
// 改成只存 half,新 kernel 都是旧 kernel 换一个输入或输出的类型,跟着各自的近亲写在上面几节里:
//   linear_half_bias_relu_h16only   fc 的前向只写 half(MLP 节点,FUSE_MLP)                         Linear 的 epilogue 一节
//   linear_grad_relu16(_once)        掩码读 half 的 fc 输出(MLP 节点、HALF_DC 关着时)                 反向的按列求和、一次做完两节
//   matmul_half_nt_relu16_h16only   dc = g·Woutᵀ 在 epilogue 里套掩码、只写 half(HALF_DC)             matmul_half_nt_res 旁边
//   column_sum_h16(_once、_x4、_once_x4)  按列加只存 half 的梯度(fc、q、k、v 的 bias,HALF_DC、HALF_DQKV) 反向的按列求和、一次做完、*_x4 三节
//   attention_tn_h16only            反向的 dV、dK 只写 half(HALF_DQKV;dQ 用 attention_nn_h16only)     注意力合成一个节点一节
//   attention_softmax_backward_y16  softmax 的反向拿 half 的 P16 当 y(HALF_P)                          打分并进 softmax 一节
//   causal_softmax_backward_y16     同上,FUSE_SCORES 关着时那条路                                     注意力合成一个节点一节
// 写法:读 half 的地方先转成 float(half → float 是精确的),式子、语句、加法顺序一字不改;写 half 的地方就是原来写 float 再 float_to_half
// 的那一次舍入。所以每个新 kernel 和「把 half 在主机上转回 float、喂给旧 kernel(或旧 kernel 写出 float 再转 half)」逐位相同,
// tests/test_half.py 第 7 节每个都这样比,也和 float64 按舍入推出来的界比。
// 和不合并时数值上差三处(都是多了一次 half 舍入):softmax 反向的 y 舍入成 half;relu 的掩码按 half(y) > 0 判断(只在 0 < y ≤ 2⁻²⁵
// 时和 y > 0 不同:half 的最小非规格化数是 2⁻²⁴,2⁻²⁵ 正好一半,舍入到偶数得 0);fc、q、k、v 的 bias 梯度由舍入成 half 的梯度求和。
// 掩码的比较写成 y > half(0)(或 YT(0)):NaN、-0 不放行,和 float 的 y > 0.0f 一样。
// CUDA 一侧:读 half 是 __half2float(x),写 half 是 __float2half(x)(cuda_fp16.h;这两个名字这次没有对着文档核),其余和各自近亲的
// 写法一样(本文件在方言测试的跳过表里,没有逐位对过)。
