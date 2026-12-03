// matmul_mpp.metal:矩阵乘第 6 级(float 输入)和第 7 级(half 输入),阶梯的最后两级:Metal 4 的 Metal Performance Primitives(MPP)里的
// mpp::tensor_ops::matmul2d。siboehm 的博客没有这一级。要按 Metal 语言 4.0 编译,见第 2 层 compile()。
//
// 这一级的想法:kernel 里只说「这一组线程负责 C 的哪一块」,块里怎么切、怎么搬、用什么指令,全交给
// matmul2d。MPP 编程指南 1.1 节:Metal 4 引入 tensor 和 MPP,"for authoring machine learning kernels that
// leverage GPU neural accelerators in the Apple M5 chip"。Apple 的技术讲座 "Accelerate your machine learning
// workloads with the M5 and A19 GPUs" 说 M5 的每个 shader core 里都有 Neural Accelerator,和 ALU 并列;
// 没有加速器的老 GPU 上 "TensorOps falls back to optimized shader implementations"。
//
// 这里到底用没用上加速器,本项目看不到:本机 MTLDevice.counterSets 只有时间戳;讲座里看的是 Instruments 的 GPU 计数器
// (Neural Accelerator Utilization),用 xctrace 无头录制只录到一个光追计数器,要在 Instruments 界面里选计数器组,
// 这一步没做。只能从吞吐间接推断:开发时实测,half 输入的 matmul_mpp_half(只算这一个 kernel,
// 不含转换)明显快过同一块 GPU 用普通 FMA 指令做 half 运算的吞吐(另写的微基准,不在仓库里),由此推断它
// 用上了加速器。float 输入的 matmul_mpp 和 float FMA 的吞吐差不多,看不出加速;讲座里提到的张量类型也没有
// float32。复核时(2026-12-03,N = 2048、4096)的数:half FMA 约 21 TFLOP/s,matmul_mpp_half 这一个 kernel
// 约 45;float FMA 约 11,matmul_mpp 约 12。微基准未必摸到峰值,所以只是间接推断。阶梯的数字见 bench/results/。
//
// 要用到的三样东西:
//   * tensor:带形状的指针。tensor<device float, dextents<int32_t, 2>, tensor_inline>(p, extents) 把普通的
//     device 指针包成二维张量。dextents 里两个数的顺序是 (列数, 行数):第 0 维是内存里连续的那一维,所以
//     行主序的 A(M 行 K 列)写成 (K, M),B 写成 (N, K),C 写成 (N, M)。张量在 kernel 里现造,主机端不用建
//     MTLTensor,还是像前几级一样绑普通的 MTLBuffer。
//   * slice:t.slice(x, y) 是从第 x 列、第 y 行开始的子张量,形状算到原张量的边为止。
//   * matmul2d<描述符, 执行范围>:matmul2d_descriptor(m, n, k) 说「这一组线程算 C 的 m 行 × n 列」;k 写
//     dynamic_extent,表示 K 从输入张量的形状里读,run() 自己沿 K 循环。执行范围 execution_simdgroups<4>
//     表示本 threadgroup 的 4 个 SIMD-group 合作执行。头文件:"It is undefined behavior if the number of SIMD
//     groups dispatched does not match the number of SIMD groups that the operation was configured with"。
//     所以主机端必须按 4 × 32 = 128 个线程发射,由 layer3_blas.py 保证;少发了不会报错。
//
// 边界(任意 M、N、K):全交给 matmul2d。slice 出来的子张量只剩「从这里到原张量的边」那么大,头文件说这样写
// "will do edge checking for all thread groups against extents of original tensor"。我们只要把 grid 开成
// ceil(N/64) × ceil(M/64)。MPP 编程指南 2.3.5 节建议界内的块改用静态形状的 slice 省掉检查,开发时试过,
// 64×64 时快不了多少,这里不做。
// 描述符默认的 mode::multiply 把 A·B 直接写进 C,不读 C 原来的值。头文件开头写的却是 C = A*B + C,示例也说
// "Assumes C is is initialized to zero";测试里 C 事先填满哨兵值,结果仍然对,说明不是累加。
//
// half 输入(matmul_mpp_half):A、B 先由下面的 float_to_half 在 GPU 上转成 half,C 仍是 float。half 的尾数
// 11 位,两个 half 的乘积最多 22 位,放进 float(24 位)不会再舍入,所以误差只来自两处:输入各舍入一次,
// 之后按 float 累加。测试按这个推导给容差,实测误差也和 float 累加一致。
// 描述符第 6 个参数 relaxed_precision = true 时,头文件说允许 "to sacrifice accurancy for performance";
// 本机实测,结果和「先把 float 输入的尾数截成 10 位、再照常乘加」的很接近,但不逐位相同。本项目不用。
//
// 已知的坑:
//   * 静默算错。GitHub 上 aditvenk/mpp-bad-examples 报告(M4 Pro,macOS 26.6 和 27.2):tile 有一边到 256 或
//     512 时,某些 SIMD-group 个数下结果全错甚至是 NaN,不报任何错;"Every tile with both extents ≤ 128 is
//     correct"。它测的写法是目标用 cooperative_tensor、mode::multiply_accumulate、K 每步 32;本文件这种
//     目标是 device 张量、K 交给 run() 的写法它没测过。本机(M5 Max)照它的写法复现过:256×32、32×256、
//     64×512 配 1 个 SIMD-group,512×32 配 32 个,都错;64×64、128×128 配 4 个都对(512×32 配 8 个时
//     两次实验结论相反,说明算错不一定每次出现)。这里用 64×64 配 4 个,复核时反复跑了五千多次没出过错。
//   * 描述符的 m、n 都要是 8 的倍数,而且至少一个是 16 的倍数;k 若写成定值要是 16 的倍数,否则编译时 static_assert 报错。
//   * 张量的元素类型不能带 const:tensor<device const float, ...> 传给 run() 时编译报 static_assert
//     "Unsupported type"(实现里按 float、half 等类型精确匹配)。所以 A、B 参数写成 device float*。
//   * 头文件 MPPTensorOpsMatMul2d.h 里的示例有笔误:变量叫 matmulOp,调用写成 op.run;grid 按
//     ((M+63)/64, (N+31)/32) 开,slice 却拿 tgid.y 乘 64 去管 M;还用了这一版并不存在的 static_slice
//     (编译报 "no member named 'static_slice'",实际的写法是 slice<列数, 行数>(x, y))。照抄会错。
//   * Metal 语言低于 4.0 时 <metal_tensor> 和 MPP 的内容没启用(include 不报错),用到时编译报 "use of undeclared identifier 'mpp'"。
//   * extents 用 int32_t,单边不能超过 2^31 - 1;更大的矩阵没试过。
//
// CUDA 一侧没有一个函数和它对应。在 kernel 内部、由一个 block 的线程合作调用的块级 GEMM,NVIDIA 官方最接近的
// 是 cuBLASDx(文档:"enables you to perform selected linear algebra functions known from cuBLAS inside your
// CUDA kernel";Block 运算符:"Generates a collective operation to run in a single CUDA block")。主机端一句
// 算完整个矩阵乘的 cublasSgemm 不是它的对应物,在 Apple 这边对应的是 MPS 的 MPSMatrixMultiplication。
// cuBLASDx 写法的示意(只拼了描述 GEMM 的运算符,名字对照过文档的运算符表;没有编译过,本机也没有 CUDA。
// Arrangement 不写时默认是 <row_major, col_major, col_major>,和本项目行主序的 B、C 不符,所以三个都写。
// 示意以 half 输入的 matmul_mpp_half 为例;float 输入的 matmul_mpp 对应 Precision<float, float, float>):
//
//   #include <cublasdx.hpp>
//   using GEMM = decltype(cublasdx::Size<64, 64, 32>() + cublasdx::Precision<__half, __half, float>()
//                         + cublasdx::Type<cublasdx::type::real>() + cublasdx::Function<cublasdx::function::MM>()
//                         + cublasdx::Arrangement<cublasdx::row_major, cublasdx::row_major, cublasdx::row_major>()
//                         + cublasdx::SM<900>() + cublasdx::Block());
//   // kernel 里每个 block 沿 K 循环:把 A 的 64×32、B 的 32×64 搬进共享内存,调 GEMM().execute(...) 累加,
//   // 最后写回 C 的 64×64。execute 的参数形式见 cuBLASDx 文档的执行 API,这里不展开。

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int TM = 64, TN = 64;   // 一个 threadgroup 算 C 的 64 行 × 64 列
constant constexpr int SIMDGROUPS = 4;     // 4 个 SIMD-group = 128 个线程。主机端的 block 必须是这个数,见 layer3_blas.py

// 一个 threadgroup 的全部工作。T 是 A、B 的元素类型(float 或 half),C 总是 float。
template <typename T>
static void mpp_tile(uint M, uint N, uint K, device T* A, device T* B, device float* C, uint2 bid)
{
    // 整个矩阵包成张量,形状写 (列数, 行数)
    tensor<device T,     dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device T,     dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(N, K));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    // 算 TM × TN 的一块;K 从张量形状里读;A、B 都不转置
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, false);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    int row0 = int(bid.y) * TM, col0 = int(bid.x) * TN;   // 本组 C 块的左上角
    auto a = tA.slice(0, row0);       // A 的第 row0 行起、全部 K 列
    auto b = tB.slice(col0, 0);       // B 的全部 K 行、第 col0 列起
    auto c = tC.slice(col0, row0);
    op.run(a, b, c);                  // 本组 128 个线程都要走到这里
}

kernel void matmul_mpp(constant uint& M [[buffer(0)]],
                       constant uint& N [[buffer(1)]],
                       constant uint& K [[buffer(2)]],
                       device float*  A [[buffer(3)]],   // 不能写 const,见上面「已知的坑」
                       device float*  B [[buffer(4)]],
                       device float*  C [[buffer(5)]],
                       uint2 bid [[threadgroup_position_in_grid]])   // (x, y) = (列块, 行块)
{
    mpp_tile<float>(M, N, K, A, B, C, bid);
}

kernel void matmul_mpp_half(constant uint& M [[buffer(0)]],
                            constant uint& N [[buffer(1)]],
                            constant uint& K [[buffer(2)]],
                            device half*   A [[buffer(3)]],
                            device half*   B [[buffer(4)]],
                            device float*  C [[buffer(5)]],
                            uint2 bid [[threadgroup_position_in_grid]])
{
    mpp_tile<half>(M, N, K, A, B, C, bid);
}

// float → half,给 matmul_mpp_half 准备输入,一个线程转一个元素。本机实测和 numpy 的 astype(np.float16)
// 逐位相同(见测试):舍入到最近、一样近时取偶数;舍入后超出 half 的最大值 65504 的(绝对值 ≥ 65520)变成 ±inf,
// 太小的变成非规格化数或 0。
// 等价的 CUDA 写法:y[i] = __float2half(x[i]);(CUDA Math API:round-to-nearest-even)
kernel void float_to_half(constant uint&      n [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device half*        y [[buffer(2)]],
                          uint i [[thread_position_in_grid]])
{
    if (i < n) y[i] = half(x[i]);
}
