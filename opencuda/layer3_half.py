"""第 3 层:混合精度矩阵乘(half 输入、按 float 累加、float32 输出)要的库函数。只调第 2 层;和 layer3_blas 一样输出
由函数自己准备好再返回,全部异步。kernel 在 layer1_kernels/half.metal;float → half 用 matmul_mpp.metal 里阶梯第 7 级
也在用的 float_to_half。两个文件都按 Metal 语言 4.0 编。

和阶梯里的 mpp_half 后端(layer3_blas)不同:那个后端每次乘之前都把两个 float32 输入现转一遍 half,接口和别的后端一样。
这里把转换单拿出来,什么时候转、转好的留多久由调用方(第 4 层的 layer4_half)决定,一份 half 可以喂好几次矩阵乘。
另有两样是为了少搬字节:matmul 的 split(长 K、输出块很少时把 K 拆成几段并行算)和 linear(矩阵乘的结果在寄存器里
加 bias、残差、过 relu 再写出,见 half.metal 的 epilogue 一节)。
输出照常 rt.malloc;它会复用缓存里的旧 buffer(见第 2 层的 empty_cache),所以每个函数都把输出整块写满。
"""
import numpy as np

from . import layer2_runtime as rt
from .layer3_blas import _BLOCK, _SIMDGROUPS_4, _blocks, _need, column_sum


def _kernel(filename, name):
    return rt.load_module(filename, rt.LANGUAGE_VERSION_4_0).kernel(name)


def to_half(x, n):
    """float32 的 x[n] 转成 half(2n 字节),返回新的 buffer:舍入到最近、一样近取偶;绝对值 ≥ 65520 的变 ±inf,
    很小的变成非规格化数或 0(见 matmul_mpp.metal 的 float_to_half)。
    cuBLAS 没有对应的函数;CUDA 里逐元素是 __float2half(cuda_fp16.h),PyTorch 是 x.half()。"""
    _need(x, n, "x")
    out = rt.malloc(2 * n)
    _kernel("matmul_mpp.metal", "float_to_half").launch(_blocks(n), _BLOCK, np.uint32(n), x, out)
    return out


def scale(x, n, s):
    """s·x(float32 [n]),返回新的 buffer。对应 cublasSscal(handle, n, &alpha, x, 1),它原地改 x,这里输出到新 buffer。"""
    _need(x, n, "x")
    out = rt.malloc(4 * n)
    _kernel("half.metal", "scale").launch(_blocks(n), _BLOCK, np.uint32(n), np.float32(s), x, out)
    return out


def _need_half(buf, count, what):
    if buf.nbytes < 2 * count:   # half 每个元素 2 字节;_need 按 4 字节查,这里自己查
        raise ValueError(f"{what} 应该有 {count} 个 half({2 * count} 字节),这块 buffer 只有 {buf.nbytes} 字节")


def matmul(a, b, batch, M, N, K, trans_a=False, trans_b=False, split=1):
    """一批矩阵乘 C[g] = op(A[g])·op(B[g]),g = 0 … batch-1。A、B 是 half(to_half 转好的),返回新的 float32
    [batch×M×N]。op(A) 是 M×K:trans_a 时 A 的每组存成 K×M,取它的转置;B 同理。各组紧挨着存,和
    layer3_transformer.bmm 一样;batch = 1 就是普通的矩阵乘。转置不搬数据,交给 matmul2d 的转置标志(见 half.metal)。

    对应 cublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, &alpha, A, Atype, lda, strideA, B, Btype, ldb,
    strideB, &beta, C, Ctype, ldc, strideC, batchCount, computeType, algo),Atype = Btype = CUDA_R_16F,
    Ctype = CUDA_R_32F,computeType = CUBLAS_COMPUTE_32F(batch = 1 时是 cublasGemmEx)。行主序的换算照
    layer3_transformer.bmm:A、B 对调,m、n 对调,lda = trans_a ? M : K,ldb = trans_b ? K : N:

        cublasGemmStridedBatchedEx(handle, opB, opA, N, M, K, &one, d_B, CUDA_R_16F, ldb, K * N, d_A, CUDA_R_16F, lda,
                                   M * K, &zero, d_C, CUDA_R_32F, N, M * N, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);

    split > 1 是「拆 K」:只用于 batch = 1、trans_a、不 trans_b(反向的 dB = Aᵀ·dC 就是这个形状),K 要能被 split 整除。
    这时 A 存成 K×M、B 存成 K×N,沿 K 切成 split 段,每段正好是两者连续的 K/split 行,所以直接当成一批 split 个矩阵乘
    (不拷贝)算出 [split × M × N] 的部分和,再用 column_sum(rows = split)加起来。为什么:Linear 的 dW 输出只有
    in×out(GPT 里 128×128 到 384×1536,4 到 144 个 64×64 的块),K = B·T 却有 4096 到 16384,一块一个 threadgroup
    喂不饱 GPU;拆成 8 段就有 8 倍的 threadgroup。代价是多一次 launch、多写读一块 split·M·N 的部分和,段数大了求和
    反而比省下的多(以前试过拆成 64 段以上,收益被求和吃掉,撤回过)。求和的顺序变了:结果和不拆的在末位上不同,
    仍在 K 项求和的 γ_K 误差界里(任何加法顺序都是)。cuBLASLt 里这是算法配置的一项:CUBLASLT_ALGO_CONFIG_SPLITK_NUM
    (文档:"SPLITK_NUM parts of matrix multiplication will be computed in parallel")配 CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
    (中间结果按计算类型存在 workspace 里,另一步再加起来;这里计算类型和输出都是 float32)。拆不拆由调用方决定。
    """
    _need_half(a, batch * M * K, "A")
    _need_half(b, batch * K * N, "B")
    if split > 1:
        if batch != 1 or not trans_a or trans_b or K % split:
            raise ValueError(f"拆 K 只支持 batch = 1、trans_a、不 trans_b、K 被段数整除,收到 batch {batch}、"
                             f"trans_a {trans_a}、trans_b {trans_b}、K {K}、段数 {split}")
        parts = matmul(a, b, split, M, N, K // split, trans_a=True)   # 第 g 组 = A、B 的第 g 段行
        return column_sum(parts, split, M * N)
    c = rt.malloc(4 * batch * M * N)
    name = "matmul_half_" + "nt"[trans_a] + "nt"[trans_b]
    # 每组 128 个线程(4 个 SIMD-group):少发不报错,静默算错,见 half.metal
    _kernel("half.metal", name).launch((_blocks(N, 64), _blocks(M, 64), batch), _SIMDGROUPS_4,
                                       *(np.uint32(v) for v in (batch, M, N, K)), a, b, c)
    return c


def linear(a, b, M, N, K, bias=None, residual=None, relu=False, half_out=False):
    """C = act(A·B + bias + residual),一次 launch:A 是 M×K、B 是 K×N 的 half;bias 是 float32 [N],广播到每一行;
    residual 是 float32 [M×N];relu 时 act 是 max(·, 0)(relu 在残差之后)。bias、residual 给 None 就不加。返回
    (C, C16):C 是新的 float32 [M×N];half_out 时 C16 是同时写出的 C 的 half 副本(和 to_half(C) 逐位相同),否则 None。
    矩阵乘的结果在寄存器里加完、过完 relu 才写出(matmul2d 的 epilogue,见 half.metal),和「matmul、add_bias、加残差、
    relu、to_half」一步步做逐位相同,只是激活只写一遍、不读回来。

    对应 cuBLASLt 的 cublasLtMatmul(它算 D = alpha*(A*B) + beta*(C),C、D 可以是两块):bias 是 CUBLASLT_EPILOGUE_BIAS
    (bias 由 CUBLASLT_MATMUL_DESC_BIAS_POINTER 给),bias 加 relu 是 CUBLASLT_EPILOGUE_RELU_BIAS,残差是 beta = 1、C 传残差。
    行主序照 matmul 的换算 A、B 对调,cuBLAS 的 D 是这里 C 的转置,文档说 bias 的长度等于「D 的行数」,也就是这里的 N。
    文档没写 beta·C 和 bias、relu 的先后;C16 在 cuBLASLt 里没找到对应。"""
    _need_half(a, M * K, "A")
    _need_half(b, K * N, "B")
    if bias is not None:
        _need(bias, N, "bias")
    if residual is not None:
        _need(residual, M * N, "residual")
    c = rt.malloc(4 * M * N)
    c16 = rt.malloc(2 * M * N) if half_out else None
    name = "linear_half" + "_bias" * (bias is not None) + "_res" * (residual is not None) + "_relu" * relu + "_h16" * half_out
    args = [a, b] + [x for x in (bias, residual) if x is not None] + [c] + ([c16] if half_out else [])
    # 每组 128 个线程(4 个 SIMD-group),和 matmul 一样
    _kernel("half.metal", name).launch((_blocks(N, 64), _blocks(M, 64)), _SIMDGROUPS_4,
                                       *(np.uint32(v) for v in (M, N, K)), *args)
    return c, c16
