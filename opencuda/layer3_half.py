"""第 3 层:混合精度矩阵乘(half 输入、按 float 累加、float32 输出)要的库函数。只调第 2 层;和 layer3_blas 一样输出
由函数自己准备好再返回,全部异步。kernel 在 layer1_kernels/half.metal;float → half 用 matmul_mpp.metal 里阶梯第 7 级
也在用的 float_to_half。两个文件都按 Metal 语言 4.0 编。

和阶梯里的 mpp_half 后端(layer3_blas)不同:那个后端每次乘之前都把两个 float32 输入现转一遍 half,接口和别的后端一样。
这里把转换单拿出来,什么时候转、转好的留多久由调用方(第 4 层的 layer4_half)决定,一份 half 可以喂好几次矩阵乘。
输出照常 rt.malloc;它会复用缓存里的旧 buffer(见第 2 层的 empty_cache),所以三个函数都把输出整块写满。
"""
import numpy as np

from . import layer2_runtime as rt
from .layer3_blas import _BLOCK, _SIMDGROUPS_4, _blocks, _need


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


def matmul(a, b, batch, M, N, K, trans_a=False, trans_b=False):
    """一批矩阵乘 C[g] = op(A[g])·op(B[g]),g = 0 … batch-1。A、B 是 half(to_half 转好的),返回新的 float32
    [batch×M×N]。op(A) 是 M×K:trans_a 时 A 的每组存成 K×M,取它的转置;B 同理。各组紧挨着存,和
    layer3_transformer.bmm 一样;batch = 1 就是普通的矩阵乘。转置不搬数据,交给 matmul2d 的转置标志(见 half.metal)。

    对应 cublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, &alpha, A, Atype, lda, strideA, B, Btype, ldb,
    strideB, &beta, C, Ctype, ldc, strideC, batchCount, computeType, algo),Atype = Btype = CUDA_R_16F,
    Ctype = CUDA_R_32F,computeType = CUBLAS_COMPUTE_32F(batch = 1 时是 cublasGemmEx)。行主序的换算照
    layer3_transformer.bmm:A、B 对调,m、n 对调,lda = trans_a ? M : K,ldb = trans_b ? K : N:

        cublasGemmStridedBatchedEx(handle, opB, opA, N, M, K, &one, d_B, CUDA_R_16F, ldb, K * N, d_A, CUDA_R_16F, lda,
                                   M * K, &zero, d_C, CUDA_R_32F, N, M * N, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    """
    for buf, count, what in [(a, batch * M * K, "A"), (b, batch * K * N, "B")]:
        if buf.nbytes < 2 * count:   # half 每个元素 2 字节;_need 按 4 字节查,这里自己查
            raise ValueError(f"{what} 应该有 {count} 个 half({2 * count} 字节),这块 buffer 只有 {buf.nbytes} 字节")
    c = rt.malloc(4 * batch * M * N)
    name = "matmul_half_" + "nt"[trans_a] + "nt"[trans_b]
    # 每组 128 个线程(4 个 SIMD-group):少发不报错,静默算错,见 half.metal
    _kernel("half.metal", name).launch((_blocks(N, 64), _blocks(M, 64), batch), _SIMDGROUPS_4,
                                       *(np.uint32(v) for v in (batch, M, N, K)), a, b, c)
    return c
