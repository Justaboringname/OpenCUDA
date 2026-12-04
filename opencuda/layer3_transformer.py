"""第 3 层:小 GPT 要的库函数。和 layer3_blas.py 一样只调第 2 层:挑 kernel、算 grid、launch,
输入输出都是 DeviceBuffer 加形状,输出由函数自己 malloc 好再返回,全部异步。kernel 在
layer1_kernels/ 的 attention.metal、layernorm.metal、adamw.metal 里。

GPT 里另外几样直接用 layer3_blas 现成的:Linear 的矩阵乘、加 bias、残差的 add、ReLU、交叉熵,
以及 LayerNorm 反向里按列求和的 column_sum。
"""
import numpy as np

from .layer3_blas import _BLOCK, _blocks, _kernel, _need, _out, column_sum


def permute0213(x, n0, n1, n2, n3):
    """x 按 [n0][n1][n2][n3] 看,交换中间两维,返回新的 [n0][n2][n1][n3]。拆头、并头都用它。

    PyTorch:x.permute(0, 2, 1, 3).contiguous()(permute 只改步长、不搬数据,contiguous() 才真的搬)。
    cuBLAS 没有对应的函数。cuDNN 里最接近的是 cudnnTransformTensor:在维数相同、步长可以不同的两个
    张量描述符之间拷贝,输入的描述符按换过的轴写步长,拷出来就是换轴。它在 cuDNN 9.0 也标成了 deprecated
    (2026-12 查 cuDNN 9.28 文档)。
    """
    n = n0 * n1 * n2 * n3
    _need(x, n, "x")
    out = _out(n)
    _kernel("attention.metal", "permute0213").launch(
        _blocks(n), _BLOCK, np.uint32(n0), np.uint32(n1), np.uint32(n2), np.uint32(n3), x, out)
    return out


def bmm(a, b, batch, M, N, K, trans_a=False, trans_b=False):
    """一批矩阵乘 C[g] = op(A[g])·op(B[g]),g = 0 … batch-1,op(A) 是 M×K,op(B) 是 K×N,返回新的
    [batch×M×N]。trans_a 时 A 的每组存成 K×M,取它的转置;trans_b 同理。各组在内存里紧挨着。
    转置不生成新矩阵,只换 kernel 读数的步长。

    对应 cublasSgemmStridedBatched(handle, transa, transb, m, n, k, &alpha, A, lda, strideA,
    B, ldb, strideB, &beta, C, ldc, strideC, batchCount)。和 layer3_blas.matmul 一样,行主序要把 A、B 对调、
    m、n 对调,转置标志跟着各自的矩阵走:

        cublasSgemmStridedBatched(handle, opB, opA, N, M, K, &one, d_B, ldb, K * N, d_A, lda, M * K,
                                  &zero, d_C, N, M * N, batch);

    opA = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,lda = trans_a ? M : K(行主序存法里一行有几个数);B 同理,
    ldb = trans_b ? K : N。PyTorch:torch.bmm(a, b),转置写成 b.transpose(1, 2)。
    """
    _need(a, batch * M * K, "A")
    _need(b, batch * K * N, "B")
    c = _out(batch * M * N)
    rs_a, cs_a = (1, M) if trans_a else (K, 1)
    rs_b, cs_b = (1, K) if trans_b else (N, 1)
    _kernel("attention.metal", "bmm").launch(
        (_blocks(N, 16), _blocks(M, 16), batch), (16, 16),
        *(np.uint32(v) for v in (batch, M, N, K, rs_a, cs_a, rs_b, cs_b)), a, b, c)
    return c


def causal_softmax(x, rows, cols, scale):
    """按行算 softmax(scale·x),第 r 行只看前 r % cols + 1 个数,其余位置写 0。x 是 [组数×T×T]
    摊平成 rows = 组数·T 行、cols = T 列。返回新的 [rows×cols]。

    没有一个 cuDNN 调用直接对应:cudnnSoftmaxForward 只算 softmax,没有掩码,也不缩放输入(它的 alpha
    乘在结果上)。
    PyTorch 分步写是 (q @ k.transpose(-2, -1) * scale).masked_fill(mask, float("-inf")).softmax(-1);
    F.scaled_dot_product_attention(q, k, v, is_causal=True) 把 QKᵀ、缩放、掩码、softmax、乘 V 合成一次调用。
    本项目分开做,每一步看得见。
    """
    _need(x, rows * cols, "x")
    y = _out(rows * cols)
    _kernel("attention.metal", "causal_softmax_forward").launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols), np.float32(scale), x, y)
    return y


def causal_softmax_backward(y, dy, rows, cols, scale):
    """上面那个函数的反向:dx = scale·y·(dy - Σ y·dy),y 是前向的输出,返回新的 dx。
    对应 cudnnSoftmaxBackward,它同样拿 y 和 dy 算 dx。它的 alpha 乘在结果上,取 alpha = scale、beta = 0
    就是这里的缩放;掩码也不用另给:被遮住的格子 y 正好是 0,dx 跟着是 0,Σ y·dy 也只剩没遮住的项。"""
    _need(y, rows * cols, "y")
    _need(dy, rows * cols, "dy")
    dx = _out(rows * cols)
    _kernel("attention.metal", "causal_softmax_backward").launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols), np.float32(scale), y, dy, dx)
    return dx


def layer_norm(x, gamma, beta, rows, cols):
    """每行标准化后乘 gamma、加 beta(ε = 1e-5),返回新的 (y, mean, rstd):y 是 [rows×cols];
    mean、rstd 是 [rows],每行的均值和 1/√(方差 + ε),留给反向用。

    PyTorch:torch.native_layer_norm(x, (cols,), gamma, beta, 1e-5),它同样返回 (y, mean, rstd),
    只是 mean、rstd 的形状是 [rows, 1]。cuBLAS 没有对应;cuDNN 旧 API 的 cudnnNormalizationForwardTraining
    只有逐激活、逐通道两种模式(batch norm 的做法),也没有直接对应。
    """
    _need(x, rows * cols, "x")
    _need(gamma, cols, "gamma")
    _need(beta, cols, "beta")
    y, mean, rstd = _out(rows * cols), _out(rows), _out(rows)
    _kernel("layernorm.metal", "layernorm_forward").launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols), x, gamma, beta, y, mean, rstd)
    return y, mean, rstd


def layer_norm_backward(x, gamma, mean, rstd, dy, rows, cols):
    """上面那个函数的反向,返回新的 (dx, dgamma, dbeta)。dgamma、dbeta 要把所有行加起来:kernel 只写出
    每格的 dy·x̂,再交给 column_sum 按列加(原因见 layernorm.metal)。PyTorch:aten 算子
    native_layer_norm_backward,同样返回 (dx, dgamma, dbeta);torch 下没有这个名字(名字以 _backward 结尾的
    算子不生成 Python 绑定),要写 torch.ops.aten.native_layer_norm_backward。cuBLAS、cuDNN 旧 API 同样没有对应。"""
    for buf, count, what in [(x, rows * cols, "x"), (gamma, cols, "gamma"), (mean, rows, "mean"),
                             (rstd, rows, "rstd"), (dy, rows * cols, "dy")]:
        _need(buf, count, what)
    dx, dy_xhat = _out(rows * cols), _out(rows * cols)
    _kernel("layernorm.metal", "layernorm_backward").launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols), x, gamma, mean, rstd, dy, dx, dy_xhat)
    return dx, column_sum(dy_xhat, rows, cols), column_sum(dy, rows, cols)


def adamw_step(p, g, m, v, n, lr, beta1, beta2, eps, weight_decay, bc1, bc2):
    """AdamW 的一步,原地改参数 p 和两块状态 m、v,不返回。g 是梯度;bc1 = 1 - beta1^t、bc2 = 1 - beta2^t
    是第 t 步的偏差修正,由调用方算好。公式见 adamw.metal。

    cuBLAS、cuDNN 里没有优化器。PyTorch:torch.optim.AdamW(params, lr, betas=(beta1, beta2), eps, weight_decay)
    的 step()。
    """
    for buf, what in [(p, "p"), (g, "g"), (m, "m"), (v, "v")]:
        _need(buf, n, what)
    _kernel("adamw.metal", "adamw").launch(
        _blocks(n), _BLOCK, np.uint32(n), *(np.float32(s) for s in (lr, beta1, beta2, eps, weight_decay, bc1, bc2)),
        p, g, m, v)
