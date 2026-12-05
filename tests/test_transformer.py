"""字符级 GPT 的测试,从下往上:

1. 第 1 层:attention.metal、layernorm.metal、adamw.metal 的每个 kernel 和 numpy(float64)对拍。尺寸不整除 block,
   block 也试不是 2 的幂的;输出 buffer 带哨兵尾巴,漏了越界检查就能抓到。
2. 第 3 层:接口(转置标志、按列求和、原地更新)。
3. 第 4 层每个新运算:反向闭包收到任意的上游梯度 R,返回的输入梯度和 MLX 的 vjp(向量-雅可比积)对拍。
4. 整个 GPT:同一组随机权重,loss 和每一个参数的梯度都和 MLX 写的参照实现对拍。这是最要紧的一条。
5. AdamW 若干步和 numpy 对拍;几个参数一次 launch 的 AdamW(adamw_multi.metal,第 6 版)和每个参数一次的逐位比;
   过拟合一个小 batch;因果性;训练几十步不漏显存。
6. 存取权重:存下再读回,参数、logits、接着训练一步都逐位相同;对不上的文件要拒绝。

MLX 的参照全在 CPU 上用 float64 算(MLX 的 float64 只能在 CPU 上),所以误差基本只来自我们的 float32。
MLX 只许出现在 tests/ 里;import 不到就 skip。
"""
import gc
import math

import numpy as np
import pytest

from opencuda import layer2_runtime as rt
from opencuda import layer3_blas as blas
from opencuda import layer3_transformer as lt
from opencuda.layer4_autograd import Tensor, cross_entropy, no_grad
from opencuda.layer4_transformer import (GPT, AdamW, add, add_position, bmm, causal_softmax, layer_norm,
                                         load_gpt, merge_heads, one_hot, save_gpt, split_heads)

rng = np.random.default_rng(5)


def rand(*shape):
    return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


def blocks_for(n, block):
    return (n + block - 1) // block


SENTINEL = np.float32(-7.25)


def out_with_tail(count, tail):
    """和 test_kernels.py 的同名函数一样:输出后面多放 tail 个哨兵,kernel 写出界就会改掉它们。"""
    return rt.to_device(np.full(count + tail, SENTINEL, np.float32))


def with_tail(array, tail):
    """原地更新的 buffer(AdamW 的 p、m、v):前面是数据,后面是哨兵。"""
    return rt.to_device(np.concatenate([array.reshape(-1), np.full(tail, SENTINEL, np.float32)]))


def host_and_tail(buf, count, tail, shape=None):
    """拿回前 count 个数,同时断言尾巴没被碰过。"""
    got = rt.to_host(buf, np.float32, count + tail)
    np.testing.assert_array_equal(got[count:], SENTINEL)
    return got[:count].reshape(shape if shape is not None else count)


# ================================================================== 1. kernel 和 numpy 对拍

@pytest.mark.parametrize("dims", [(1, 1, 1, 1), (2, 7, 3, 5), (3, 64, 4, 33), (5, 1, 9, 2), (64, 64, 4, 32)])
@pytest.mark.parametrize("block", [96, 256])
def test_permute0213(dims, block):
    x = rand(*dims)
    n = x.size
    out = out_with_tail(n, block)
    rt.load_module("attention.metal").kernel("permute0213").launch(
        blocks_for(n, block), block, *(np.uint32(d) for d in dims), rt.to_device(x), out)
    want = x.transpose(0, 2, 1, 3)
    np.testing.assert_array_equal(host_and_tail(out, n, block, want.shape), want)


BMM_SHAPES = [(1, 1, 1, 1), (3, 13, 7, 9), (256, 64, 64, 32), (256, 64, 32, 64), (2, 100, 37, 129)]


@pytest.mark.parametrize("batch,M,N,K", BMM_SHAPES)
@pytest.mark.parametrize("trans_a,trans_b", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("block", [(16, 16), (12, 5)])
def test_bmm(batch, M, N, K, trans_a, trans_b, block):
    """grid 的 z 故意多发一层(batch + 1),多出来的那一层必须什么都不写。"""
    A = rand(batch, K, M) if trans_a else rand(batch, M, K)
    B = rand(batch, N, K) if trans_b else rand(batch, K, N)
    tail = (M + block[1]) * N + block[0]   # 多一组、行多 block[1]、列多 block[0] 时最远写到这里
    C = out_with_tail(batch * M * N, tail)
    rs_a, cs_a = (1, M) if trans_a else (K, 1)
    rs_b, cs_b = (1, K) if trans_b else (N, 1)
    rt.load_module("attention.metal").kernel("bmm").launch(
        (blocks_for(N, block[0]), blocks_for(M, block[1]), batch + 1), block,
        *(np.uint32(v) for v in (batch, M, N, K, rs_a, cs_a, rs_b, cs_b)), rt.to_device(A), rt.to_device(B), C)
    opA = A.transpose(0, 2, 1) if trans_a else A
    opB = B.transpose(0, 2, 1) if trans_b else B
    with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
        want = opA.astype(np.float64) @ opB.astype(np.float64)
    np.testing.assert_allclose(host_and_tail(C, batch * M * N, tail, want.shape), want,
                               rtol=1e-5, atol=1e-5 * np.sqrt(K))


def causal_reference(x, scale):
    """float64 参照:第 r 行只看前 r % cols + 1 个数,其余是 0。"""
    rows, cols = x.shape
    y = np.zeros((rows, cols))
    for r in range(rows):
        z = scale * x[r, :r % cols + 1].astype(np.float64)
        e = np.exp(z - z.max())
        y[r, :len(z)] = e / e.sum()
    return y


CAUSAL_CASES = [(1, 1, 1.0), (37, 10, 3.0), (256, 64, 50.0), (300, 129, 5.0), (5, 7, 1000.0)]


@pytest.mark.parametrize("rows,cols,spread", CAUSAL_CASES)
@pytest.mark.parametrize("block", [96, 256])
def test_causal_softmax_forward(rows, cols, spread, block):
    """spread = 1000 时输入在 ±1000 之间,不减最大值的话 exp 早就溢出了;被遮住的格子必须正好是 0。"""
    x, scale = rand(rows, cols) * np.float32(spread), np.float32(0.125)
    y = out_with_tail(rows * cols, block * cols)   # 多出来的线程每个写一整行
    rt.load_module("attention.metal").kernel("causal_softmax_forward").launch(
        blocks_for(rows, block), block, np.uint32(rows), np.uint32(cols), scale, rt.to_device(x), y)
    got = host_and_tail(y, rows * cols, block * cols, (rows, cols))
    want = causal_reference(x, float(scale))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(got[want == 0], 0.0)


@pytest.mark.parametrize("rows,cols,spread", CAUSAL_CASES)
@pytest.mark.parametrize("block", [96, 256])
def test_causal_softmax_backward(rows, cols, spread, block):
    """被遮住的格子:前向是常数 0,梯度必须正好是 0,不管上游梯度是多少。"""
    scale = np.float32(0.125)
    y = causal_reference(rand(rows, cols) * np.float32(spread), float(scale)).astype(np.float32)
    dy = rand(rows, cols)
    dx = out_with_tail(rows * cols, block * cols)
    rt.load_module("attention.metal").kernel("causal_softmax_backward").launch(
        blocks_for(rows, block), block, np.uint32(rows), np.uint32(cols), scale, rt.to_device(y), rt.to_device(dy), dx)
    y64, dy64 = y.astype(np.float64), dy.astype(np.float64)
    mask = np.arange(cols)[None, :] <= (np.arange(rows) % cols)[:, None]
    want = float(scale) * y64 * (dy64 - (y64 * dy64 * mask).sum(axis=1, keepdims=True)) * mask
    got = host_and_tail(dx, rows * cols, block * cols, (rows, cols))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(got[~mask], 0.0)


def layernorm_reference(x, gamma, beta):
    x, gamma, beta = (a.astype(np.float64) for a in (x, gamma, beta))
    mean = x.mean(axis=1)
    rstd = 1.0 / np.sqrt(((x - mean[:, None]) ** 2).mean(axis=1) + 1e-5)
    xhat = (x - mean[:, None]) * rstd[:, None]
    return gamma * xhat + beta, mean, rstd, xhat


LN_SHAPES = [(1, 1), (3, 5), (37, 10), (4096, 128), (300, 129), (5, 512)]


@pytest.mark.parametrize("rows,cols", LN_SHAPES)
@pytest.mark.parametrize("block", [96, 256])
def test_layernorm_forward(rows, cols, block):
    x, gamma, beta = rand(rows, cols) * np.float32(3), rand(cols), rand(cols)
    y, mean, rstd = out_with_tail(rows * cols, block * cols), out_with_tail(rows, block), out_with_tail(rows, block)
    rt.load_module("layernorm.metal").kernel("layernorm_forward").launch(
        blocks_for(rows, block), block, np.uint32(rows), np.uint32(cols),
        rt.to_device(x), rt.to_device(gamma), rt.to_device(beta), y, mean, rstd)
    want_y, want_mean, want_rstd, _ = layernorm_reference(x, gamma, beta)
    # cols = 1 时方差是 0,rstd = 1/√ε ≈ 316,y 就是 beta:这个边界也一起比
    np.testing.assert_allclose(host_and_tail(y, rows * cols, block * cols, (rows, cols)), want_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(host_and_tail(mean, rows, block), want_mean, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(host_and_tail(rstd, rows, block), want_rstd, rtol=1e-5)


def test_layernorm_two_pass_variance_with_large_mean():
    """每行的均值是 100、波动只有 ±1:「平方的均值减均值的平方」是 1e4 减 1e4,float32 下有效数字所剩无几。
    实测 x̂ 的最大误差:numpy 用 float32 照这个公式算约 7e-3,分两遍算的 kernel 约 6e-5。"""
    rows, cols = 64, 128
    x = rand(rows, cols) + np.float32(100)
    gamma, beta = np.ones(cols, np.float32), np.zeros(cols, np.float32)
    y, mean, rstd = rt.malloc(4 * rows * cols), rt.malloc(4 * rows), rt.malloc(4 * rows)
    rt.load_module("layernorm.metal").kernel("layernorm_forward").launch(
        blocks_for(rows, 256), 256, np.uint32(rows), np.uint32(cols),
        rt.to_device(x), rt.to_device(gamma), rt.to_device(beta), y, mean, rstd)
    want = layernorm_reference(x, gamma, beta)[0]
    assert np.abs(rt.to_host(y, np.float32, (rows, cols)) - want).max() < 5e-4
    one_pass = (x * x).mean(axis=1, dtype=np.float32) - x.mean(axis=1, dtype=np.float32) ** 2   # 一遍的公式
    naive = (x - x.mean(axis=1, keepdims=True, dtype=np.float32)) / np.sqrt(np.maximum(one_pass, 0) + 1e-5)[:, None]
    assert np.abs(naive - want).max() > 2e-3   # 反例确实更差,上面那条才有意义


@pytest.mark.parametrize("rows,cols", LN_SHAPES)
@pytest.mark.parametrize("block", [96, 256])
def test_layernorm_backward(rows, cols, block):
    x, gamma, dy = rand(rows, cols) * np.float32(3), rand(cols), rand(rows, cols)
    _, mean, rstd, xhat = layernorm_reference(x, gamma, np.zeros(cols, np.float32))
    mean32, rstd32 = mean.astype(np.float32), rstd.astype(np.float32)
    dx, dy_xhat = out_with_tail(rows * cols, block * cols), out_with_tail(rows * cols, block * cols)
    rt.load_module("layernorm.metal").kernel("layernorm_backward").launch(
        blocks_for(rows, block), block, np.uint32(rows), np.uint32(cols), rt.to_device(x), rt.to_device(gamma),
        rt.to_device(mean32), rt.to_device(rstd32), rt.to_device(dy), dx, dy_xhat)
    g = dy.astype(np.float64) * gamma
    want_dx = rstd[:, None] * (g - g.mean(axis=1, keepdims=True) - xhat * (g * xhat).mean(axis=1, keepdims=True))
    # cols = 1 时 x̂ = 0、rstd ≈ 316:dx 在数学上是 0,算出来是 316 乘一个舍入误差,所以 atol 跟着 rstd 走
    np.testing.assert_allclose(host_and_tail(dx, rows * cols, block * cols, (rows, cols)), want_dx,
                               rtol=1e-4, atol=1e-6 * rstd.max())
    np.testing.assert_allclose(host_and_tail(dy_xhat, rows * cols, block * cols, (rows, cols)), dy * xhat,
                               rtol=1e-5, atol=1e-6)


def adamw_reference(p, g, m, v, lr, beta1, beta2, eps, wd, t):
    """torch.optim.AdamW 的公式,float64:先衰减,再按偏差修正后的 m、v 走一步。"""
    p, g, m, v = (a.astype(np.float64) for a in (p, g, m, v))
    p = p * (1 - lr * wd)
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    bc1, bc2 = 1 - beta1 ** t, 1 - beta2 ** t
    return p - lr / bc1 * m / (np.sqrt(v) / np.sqrt(bc2) + eps), m, v


@pytest.mark.parametrize("n", [1, 777, 70001])
@pytest.mark.parametrize("block", [96, 256])
@pytest.mark.parametrize("first_step", [False, True])
def test_adamw_kernel(n, block, first_step):
    """first_step:第 1 步、m = v = 0、梯度只有 1e-6 量级。这时 √v̂ ≈ |g| 只比 eps = 1e-8 大两个数量级,
    eps 加在根号外(PyTorch 的写法)和加在根号里(√(v̂ + eps) ≈ 1e-4)差得很远;另一组的 v 大,看不出 eps 放在哪。"""
    p, g, m = rand(n), rand(n), rand(n) * np.float32(0.1)
    v = rng.uniform(0.0, 0.01, n).astype(np.float32)   # v 是平方的平均,不会是负数
    lr, beta1, beta2, eps, wd, t = 3e-3, 0.9, 0.999, 1e-8, 0.01, 7
    if first_step:
        g, m, v, t = g * np.float32(1e-6), np.zeros(n, np.float32), np.zeros(n, np.float32), 1
    bufs = [with_tail(a, block) for a in (p, m, v)]
    rt.load_module("adamw.metal").kernel("adamw").launch(
        blocks_for(n, block), block, np.uint32(n),
        *(np.float32(s) for s in (lr, beta1, beta2, eps, wd, 1 - beta1 ** t, 1 - beta2 ** t)),
        bufs[0], rt.to_device(g), bufs[1], bufs[2])
    for buf, want in zip(bufs, adamw_reference(p, g, m, v, lr, beta1, beta2, eps, wd, t)):
        np.testing.assert_allclose(host_and_tail(buf, n, block), want, rtol=1e-5, atol=1e-7)


# ================================================================== 2. 第 3 层的接口

def test_layer3_bmm_flags_and_layer_norm_backward():
    """bmm 的转置标志换成正确的步长;layer_norm_backward 用 column_sum 把 dγ、dβ 按列加起来。"""
    A, B = rand(4, 6, 5), rand(4, 3, 6)   # 算 Aᵀ·Bᵀ:op(A) 是 5×6,op(B) 是 6×3
    got = blas.download(lt.bmm(blas.upload(A), blas.upload(B), 4, 5, 3, 6, trans_a=True, trans_b=True),
                        np.float32, (4, 5, 3))
    np.testing.assert_allclose(got, A.transpose(0, 2, 1) @ B.transpose(0, 2, 1), rtol=1e-5, atol=1e-6)
    rows, cols = 70, 33
    x, gamma, beta, dy = rand(rows, cols), rand(cols), rand(cols), rand(rows, cols)
    y, mean, rstd = lt.layer_norm(*(blas.upload(a) for a in (x, gamma, beta)), rows, cols)
    dx, dgamma, dbeta = lt.layer_norm_backward(blas.upload(x), blas.upload(gamma), mean, rstd, blas.upload(dy),
                                               rows, cols)
    want_y, _, _, xhat = layernorm_reference(x, gamma, beta)
    np.testing.assert_allclose(blas.download(y, np.float32, (rows, cols)), want_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(blas.download(dgamma, np.float32, cols), (dy * xhat).sum(axis=0), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(blas.download(dbeta, np.float32, cols), dy.astype(np.float64).sum(axis=0),
                               rtol=1e-5, atol=1e-5)


def test_layer3_grids_cover_every_row():
    """第 3 层自己算 grid。第 1 部分的 kernel 测试由测试自己算 grid,第 4 部分的 GPT 又小到每次 launch 只有一个
    block,所以第 3 层把 grid 算少了(比如 bmm 的行方向按 N 算块数)哪条都抓不到。这里每个函数都用超过一个 block
    的尺寸(bmm 行方向 3 块、列方向 2 块,按行的 kernel 300 行),和 numpy 比。"""
    up = blas.upload

    def down(buf, *shape):
        return blas.download(buf, np.float32, shape)
    x = rand(3, 40, 5, 7)
    np.testing.assert_array_equal(down(lt.permute0213(up(x), 3, 40, 5, 7), 3, 5, 40, 7), x.transpose(0, 2, 1, 3))
    for trans_a, trans_b in [(False, False), (False, True), (True, False), (True, True)]:
        A, B = rand(2, *((7, 40) if trans_a else (40, 7))), rand(2, *((20, 7) if trans_b else (7, 20)))
        with np.errstate(all="ignore"):   # 见 test_bmm
            want = ((A.transpose(0, 2, 1) if trans_a else A).astype(np.float64)
                    @ (B.transpose(0, 2, 1) if trans_b else B).astype(np.float64))
        got = down(lt.bmm(up(A), up(B), 2, 40, 20, 7, trans_a=trans_a, trans_b=trans_b), 2, 40, 20)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    rows, cols = 300, 60   # 5 组、T = 60
    s, dy = rand(rows, cols) * np.float32(4), rand(rows, cols)
    y = lt.causal_softmax(up(s), rows, cols, 0.5)
    y64 = causal_reference(s, 0.5)
    np.testing.assert_allclose(down(y, rows, cols), y64, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(down(lt.causal_softmax_backward(y, up(dy), rows, cols, 0.5), rows, cols),
                               0.5 * y64 * (dy - (y64 * dy).sum(axis=1, keepdims=True)), rtol=1e-4, atol=1e-7)
    x, gamma, beta = rand(rows, 33) * np.float32(3), rand(33), rand(33)
    out, mean, rstd = lt.layer_norm(up(x), up(gamma), up(beta), rows, 33)
    want_y, _, want_rstd, xhat = layernorm_reference(x, gamma, beta)
    np.testing.assert_allclose(down(out, rows, 33), want_y, rtol=1e-5, atol=1e-5)
    dy = rand(rows, 33)
    dx = lt.layer_norm_backward(up(x), up(gamma), mean, rstd, up(dy), rows, 33)[0]
    g = dy.astype(np.float64) * gamma
    want_dx = want_rstd[:, None] * (g - g.mean(axis=1, keepdims=True) - xhat * (g * xhat).mean(axis=1, keepdims=True))
    np.testing.assert_allclose(down(dx, rows, 33), want_dx, rtol=1e-4, atol=1e-5)
    p, grad, zeros = rand(1000), rand(1000), np.zeros(1000, np.float32)
    bufs = [up(a) for a in (p, zeros, zeros)]
    lt.adamw_step(bufs[0], up(grad), bufs[1], bufs[2], 1000, 1e-2, 0.9, 0.999, 1e-8, 0.1, 1 - 0.9, 1 - 0.999)
    for buf, want in zip(bufs, adamw_reference(p, grad, zeros, zeros, 1e-2, 0.9, 0.999, 1e-8, 0.1, 1)):
        np.testing.assert_allclose(down(buf, 1000), want, rtol=1e-5, atol=1e-7)


def test_layer3_checks_buffer_sizes():
    a = blas.upload(rand(2, 3, 4))
    with pytest.raises(ValueError, match="B 应该有 32 个元素"):
        lt.bmm(a, a, 2, 3, 4, 4)
    with pytest.raises(ValueError, match="gamma"):
        lt.layer_norm(a, blas.upload(rand(3)), blas.upload(rand(4)), 6, 4)


# ================================================================== 3. 第 4 层的每个新运算和 MLX 的 vjp 对拍

def scaled_error(got, want):
    """max|got - want| / max|want|。梯度里常有接近 0 的元素,逐个元素的相对误差没意义,所以相对整块的量级比。"""
    scale = np.abs(want).max()
    return float(np.abs(got - want).max() / (scale if scale > 0 else 1.0))


def ours_vjp(op, inputs, cotangent):
    """我们的运算:前向的输出,以及反向闭包收到上游梯度 cotangent 时给每个输入的梯度。直接调闭包,
    这样上游梯度可以是任意的,不必先凑出一个标量 loss。"""
    ts = [Tensor.from_numpy(a, requires_grad=True) for a in inputs]
    out = op(*ts)
    grads = out._backward(blas.upload(cotangent))
    return out.numpy(), [blas.download(g, np.float32, t.shape) for g, t in zip(grads, ts)]


def mlx_vjp(fun, inputs, cotangent):
    """同一个运算用 MLX 的标准写法表达,在 CPU 上用 float64 求 vjp。"""
    mx = pytest.importorskip("mlx.core")
    with mx.stream(mx.cpu):
        primals = [mx.array(a, dtype=mx.float64) for a in inputs]
        outs, vjps = mx.vjp(lambda *xs: fun(mx, *xs), primals, [mx.array(cotangent, dtype=mx.float64)])
        return np.array(outs[0]), [np.array(g) for g in vjps]


def mlx_layer_norm(mx, x, gamma, beta):
    mean = mx.mean(x, axis=-1, keepdims=True)
    var = mx.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / mx.sqrt(var + 1e-5) * gamma + beta


def mlx_causal_softmax(mx, x, scale):
    T = x.shape[-1]
    mask = mx.triu(mx.ones((T, T)), k=1) > 0   # 对角线以上:不许看
    return mx.softmax(mx.where(mask, -mx.inf, x * scale), axis=-1)


B_, T_, H_, D_ = 2, 5, 3, 4   # 运算测试用的小形状:batch、序列长、头数、每头宽度
OP_CASES = {
    "add": (add, lambda mx, a, b: a + b, [(6, 7), (6, 7)], 1.0),
    "add_position": (lambda x, t: add_position(x, t, B_), lambda mx, x, t: x + mx.tile(t, (B_, 1)),
                     [(B_ * T_, 6), (T_, 6)], 1.0),
    "layer_norm": (layer_norm, mlx_layer_norm, [(37, 16), (16,), (16,)], 3.0),
    "split_heads": (lambda x: split_heads(x, B_, H_),
                    lambda mx, x: x.reshape(B_, T_, H_, D_).transpose(0, 2, 1, 3).reshape(B_ * H_, T_, D_),
                    [(B_ * T_, H_ * D_)], 1.0),
    "merge_heads": (lambda x: merge_heads(x, B_),
                    lambda mx, x: x.reshape(B_, H_, T_, D_).transpose(0, 2, 1, 3).reshape(B_ * T_, H_ * D_),
                    [(B_ * H_, T_, D_)], 1.0),
    "bmm": (bmm, lambda mx, a, b: a @ b, [(3, 5, 4), (3, 4, 6)], 1.0),
    "bmm_transpose_b": (lambda a, b: bmm(a, b, transpose_b=True), lambda mx, a, b: a @ mx.swapaxes(b, 1, 2),
                        [(3, 5, 4), (3, 6, 4)], 1.0),
    "causal_softmax": (lambda x: causal_softmax(x, 0.5), lambda mx, x: mlx_causal_softmax(mx, x, 0.5),
                       [(6, 7, 7)], 4.0),
}


@pytest.mark.parametrize("name", list(OP_CASES))
def test_op_vjp_matches_mlx(name):
    """每个新运算:前向输出和 MLX 比;反向闭包收到随机的上游梯度 R,给出的输入梯度和 MLX 的 vjp 比。
    容差的依据:float32 的舍入单位是 6e-8,这些运算每个输出只经过几十次运算;实测最大的是 layer_norm 的 dγ,
    5e-7(2026-12-03,M5 Max),容差取 1e-5。"""
    ours, theirs, shapes, spread = OP_CASES[name]
    inputs = [rand(*s) * np.float32(spread) for s in shapes]
    out_shape = ours(*(Tensor.from_numpy(a) for a in inputs)).shape
    cotangent = rand(*out_shape)
    got_out, got_grads = ours_vjp(ours, inputs, cotangent)
    want_out, want_grads = mlx_vjp(theirs, inputs, cotangent)
    errors = [scaled_error(got_out, want_out)] + [scaled_error(g, w) for g, w in zip(got_grads, want_grads)]
    assert max(errors) < 1e-5, errors


# ================================================================== 4. 整个 GPT 和 MLX 对拍

def randomize(model, seed):
    """所有参数换成随机数,包括 LayerNorm 的 γ、β 和所有 bias:默认初始化(γ = 1、β = 0、bias 很小)
    会把广播方向错、dγ 算错这类 bug 盖住。"""
    r = np.random.default_rng(seed)
    gammas = {id(ln.gamma) for b in model.blocks for ln in (b.ln1, b.ln2)} | {id(model.ln_f.gamma)}
    for p in model.parameters():
        value = r.uniform(-0.5, 0.5, p.shape) + (1.0 if id(p) in gammas else 0.0)
        p.buf = blas.upload(value.astype(np.float32))


def mlx_gpt_logits(mx, params, idx, heads, layers):
    """参照实现:照教科书的写法,嵌入用查表,掩码用 -inf 加 softmax,LayerNorm 用均值、方差,
    梯度交给 MLX 的自动求导。不照抄 opencuda 的分解(one-hot 乘表、步长转置、手推的反向)。
    params 的顺序和 GPT.parameters() 一样。"""
    batch, T = idx.shape
    it = iter(params)
    tokens, positions = next(it), next(it)
    x = tokens[idx] + positions[:T]                                   # (B, T, C)
    C = x.shape[-1]
    D = C // heads
    for _ in range(layers):
        g1, b1, Wq, bq, Wk, bk, Wv, bv, Wo, bo, g2, b2, W1, c1, W2, c2 = (next(it) for _ in range(16))
        h = mlx_layer_norm(mx, x, g1, b1)
        q, k, v = ((h @ W + b).reshape(batch, T, heads, D).transpose(0, 2, 1, 3)
                   for W, b in ((Wq, bq), (Wk, bk), (Wv, bv)))
        att = mlx_causal_softmax(mx, q @ k.transpose(0, 1, 3, 2), 1.0 / math.sqrt(D))
        y = (att @ v).transpose(0, 2, 1, 3).reshape(batch, T, C)
        x = x + y @ Wo + bo
        x = x + mx.maximum(mlx_layer_norm(mx, x, g2, b2) @ W1 + c1, 0.0) @ W2 + c2
    gf, bf, Wh, bh = it
    return (mlx_layer_norm(mx, x, gf, bf) @ Wh + bh).reshape(batch * T, -1)


def mlx_gpt_loss(mx, params, idx, targets, heads, layers):
    logits = mlx_gpt_logits(mx, params, idx, heads, layers)
    picked = mx.take_along_axis(logits, targets.reshape(-1, 1), axis=1)[:, 0]
    return mx.mean(mx.logsumexp(logits, axis=1) - picked)


GPT_SMALL = dict(vocab=11, context=8, width=16, heads=2, layers=2)   # vocab 不是 2 的幂,每头宽 8


def test_gpt_loss_and_every_gradient_match_mlx():
    """同一组随机权重、同一个 batch:loss 和每一个参数的梯度都和 MLX(float64)比。

    key 那个 Linear 的 bias 单独看:它的梯度在数学上恒为 0。k_j 加上同一个 b,第 i 行的每个分数 q_i·k_j
    都加上同一个 q_i·b,而 softmax 对整行加同一个数不变。MLX 算出来是 1e-17 量级,我们是 float32 的舍入噪声
    (实测 1e-8 量级),相对误差没有意义,所以只要求两边都接近 0。
    其余参数的 max|差| / max|参照|,实测最大 1e-6(2026-12-03,M5 Max),容差取 1e-5。"""
    mx = pytest.importorskip("mlx.core")
    model = GPT(**GPT_SMALL, seed=3)
    randomize(model, seed=4)
    idx = rng.integers(0, GPT_SMALL["vocab"], (3, GPT_SMALL["context"]))
    targets = rng.integers(0, GPT_SMALL["vocab"], (3, GPT_SMALL["context"]))
    loss = cross_entropy(model(idx), Tensor.from_numpy(targets.reshape(-1).astype(np.uint32)))
    loss.backward()
    params = model.parameters()
    with mx.stream(mx.cpu):
        want_loss, want_grads = mx.value_and_grad(
            lambda ps: mlx_gpt_loss(mx, ps, mx.array(idx), mx.array(targets), GPT_SMALL["heads"], GPT_SMALL["layers"]))(
            [mx.array(p.numpy(), dtype=mx.float64) for p in params])
    assert loss.item() == pytest.approx(want_loss.item(), rel=1e-6)
    assert len(params) == len(want_grads) == 2 + 16 * GPT_SMALL["layers"] + 4
    key_biases = {id(b.key.bias) for b in model.blocks}
    errors = []
    for p, want in zip(params, want_grads):
        got, want = p.grad.numpy(), np.array(want)
        assert got.shape == want.shape == p.shape
        if id(p) in key_biases:
            assert np.abs(want).max() < 1e-12 and np.abs(got).max() < 1e-6
        else:
            errors.append(scaled_error(got, want))
    assert max(errors) < 1e-5, errors


def test_gpt_forward_with_short_context_matches_mlx():
    """生成时序列比 context 短:位置表只用前 T 行,因果掩码按 T 算。只比前向(no_grad)。"""
    mx = pytest.importorskip("mlx.core")
    model = GPT(**GPT_SMALL, seed=5)
    randomize(model, seed=6)
    idx = rng.integers(0, GPT_SMALL["vocab"], (2, 5))
    with no_grad():
        got = model(idx).numpy()
    with mx.stream(mx.cpu):
        want = mlx_gpt_logits(mx, [mx.array(p.numpy(), dtype=mx.float64) for p in model.parameters()],
                              mx.array(idx), GPT_SMALL["heads"], GPT_SMALL["layers"])
    assert scaled_error(got, np.array(want)) < 1e-5
    with pytest.raises(ValueError, match="no_grad"):   # 要梯度时不许短于位置表
        model(idx)


def test_gpt_is_causal_and_sequences_are_independent():
    """改第 0 个序列第 5 个位置的字符:第 0 个序列前 5 个位置的 logits 逐位不变,第 1 个序列整个不变,
    第 0 个序列第 5 个位置起的 logits 变了。"""
    model = GPT(**GPT_SMALL, seed=7)
    randomize(model, seed=8)
    idx = rng.integers(0, GPT_SMALL["vocab"], (2, GPT_SMALL["context"]))
    changed = idx.copy()
    changed[0, 5] = (idx[0, 5] + 1) % GPT_SMALL["vocab"]
    T = GPT_SMALL["context"]
    with no_grad():
        before, after = model(idx).numpy(), model(changed).numpy()
    np.testing.assert_array_equal(after[:5], before[:5])
    np.testing.assert_array_equal(after[T:], before[T:])
    assert np.all(np.abs(after[5:T] - before[5:T]).max(axis=1) > 0)


# ================================================================== 5. AdamW、过拟合、内存

def test_adamw_matches_numpy_over_steps():
    """几步 AdamW 和 numpy(float64)照 torch.optim.AdamW 的公式算的比。第二个参数第 3 步没拿到梯度:
    它不更新,也不加步数(PyTorch 每个参数各记各的 step)。每步之后 .grad 被设成 None。"""
    shapes = [(7, 5), (13,)]
    params = [Tensor.from_numpy(rand(*s), requires_grad=True) for s in shapes]
    lr, betas, eps, wd = 1e-2, (0.9, 0.95), 1e-8, 0.1
    opt = AdamW(params, lr=lr, betas=betas, eps=eps, weight_decay=wd)
    ref = [[p.numpy(), np.zeros(s), np.zeros(s), 0] for p, s in zip(params, shapes)]
    for step in range(6):
        for i, p in enumerate(params):
            if i == 1 and step == 2:
                continue
            g = rand(*shapes[i])
            p.grad = Tensor.from_numpy(g)
            ref[i][3] += 1
            ref[i][:3] = adamw_reference(*ref[i][:3][:1], g, *ref[i][1:3], lr, *betas, eps, wd, ref[i][3])
        opt.step()
        assert all(p.grad is None for p in params)
    assert opt.steps == [6, 5]
    for p, (want, _, _, _) in zip(params, ref):
        np.testing.assert_allclose(p.numpy(), want, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- 第 6 版:AdamW 几个参数一次 launch(adamw_multi.metal)

ADAMW_ARGS = (3e-3, 0.9, 0.999, 1e-8, 0.01)


def adamw_meta(sizes, steps, lr, beta1, beta2, eps, wd):
    """adamw_multi 的结构体(start[8]、bc1[7]、bc2[7]、lr、β1、β2、eps、weight_decay),照 layer3_transformer.adamw_multi_step 排。"""
    meta = np.zeros(27, np.uint32)
    f = meta.view(np.float32)
    meta[:8] = np.concatenate([np.cumsum([0] + list(sizes)), np.full(7 - len(sizes), sum(sizes))])
    for j, t in enumerate(steps):
        f[8 + j], f[15 + j] = 1.0 - beta1 ** t, 1.0 - beta2 ** t
    f[22:27] = lr, beta1, beta2, eps, wd
    return meta


@pytest.mark.parametrize("sizes", [[1], [777], [70001, 1, 300], [255, 256, 257, 1, 13, 4096, 2], [3, 3, 3, 3, 3, 3, 3]])
@pytest.mark.parametrize("first_step", [False, True])
def test_adamw_multi_kernel_matches_adamw(sizes, first_step):
    """adamw_multi 一次更新几个参数(每个参数自己的步数 t,所以 bc1、bc2 各不相同),和每个参数各发一次 adamw 逐位相同。参数大小
    有 1、不整除 256 的,组的边界落在 threadgroup 中间;grid 多发一个 block;p、m、v 带哨兵尾巴;不满 7 个参数时,空着的槽位绑
    另外几块哨兵 buffer,一个字节都不许碰。first_step 时 m = v = 0、梯度很小(eps 的位置要对)。"""
    r = np.random.default_rng(sum(sizes) + first_step)
    lr, beta1, beta2, eps, wd = ADAMW_ARGS
    steps = [1 if first_step else 3 + 2 * j for j in range(len(sizes))]
    host = []
    for n in sizes:
        p, g = r.uniform(-1, 1, n).astype(np.float32), r.uniform(-1, 1, n).astype(np.float32)
        m, v = (r.uniform(-0.1, 0.1, n).astype(np.float32), r.uniform(0, 0.01, n).astype(np.float32))
        if first_step:
            g, m, v = g * np.float32(1e-6), np.zeros(n, np.float32), np.zeros(n, np.float32)
        host.append((p, g, m, v))
    tail = 300
    bufs = [(with_tail(p, tail), rt.to_device(g), with_tail(m, tail), with_tail(v, tail)) for p, g, m, v in host]
    spare = [(with_tail(np.zeros(1, np.float32), tail), with_tail(np.zeros(1, np.float32), tail),
              with_tail(np.zeros(1, np.float32), tail), with_tail(np.zeros(1, np.float32), tail)) for _ in range(7 - len(sizes))]
    rt.load_module("adamw_multi.metal").kernel("adamw_multi").launch(
        blocks_for(sum(sizes), 256) + 1, 256, adamw_meta(sizes, steps, *ADAMW_ARGS), *(b for quad in bufs + spare for b in quad))
    single = rt.load_module("adamw.metal").kernel("adamw")
    for (p, g, m, v), (bp, _, bm, bv), n, t in zip(host, bufs, sizes, steps):
        ref = [rt.to_device(a) for a in (p, g, m, v)]
        single.launch(blocks_for(n, 256), 256, np.uint32(n), *(np.float32(x) for x in (lr, beta1, beta2, eps, wd)),
                      np.float32(1.0 - beta1 ** t), np.float32(1.0 - beta2 ** t), ref[0], ref[1], ref[2], ref[3])
        for got, want in zip((bp, bm, bv), (ref[0], ref[2], ref[3])):
            np.testing.assert_array_equal(host_and_tail(got, n, tail).view(np.uint32), rt.to_host(want, np.float32, n).view(np.uint32))
    for quad in spare:
        for buf in (quad[0], quad[2], quad[3]):
            np.testing.assert_array_equal(host_and_tail(buf, 1, tail), 0.0)


def test_layer3_adamw_multi_step_checks():
    """adamw_multi_step 一次收 1 到 7 个参数,每块 buffer 的大小都查。"""
    a, b = blas.upload(rand(10)), blas.upload(rand(9))
    item = (a, a, a, a, 10, 0.1, 0.001)
    with pytest.raises(ValueError, match="1 到 7"):
        lt.adamw_multi_step([], *ADAMW_ARGS)
    with pytest.raises(ValueError, match="1 到 7"):
        lt.adamw_multi_step([item] * 8, *ADAMW_ARGS)
    with pytest.raises(ValueError, match="第 1 个参数的 m"):
        lt.adamw_multi_step([item, (a, a, b, a, 10, 0.1, 0.001)], *ADAMW_ARGS)


def adamw_run(fused, params_spec, wd, monkeypatch, launches):
    """按 params_spec 建参数、训练 6 步(lr 每步变;某些参数某几步没有梯度),返回 (参数和状态的主机数组, 步数, 每步发的 kernel 名)。"""
    from opencuda import layer4_transformer as tr
    monkeypatch.setattr(tr, "FUSE_ADAMW", fused)
    r = np.random.default_rng(3)
    tensors = {}
    params = []
    for key, shape in params_spec:
        if key not in tensors:
            if isinstance(shape, str):   # 和别的参数共用同一块 buffer(两个 Tensor)
                other = tensors[shape]
                tensors[key] = Tensor(other.buf, other.shape, requires_grad=True)
            else:
                tensors[key] = Tensor.from_numpy(r.uniform(-1, 1, shape).astype(np.float32), requires_grad=True)
        params.append(tensors[key])
    opt = AdamW(params, lr=1e-2, betas=(0.9, 0.95), weight_decay=wd)
    names = []
    for step in range(6):
        opt.lr = 1e-2 * (1 + 0.25 * step)
        for i, (key, _) in enumerate(params_spec):
            if (i + step) % 5 == 4:   # 这一步没梯度:不更新、不加步数
                continue
            p = tensors[key]
            p.grad = Tensor.from_numpy(r.uniform(-1, 1, p.shape).astype(np.float32))
        launches.clear()
        opt.step()
        names.append([n for n, _ in launches])
        assert all(t.grad is None for t in tensors.values())
    out = [t.numpy() for t in tensors.values()]
    out += [blas.download(x, np.float32, x.nbytes // 4) for m, v in opt.state for x in (m, v)]
    return out, list(opt.steps), names


@pytest.fixture
def launches(monkeypatch):
    seen = []
    real = rt.Kernel.launch

    def spy(kernel, grid, block, *args):
        seen.append((kernel.name, grid))
        return real(kernel, grid, block, *args)
    monkeypatch.setattr(rt.Kernel, "launch", spy)
    return seen


SPECS = {
    "eleven": [(f"p{i}", s) for i, s in enumerate([(7, 5), (13,), (1,), (300, 257), (1,), (70001,), (3, 3), (513,), (2, 129),
                                                   (4096,), (17,)])],
    "same_tensor_twice": [("a", (5, 3)), ("b", (7,)), ("a", (5, 3)), ("c", (300,))],
    "shared_buffer": [("a", (40,)), ("b", (9,)), ("a2", "a"), ("c", (3,))],
}


@pytest.mark.parametrize("spec", list(SPECS))
@pytest.mark.parametrize("wd", [0.1, 0.0])
def test_adamw_fused_step_matches_unfused(spec, wd, monkeypatch, launches):
    """AdamW.step() 几个参数一次 launch(FUSE_ADAMW)和每个参数一次:6 步之后参数、m、v、步数逐位相同。11 个参数(分两组,7 + 4);
    每个参数各有几步没梯度(步数不同,同一次 launch 里 bc1、bc2 各不相同);lr 每步变;weight_decay 是 0 和不是 0;同一个 Tensor 在
    参数表里出现两次(和以前一样只按第一次的状态更新一次);两个 Tensor 共用同一块 buffer(不能进同一次 launch,分两次,先后照旧)。"""
    a = adamw_run(False, SPECS[spec], wd, monkeypatch, launches)
    b = adamw_run(True, SPECS[spec], wd, monkeypatch, launches)
    assert a[1] == b[1]
    for x, y in zip(a[0], b[0]):
        np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))
    for unfused, fused in zip(a[2], b[2]):
        assert set(unfused) <= {"adamw"} and set(fused) <= {"adamw_multi"}
        updated = len(unfused)
        if spec == "eleven":
            assert len(fused) == -(-updated // 7)
        if spec == "shared_buffer" and updated:
            assert len(fused) >= 1
    if spec == "shared_buffer":   # a 和 a2 都拿到梯度的那几步,分成了两次 launch
        assert any(len(f) == 2 for f in b[2])


def test_overfits_one_small_batch():
    """两条随机序列反复训练:模型应该把它们背下来,loss 接近 0。两条序列第一个字符不同,
    否则同一个开头后面跟两个不同的字符,loss 降不到 0。"""
    vocab, T = 7, 16
    data = rng.integers(0, vocab, (2, T + 1))
    data[1, 0] = (data[0, 0] + 1) % vocab
    targets = Tensor.from_numpy(data[:, 1:].reshape(-1).astype(np.uint32))
    model = GPT(vocab, T, width=32, heads=4, layers=2, seed=0)
    opt = AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    losses = []
    for _ in range(150):
        loss = cross_entropy(model(data[:, :-1]), targets)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[0] > 1.0 and losses[-1] < 0.02   # 实测从 2 左右降到 3e-4 左右


def test_gpt_training_does_not_leak():
    """和 test_autograd 的同名测试一样:关掉循环 GC,训练几十步,显存和活着的 DeviceBuffer 个数都不涨。
    反向闭包里捕获的是 buffer(softmax 的输出、LayerNorm 的均值和 rstd),不是结果 Tensor。要是哪个闭包捕获了
    自己的结果,结果 → 闭包 → 结果就成了环;backward() 走过节点时会拆掉闭包,环也跟着拆开,所以光训练抓不到。
    每步再建一张图、不 backward 就扔掉(忘了 no_grad 的评估就是这样),环才会留下来。"""
    model = GPT(**GPT_SMALL, seed=0)
    opt = AdamW(model.parameters(), lr=1e-3)
    idx = rng.integers(0, GPT_SMALL["vocab"], (4, GPT_SMALL["context"]))
    targets = Tensor.from_numpy(rng.integers(0, GPT_SMALL["vocab"], 4 * GPT_SMALL["context"]).astype(np.uint32))

    def step():
        cross_entropy(model(idx), targets).backward()
        opt.step()
        cross_entropy(model(idx), targets)   # 建了图、不 backward

    def live_buffers():
        return sum(isinstance(o, rt.DeviceBuffer) for o in gc.get_objects())
    gc.collect()
    gc.disable()
    try:
        for _ in range(5):
            step()
        rt.synchronize()
        rt.empty_cache()   # 缓存里没人用的 buffer 不算泄漏;量之前先清掉,量的就只是活着的
        before, buffers_before = rt.memory_allocated(), live_buffers()
        for _ in range(50):
            step()
        rt.synchronize()
        rt.empty_cache()
        after, buffers_after = rt.memory_allocated(), live_buffers()
    finally:
        gc.enable()
    assert after - before < (1 << 20), f"50 步之后多占了 {(after - before) / 2**20:.1f} MB"
    assert buffers_after == buffers_before, f"50 步之后多了 {buffers_after - buffers_before} 个 DeviceBuffer"


def test_ops_check_shapes():
    x = Tensor.from_numpy(rand(6, 4))
    with pytest.raises(ValueError, match="形状要相同"):
        add(x, Tensor.from_numpy(rand(4, 6)))
    with pytest.raises(ValueError, match="拆不成"):
        split_heads(x, 4, 2)
    with pytest.raises(ValueError, match="整数倍"):
        merge_heads(Tensor.from_numpy(rand(5, 3, 2)), 2)
    with pytest.raises(ValueError, match="对不上"):
        bmm(Tensor.from_numpy(rand(2, 3, 4)), Tensor.from_numpy(rand(2, 3, 4)))
    with pytest.raises(TypeError, match="float32"):
        layer_norm(Tensor.from_numpy(np.zeros((2, 3), np.uint32)), Tensor.from_numpy(rand(3)), Tensor.from_numpy(rand(3)))
    np.testing.assert_array_equal(one_hot([2, 0], 3).numpy(), [[0, 0, 1], [1, 0, 0]])
    with pytest.raises(ValueError, match="编号"):   # -1 在 numpy 里是最后一列,不能悄悄放过
        one_hot([2, -1], 3)


# ---------------------------------------------------------------- 存取权重

def small_gpt_and_chars():
    chars = sorted("\n abcdé中\x00")   # 换行、非 ASCII、汉字、NUL 都要原样存回来
    return GPT(len(chars), 8, width=16, heads=2, layers=2, seed=4), chars


def test_save_and_load_gpt_round_trip(tmp_path):
    model, chars = small_gpt_and_chars()
    opt = AdamW(model.parameters(), lr=1e-2)
    idx = rng.integers(0, len(chars), (3, 8))
    labels = Tensor.from_numpy(rng.integers(0, len(chars), 24).astype(np.uint32))
    for _ in range(3):   # 先走几步,存下来的就不是初始化的值
        cross_entropy(model(idx), labels).backward()
        opt.step()
    path = tmp_path / "weights"   # 不带 .npz:文件名要原样用,不许被悄悄补后缀
    save_gpt(model, chars, path)
    assert path.exists() and not (tmp_path / "weights.npz").exists()
    loaded, loaded_chars = load_gpt(path)
    assert loaded_chars == chars and loaded.config == model.config == (len(chars), 8, 16, 2, 2)
    assert len(loaded.parameters()) == len(model.parameters())
    for a, b in zip(model.parameters(), loaded.parameters()):
        assert b.requires_grad and b.shape == a.shape
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    with no_grad():   # 同样的输入,logits 逐位相同;短于 context 的输入也一样
        for x in (idx, idx[:, :5]):
            np.testing.assert_array_equal(model(x).numpy(), loaded(x).numpy())
    # 读回来的模型能接着训练:两边各用一个新的 AdamW 走一步,参数仍然逐位相同
    for m in (model, loaded):
        fresh = AdamW(m.parameters(), lr=1e-2)
        cross_entropy(m(idx), labels).backward()
        fresh.step()
    for a, b in zip(model.parameters(), loaded.parameters()):
        np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_load_gpt_rejects_files_that_do_not_fit(tmp_path):
    model, chars = small_gpt_and_chars()
    good = tmp_path / "good.npz"
    save_gpt(model, chars, good)
    with np.load(good) as f:
        arrays = {name: f[name] for name in f.files}

    def rewritten(**changes):
        path = tmp_path / "bad.npz"
        kept = {k: v for k, v in {**arrays, **changes}.items() if v is not None}
        with open(path, "wb") as f:
            np.savez(f, **kept)
        return path
    with pytest.raises(ValueError, match="第 3 个参数"):   # 形状不对
        load_gpt(rewritten(p3=arrays["p3"][:-1]))
    with pytest.raises(ValueError, match="第 0 个参数"):   # 类型不对
        load_gpt(rewritten(p0=arrays["p0"].astype(np.float64)))
    with pytest.raises(ValueError, match="不是这个形状的 GPT"):   # 少一个参数
        load_gpt(rewritten(p5=None))
    with pytest.raises(ValueError, match="不是这个形状的 GPT"):   # 多一个数组
        load_gpt(rewritten(extra=np.zeros(1, np.float32)))
    with pytest.raises(ValueError, match="不是这个形状的 GPT"):   # 字符表和 vocab 对不上
        load_gpt(rewritten(chars=arrays["chars"][:-1]))
    with pytest.raises(ValueError, match="字符表有"):
        save_gpt(model, chars[:-1], tmp_path / "never.npz")
    assert not (tmp_path / "never.npz").exists()
    load_gpt(rewritten())   # 原样重写的文件读得回来,说明上面拒绝的原因是改动,不是重写这一步


def test_load_gpt_frees_the_buffers_it_replaces(tmp_path):
    """load_gpt 先按随机初始化建模型,再把每个参数的 buffer 换成文件里的。换下来的那些要回收:
    读完之后正好每个参数一块 buffer,删掉模型就一块不剩。关掉循环 GC,只靠引用计数。"""
    model, chars = small_gpt_and_chars()
    path = tmp_path / "w.npz"
    save_gpt(model, chars, path)

    def live_buffers():
        return sum(isinstance(o, rt.DeviceBuffer) for o in gc.get_objects())
    gc.collect()
    gc.disable()
    try:
        before = live_buffers()
        loaded, _ = load_gpt(path)
        assert live_buffers() - before == len(loaded.parameters())
        del loaded
        assert live_buffers() == before
    finally:
        gc.enable()
