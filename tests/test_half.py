"""混合精度(half.metal、layer3_half.py、layer4_half.py)的测试,从下往上:

1. 第 1 层:matmul_half_nn / nt / tn / tt 和 scale 两种 kernel 和 numpy(float64)对拍。形状含不整除 64 的边、
   K = 1 到 5000(不是 8、16 的倍数的也有)、M = 1、N = 1、batch > 1(各组起点不对齐的也有);grid 第三维多发一组;
   C 先整块填哨兵值,后面再带哨兵尾巴;连着发、中间不同步。
2. 第 3 层:接口、grid 覆盖、尺寸检查、正好 128 个线程。
3. 第 4 层:开关;运算的 vjp 和「在同样的地方舍入成 half」的 numpy 参照比;half 副本的缓存;梯度缩放;
   整个小 GPT 的 loss 和每个参数的梯度和 MLX(float64)比;训练可复现、第 2 层的缓存开不开逐位相同;不漏显存。

half 输入的矩阵乘误差照 test_matmul_ladder.py 开头的两步推导:输入的舍入让参照也做一遍(numpy 的 astype(np.float16)
和 GPU 的 float_to_half 逐位相同),剩下的只有 K 项 float 累加,|C - Ah·Bh| ≤ γ_K·(|Ah|·|Bh|),γ_K = K·u/(1 - K·u),u = 2⁻²⁴。
"""
import gc
import math
import sys

import numpy as np
import pytest

from opencuda import layer2_runtime as rt
from opencuda import layer3_blas as blas
from opencuda import layer3_half as lh
from opencuda import layer4_half as half
from opencuda.layer4_autograd import Tensor, add_bias, cross_entropy, matmul
from opencuda.layer4_transformer import GPT, AdamW, bmm
from test_kernels import SENTINEL, assert_tail_untouched, blocks_for, out_with_tail
from test_transformer import GPT_SMALL, mlx_causal_softmax, mlx_layer_norm, randomize, scaled_error

rng = np.random.default_rng(11)
COMBOS = [(False, False), (False, True), (True, False), (True, True)]


def rand(*shape):
    return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


def gamma(K):
    return K * 2.0 ** -24 / (1 - K * 2.0 ** -24)


def ref64(a, b):
    with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
        return a.astype(np.float64) @ b.astype(np.float64)


def check_half_product(got, Ah, Bh):
    """got 是 GPU 用 half 的 Ah、Bh 算出的 float32 乘积(可以带批量维),按文件开头的 γ_K 界比。"""
    K = Ah.shape[-1]
    err = np.abs(got - ref64(Ah, Bh))
    bound = gamma(K) * ref64(np.abs(Ah), np.abs(Bh))
    assert np.all(err <= bound), f"误差超出 γ_K 界,最多超出 {np.max(err - bound):.3e}"


def op(X, trans):
    return X.transpose(0, 2, 1) if trans else X


@pytest.fixture
def half_mode():
    """开关是全局的:测试里打开,测试完一定换回去,否则后面那些要求逐位相同的 float32 测试会悄悄跑在 half 上。"""
    previous = half.set_matmul("half")
    yield
    half.set_matmul(previous)


# ================================================================== 1. kernel 和 numpy 对拍

SHAPES = [(1, 1, 1, 1), (1, 1, 77, 300), (1, 300, 1, 77), (1, 130, 131, 1), (1, 64, 64, 64), (1, 65, 63, 33),
          (1, 129, 257, 17), (1, 17, 33, 5000), (1, 300, 517, 5), (3, 13, 7, 9), (2, 100, 37, 129), (7, 1, 5, 3),
          (3, 5, 1, 7), (2, 257, 129, 65), (6, 64, 64, 64)]   # (batch, M, N, K);3×13×9 等让后面各组的起点不是 4 字节对齐


def launch_half(name, A, B, batch, M, N, K):
    """直接 launch kernel,grid 每一维都多发一块(多一个列块、一个行块、一组),多出来的必须整组什么都不做。
    C 前面 batch·M·N 个也先填哨兵(第 2 层的缓存发出去的 buffer 里是旧数据,要确认每个位置都被写过),后面的尾巴留到
    「多一组 + 行列各多一块」那么远。"""
    tail = M * N + 128 * N + 128
    c = out_with_tail(batch * M * N, tail)
    module = rt.load_module("half.metal", rt.LANGUAGE_VERSION_4_0)
    module.kernel(name).launch((blocks_for(N, 64) + 1, blocks_for(M, 64) + 1, batch + 1), 128,
                               *(np.uint32(v) for v in (batch, M, N, K)), rt.to_device(A), rt.to_device(B), c)
    return c, tail


@pytest.mark.parametrize("batch,M,N,K", SHAPES)
@pytest.mark.parametrize("trans_a,trans_b", COMBOS)
def test_matmul_half_kernel(batch, M, N, K, trans_a, trans_b):
    """转置的那个按 K×M(或 N×K)存,标志让 matmul2d 读它的转置。和不转置的同一套 γ_K 界。"""
    A = rand(batch, *((K, M) if trans_a else (M, K))).astype(np.float16)
    B = rand(batch, *((N, K) if trans_b else (K, N))).astype(np.float16)
    name = "matmul_half_" + "nt"[trans_a] + "nt"[trans_b]
    c, tail = launch_half(name, A, B, batch, M, N, K)
    assert_tail_untouched(c, batch * M * N, tail)
    check_half_product(rt.to_host(c, np.float32, (batch, M, N)), op(A, trans_a), op(B, trans_b))


@pytest.mark.parametrize("trans_a,trans_b", COMBOS)
def test_matmul_half_repeated_without_sync(trans_a, trans_b):
    """matmul2d 有静默算错、而且不是每次都出现的历史(见 matmul_mpp.metal)。同一个 kernel 连发 100 次、各写各的 C、
    中间不同步,全部对拍。开发时每种组合这样跑过 220 次(两种形状),没有出错。"""
    batch, M, N, K = 3, 65, 63, 33
    A = rand(batch, *((K, M) if trans_a else (M, K))).astype(np.float16)
    B = rand(batch, *((N, K) if trans_b else (K, N))).astype(np.float16)
    a, b = rt.to_device(A), rt.to_device(B)
    kernel = rt.load_module("half.metal", rt.LANGUAGE_VERSION_4_0).kernel("matmul_half_" + "nt"[trans_a] + "nt"[trans_b])
    outs = [out_with_tail(batch * M * N, 0) for _ in range(100)]
    for c in outs:
        kernel.launch((blocks_for(N, 64), blocks_for(M, 64), batch), 128, *(np.uint32(v) for v in (batch, M, N, K)), a, b, c)
    first = rt.to_host(outs[0], np.float32, (batch, M, N))
    check_half_product(first, op(A, trans_a), op(B, trans_b))
    for c in outs[1:]:   # 同样的输入,每次结果逐位相同
        np.testing.assert_array_equal(rt.to_host(c, np.float32, (batch, M, N)), first)


@pytest.mark.parametrize("n", [1, 1000, 70001])
@pytest.mark.parametrize("block", [96, 256])
def test_scale_kernel(n, block):
    """s 是 2 的幂时 s·x 是精确的(x 不小到 float 的非规格化区),和 numpy 逐位相同。"""
    x = rand(n) * np.float32(1e3)
    out = out_with_tail(n, block)
    rt.load_module("half.metal", rt.LANGUAGE_VERSION_4_0).kernel("scale").launch(
        blocks_for(n, block), block, np.uint32(n), np.float32(2.0 ** -14), rt.to_device(x), out)
    np.testing.assert_array_equal(rt.to_host(out, np.float32, n), x * np.float32(2.0 ** -14))
    assert_tail_untouched(out, n, block)


# ================================================================== 2. 第 3 层

def test_layer3_matmul_grids_and_flags():
    """第 3 层自己算 grid 和挑 kernel:行方向 3 块、列方向 2 块、batch 2,四种转置都和 numpy 比。"""
    batch, M, N, K = 2, 150, 70, 37
    for trans_a, trans_b in COMBOS:
        A = rand(batch, *((K, M) if trans_a else (M, K))).astype(np.float16)
        B = rand(batch, *((N, K) if trans_b else (K, N))).astype(np.float16)
        c = lh.matmul(rt.to_device(A), rt.to_device(B), batch, M, N, K, trans_a, trans_b)
        check_half_product(blas.download(c, np.float32, (batch, M, N)), op(A, trans_a), op(B, trans_b))
    x = rand(7001)
    np.testing.assert_array_equal(blas.download(lh.to_half(blas.upload(x), 7001), np.float16, 7001), x.astype(np.float16))
    np.testing.assert_array_equal(blas.download(lh.scale(blas.upload(x), 7001, 0.5), np.float32, 7001), x * np.float32(0.5))


def test_layer3_checks_sizes():
    a = rt.to_device(np.zeros(12, np.float16))
    with pytest.raises(ValueError, match="B 应该有 20 个 half"):
        lh.matmul(a, a, 1, 3, 5, 4)
    with pytest.raises(ValueError, match="x 应该有"):
        lh.to_half(a, 12)   # 12 个 half 只有 24 字节,当 float32 读要 48


def test_half_matmul_launches_exactly_128_threads(monkeypatch):
    seen = []
    real_launch = rt.Kernel.launch

    def spy(kernel, grid, block, *args):
        seen.append((kernel.name, rt._dim3(block, "block")))
        return real_launch(kernel, grid, block, *args)
    monkeypatch.setattr(rt.Kernel, "launch", spy)
    a = rt.to_device(np.zeros(70 * 90, np.float16))
    for trans_a, trans_b in COMBOS:
        lh.matmul(a, a, 1, 70, 70, 90, trans_a, trans_b)
    assert {name: block for name, block in seen} == {
        f"matmul_half_{x}{y}": (128, 1, 1) for x in "nt" for y in "nt"}


# ================================================================== 3. 第 4 层

def test_set_matmul():
    assert half.matmul_backend() == "naive"
    with pytest.raises(ValueError, match="half"):   # 报错时列出有哪些
        half.set_matmul("fp16")
    previous = half.set_matmul("mpp")
    try:
        assert previous == "naive" and half.matmul_backend() == "mpp" and half.loss_scale() == 1.0
        assert half.set_matmul("half") == "mpp" and half.loss_scale() == half.LOSS_SCALE
    finally:
        half.set_matmul("naive")


def ours_vjp(f, inputs, cotangent, requires_grad=True):
    """直接调反向闭包(不经过 backward(),所以没有缩放):前向输出和每个输入的梯度。"""
    ts = [Tensor.from_numpy(a, requires_grad=requires_grad) for a in inputs]
    out = f(*ts)
    grads = out._backward(blas.upload(cotangent))
    return out.numpy(), [None if g is None else blas.download(g, np.float32, t.shape) for g, t in zip(grads, ts)]


def h(x):
    return x.astype(np.float16)


@pytest.mark.parametrize("case", ["matmul", "bmm", "bmm_transpose_b"])
def test_op_vjp_with_half_rounding(case, half_mode):
    """前向:两个输入先舍入成 half;反向:上游梯度 R 舍入成 half,和舍入过的输入相乘。参照在同样的地方舍入,
    剩下的只有 float 累加,每个输出都按 γ_K 界比(K 是那次乘法的内积长度)。"""
    if case == "matmul":
        f, A, B = matmul, rand(70, 33), rand(33, 50)
        A3, B3, R = A[None], B[None], rand(1, 70, 50)
        tb = False
    else:
        tb = case.endswith("transpose_b")
        A, B = rand(3, 20, 9), rand(3, 13, 9) if tb else rand(3, 9, 13)
        A3, B3, R = A, B, rand(3, 20, 13)
        f = (lambda a, b: bmm(a, b, transpose_b=True)) if tb else bmm
    out, (da, db) = ours_vjp(f, [A, B], R.reshape(-1, R.shape[-1]) if case == "matmul" else R)
    check_half_product(out.reshape(R.shape), h(A3), op(h(B3), tb))
    check_half_product(da.reshape(A3.shape), h(R), op(op(h(B3), tb), True))                  # dA = R·op(B)ᵀ
    dB = db.reshape(B3.shape)
    if tb:
        check_half_product(dB, op(h(R), True), h(A3))                                          # dB = Rᵀ·A
    else:
        check_half_product(dB, op(h(A3), True), h(R))                                          # dB = Aᵀ·R


def test_half_copies_converted_once(half_mode, monkeypatch):
    """激活 x(relu 的输出,要梯度、不是叶子)的 half 副本只转一次:喂给三个矩阵乘(像 q、k、v),前向反向都用它。
    参数每次用时现转;梯度每个闭包转一次。x.buf 被整块换掉时重转。"""
    converted = []
    real = lh.to_half
    monkeypatch.setattr(lh, "to_half", lambda buf, n: converted.append(n) or real(buf, n))
    x = Tensor.from_numpy(rand(40, 16), requires_grad=True).relu()
    Ws = [Tensor.from_numpy(rand(16, 8), requires_grad=True) for _ in range(3)]
    outs = [matmul(x, W) for W in Ws]
    assert converted == [640, 128, 128, 128]                    # x 一次,三个参数各一次
    for out in outs:
        out._backward(blas.upload(rand(40, 8)))
    assert converted[4:] == [320, 128] * 3                     # 每个闭包:梯度一次、参数一次(算 dx 要);x 用缓存
    x.buf = blas.upload(rand(40, 16))
    matmul(x, Ws[0])
    assert converted[10:] == [640, 128]


def test_gradient_scaling_recovers_underflowing_gradients(half_mode, monkeypatch):
    """一个 Linear 接平均交叉熵,16384 行,W 很小,softmax 接近均匀:dlogits = (softmax - onehot)/16384,非正确类的约 7.5e-7,
    正确类的约 -6e-5,全在 half 的最小正规数 6.1e-5 以下。不缩放时它们按 6e-8 的非规格化间距舍入,而且几乎全是同一个值,
    误差同号、加不掉。
    做法:截下反向里真正送去转 half 的那块 float32 梯度 g(缩放时是 S·g,除回 S 是精确的),参照是 xᵀ·g(float64)。
    x 只取 -1、0、1,转 half 是精确的,所以误差只有两处:g 舍入成 half,和 K = 16384 项 float 累加。逐元素的界:
        |dW - xᵀg| ≤ (γ_K(1 + u_h) + u_h)·(|x|ᵀ|g|) + (1 + γ_K)·K·2⁻²⁵/S
    u_h = 2⁻¹¹ 是 half 正规区的舍入,最后一项是缩放后仍在非规格化区的元素(每个误差不超过 2⁻²⁵,除回 S)。
    缩放(S = 2¹⁴)时必须在界内;不缩放时同一个界一大半的元素都超出。两次截下的 g 逐位相同(缩放只是乘 2 的幂)。"""
    rows, width, classes = 16384, 64, 81
    x = rng.integers(0, 2, (rows, width)).astype(np.float32)
    labels = Tensor.from_numpy(rng.integers(0, classes, rows).astype(np.uint32))
    W0 = rand(width, classes) * np.float32(1e-3)
    captured = []
    real = lh.to_half

    def spy(buf, n):
        if sys._getframe(1).f_code.co_name == "backward":   # 反向闭包里转的是梯度
            captured.append(blas.download(buf, np.float32, n))
        return real(buf, n)
    monkeypatch.setattr(lh, "to_half", spy)

    def run(scale):
        monkeypatch.setattr(half, "LOSS_SCALE", scale)
        captured.clear()
        W = Tensor.from_numpy(W0, requires_grad=True)
        b = Tensor.from_numpy(np.zeros(classes, np.float32), requires_grad=True)
        cross_entropy(add_bias(matmul(Tensor.from_numpy(x), W), b), labels).backward()
        (g,) = captured
        return W.grad.numpy(), g.reshape(rows, classes).astype(np.float64) / scale
    S = 2.0 ** 14
    scaled, g = run(S)
    unscaled, g1 = run(1.0)
    np.testing.assert_array_equal(g, g1)
    assert np.mean(np.abs(g) < 2.0 ** -14) > 0.99            # 真的落在 half 的非规格化区
    want = ref64(x.T, g)
    u, K = 2.0 ** -11, rows
    bound = (gamma(K) * (1 + u) + u) * ref64(np.abs(x).T, np.abs(g)) + (1 + gamma(K)) * K * 2.0 ** -25 / S
    assert np.all(np.abs(scaled - want) <= bound)
    assert np.mean(np.abs(unscaled - want) > bound) > 0.5
    assert np.linalg.norm(unscaled - want) / np.linalg.norm(want) > 1e-2


def test_default_loss_scale_is_on(half_mode):
    """默认的 LOSS_SCALE 真的在缩放。上面那个测试自己指定缩放值,默认值被改成 1(等于关掉缩放)它看不出来。
    同样的 16384 行、同样很小的 W:和全程 float32 的 dW 比,默认设置下相对误差 ‖Δ‖/‖dW‖ 实测约 1.5e-3;
    把缩放关掉(LOSS_SCALE = 1),同一个量约 0.30。界取在两者中间。"""
    rows, width, classes = 16384, 64, 81
    x = rng.integers(0, 2, (rows, width)).astype(np.float32)
    labels = rng.integers(0, classes, rows).astype(np.uint32)
    W0 = rand(width, classes) * np.float32(1e-3)

    def dW(mode):
        half.set_matmul(mode)
        W = Tensor.from_numpy(W0, requires_grad=True)
        b = Tensor.from_numpy(np.zeros(classes, np.float32), requires_grad=True)
        cross_entropy(add_bias(matmul(Tensor.from_numpy(x), W), b), Tensor.from_numpy(labels)).backward()
        return W.grad.numpy().astype(np.float64)
    want, got = dW("naive"), dW("half")
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 2e-2


def test_leaf_half_copy_is_never_stale(half_mode):
    """叶子的 half 副本不缓存。W 先当不要梯度的常量用一次,再打开 requires_grad、被 SGD 原地改(buffer 还是同一块),
    再冻结:之后的矩阵乘必须用改过的 W。缓存叶子的写法在这里会继续用训练前那份副本。"""
    from opencuda.layer4_nn import SGD
    x, labels = rand(64, 16), rng.integers(0, 4, 64).astype(np.uint32)
    W = Tensor.from_numpy(rand(16, 4))
    before = matmul(Tensor.from_numpy(x), W).numpy()
    W.requires_grad = True
    opt = SGD([W], lr=5.0)
    for _ in range(5):
        cross_entropy(matmul(Tensor.from_numpy(x), W), Tensor.from_numpy(labels)).backward()
        opt.step()
    W.requires_grad = False
    after = matmul(Tensor.from_numpy(x), W).numpy()
    assert W._half is None
    np.testing.assert_allclose(after, ref64(x, W.numpy()), atol=2e-2)
    assert np.max(np.abs(after - before)) > 0.5


def test_scaling_is_exact_on_float_only_paths(half_mode):
    """只经过 float32 运算的梯度:起点乘 2¹⁴、叶子乘 2⁻¹⁴ 都是精确的,和不开 half 时逐位相同。"""
    x, labels = rand(300, 10), rng.integers(0, 10, 300).astype(np.uint32)
    grads = []
    for mode in ("half", "naive"):
        half.set_matmul(mode)
        b = Tensor.from_numpy(np.full(10, 0.25, np.float32), requires_grad=True)
        cross_entropy(add_bias(Tensor.from_numpy(x), b), Tensor.from_numpy(labels)).backward()
        grads.append(b.grad.numpy())
    np.testing.assert_array_equal(grads[0], grads[1])


# ---------------------------------------------------------------- 整个小 GPT 和 MLX(float64)比

def mlx_gpt_loss(mx, params, idx, targets, heads, layers, mm):
    """和 test_transformer 的参照同样的结构,只是所有矩阵乘(含词嵌入的 one-hot 乘表)都交给 mm(a, b, transpose_b)。"""
    batch, T = idx.shape
    it = iter(params)
    tokens, positions = next(it), next(it)
    vocab, C = tokens.shape
    onehot = (idx.reshape(-1, 1) == mx.arange(vocab).reshape(1, -1)).astype(mx.float64)
    x = mm(onehot, tokens).reshape(batch, T, C) + positions[:T]
    D = C // heads
    for _ in range(layers):
        g1, b1, Wq, bq, Wk, bk, Wv, bv, Wo, bo, g2, b2, W1, c1, W2, c2 = (next(it) for _ in range(16))

        def linear(z, W, b):
            return mm(z.reshape(batch * T, -1), W).reshape(batch, T, -1) + b
        hh = mlx_layer_norm(mx, x, g1, b1)
        q, k, v = (linear(hh, W, b).reshape(batch, T, heads, D).transpose(0, 2, 1, 3).reshape(batch * heads, T, D)
                   for W, b in ((Wq, bq), (Wk, bk), (Wv, bv)))
        att = mlx_causal_softmax(mx, mm(q, k, True), 1.0 / math.sqrt(D))
        y = mm(att, v).reshape(batch, heads, T, D).transpose(0, 2, 1, 3).reshape(batch, T, C)
        x = x + linear(y, Wo, bo)
        x = x + linear(mx.maximum(linear(mlx_layer_norm(mx, x, g2, b2), W1, c1), 0.0), W2, c2)
    gf, bf, Wh, bh = it
    logits = linear(mlx_layer_norm(mx, x, gf, bf), Wh, bh).reshape(batch * T, -1)
    picked = mx.take_along_axis(logits, targets.reshape(-1, 1), axis=1)[:, 0]
    return mx.mean(mx.logsumexp(logits, axis=1) - picked)


def half_mm(mx, S):
    """在和 layer4_half 一样的地方舍入成 half 的矩阵乘:前向两个输入各舍入一次;反向的上游梯度 c 在实现里是乘过 S 的,
    所以参照舍入的是 S·c 再除回 S。其余全是 float64。"""
    def r(z):
        return z.astype(mx.float16).astype(mx.float64)

    def make(transpose_b):
        @mx.custom_function
        def f(a, b):
            return r(a) @ (mx.swapaxes(r(b), -1, -2) if transpose_b else r(b))

        @f.vjp
        def f_vjp(primals, c, out):
            a, b = primals
            c = r(c * S) / S
            if transpose_b:
                return c @ r(b), mx.swapaxes(c, -1, -2) @ r(a)
            return c @ mx.swapaxes(r(b), -1, -2), mx.swapaxes(r(a), -1, -2) @ c
        return f
    plain, trans = make(False), make(True)
    return lambda a, b, transpose_b=False: (trans if transpose_b else plain)(a, b)


def test_gpt_matches_mlx_with_and_without_half():
    """开关关着、开着,整个小 GPT 的 loss 和每个参数的梯度都和 MLX(float64)比。误差都是 max|差|/max|参照|。
    * 关着:和 test_transformer 的同名测试一样,容差 ε = 1e-5;key 的 bias 梯度在数学上恒为 0,单独看。
    * 开着:参照换成「在同样的地方舍入成 half、其余 float64」(half_mm)。两边还差在:我们的 float32 值和参照的 float64 值
      略有不同,离 half 舍入分界点很近的值,两边会舍到相邻的两个 half 上(u_h = 2⁻¹¹ 是 half 的舍入单位)。所以两边都是
      「每个值各舍入一次、误差不超过 u_h」的合法结果,只是有少数值舍的方向不同。记 D 为普通参照和舍入参照之差(由两个参照
      算出来,是舍入本身的效果)。判据取 2D + ε:两个合法舍入结果之间的差,应该明显小于舍入本身的效果。这是一致性判据,
      不是严格的界(舍的方向不同的那些值,效果并不受 D 约束);实测只用到它的十分之一以下。严格按舍入推导的检查在
      test_op_vjp_with_half_rounding(逐个运算,γ_K 界)和 test_gradient_scaling_recovers_underflowing_gradients。
      开发时试过两个更紧的容差:和关着一样的 1e-5(实测 4.3e-4,超了);按「离分界点不到 ε 的值约占 ε/u_h」估的
      2(ε/u_h)·D + ε,换一批数据就超了(实测 4.9e-4,估计 1.3e-4)。key 的 bias 梯度舍入后不再是 0,但它是一堆数相消
      剩下的,一个值舍到另一边,相对它自己就差得很多(实测 1.1),所以仍然单独看:两边都很小。
      开发时试过参照错一处:前向少舍入一个输入,误差 1.5;反向不舍入梯度,别的参数只差 8e-4,整个 GPT 上不容易看出来,
      这一处由 test_op_vjp_with_half_rounding 按 γ_K 的界钉住(差 u_h 量级,界是 1e-6 量级)。梯度舍入前乘不乘 S,
      这么小的模型没有下溢,看不出来,由 test_gradient_scaling_recovers_underflowing_gradients 管。
    * 开着时和普通参照比:误差由 half 的舍入主导,比关着时大得多,也不超过 D 加上面的容差(三角不等式)。
    loss 照同样的推导:容差 2·D_loss + 1e-6,D_loss 是两个参照的 loss 之差(相对值)。"""
    mx = pytest.importorskip("mlx.core")
    model = GPT(**GPT_SMALL, seed=3)
    randomize(model, seed=4)
    idx = rng.integers(0, GPT_SMALL["vocab"], (3, GPT_SMALL["context"]))
    targets = rng.integers(0, GPT_SMALL["vocab"], (3, GPT_SMALL["context"]))
    params = model.parameters()
    key_biases = {id(b.key.bias) for b in model.blocks}

    def ours(mode):
        previous = half.set_matmul(mode)
        try:
            loss = cross_entropy(model(idx), Tensor.from_numpy(targets.reshape(-1).astype(np.uint32)))
            loss.backward()
        finally:
            half.set_matmul(previous)
        return loss.item(), [p.grad.numpy() for p in params]

    def theirs(mm):
        with mx.stream(mx.cpu):
            loss, grads = mx.value_and_grad(lambda ps: mlx_gpt_loss(
                mx, ps, mx.array(idx), mx.array(targets), GPT_SMALL["heads"], GPT_SMALL["layers"], mm))(
                [mx.array(p.numpy(), dtype=mx.float64) for p in params])
        return loss.item(), [np.array(g) for g in grads]

    def errors(a, b):
        (la, ga), (lb, gb) = a, b
        es = [scaled_error(x, y) for p, x, y in zip(params, ga, gb) if id(p) not in key_biases]
        return abs(la - lb) / abs(lb), max(es)
    plain = theirs(lambda a, b, transpose_b=False: a @ (mx.swapaxes(b, -1, -2) if transpose_b else b))
    rounded = theirs(half_mm(mx, half.LOSS_SCALE))
    fp32, fp16 = ours("naive"), ours("half")
    eps = 1e-5
    loss_err, grad_err = errors(fp32, plain)
    assert loss_err < 1e-6 and grad_err < eps
    for p, g32, g16, gr in zip(params, fp32[1], fp16[1], rounded[1]):
        if id(p) in key_biases:   # 舍入后的「0」:和参照同一个量级(参照的 1e-6 倍以内都算 0)
            assert np.abs(g32).max() < 1e-6 and np.abs(g16).max() < 1e-6 + 2 * np.abs(gr).max()
    D_loss, D = errors(rounded, plain)
    tol = 2 * D + eps
    loss_err, grad_err = errors(fp16, rounded)
    assert loss_err < 2 * D_loss + 1e-6 and grad_err < tol, (loss_err, grad_err, tol)
    half_vs_plain = errors(fp16, plain)[1]
    assert half_vs_plain > 10 * errors(fp32, plain)[1]          # 真的走了 half
    assert half_vs_plain <= D + tol


# ---------------------------------------------------------------- 训练:可复现、缓存不改变结果、不漏显存

def train(steps, config, seed):
    model = GPT(**config, seed=seed)
    opt = AdamW(model.parameters(), lr=1e-2)
    r = np.random.default_rng(seed)
    losses = []
    for _ in range(steps):
        idx = r.integers(0, config["vocab"], (4, config["context"]))
        y = Tensor.from_numpy(r.integers(0, config["vocab"], 4 * config["context"]).astype(np.uint32))
        loss = cross_entropy(model(idx), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, [p.numpy() for p in model.parameters()]


MID = dict(vocab=67, context=96, width=128, heads=4, layers=2)   # 每次矩阵乘有好几块 64×64,注意力的打分 96×96


@pytest.mark.parametrize("config", [GPT_SMALL, MID], ids=["small", "mid"])
def test_half_training_reproducible_and_cache_invisible(config, half_mode, monkeypatch):
    """half 模式训练两次逐位相同;把第 2 层的缓存关掉(CACHE_LIMIT = 0,每次都新分配)再训练一次,loss 的每一步和
    最后的每个参数也逐位相同。旧数据会不会漏进结果,另有 test_runtime 的毒化测试专门查。"""
    a = train(25, config, seed=2)
    b = train(25, config, seed=2)
    monkeypatch.setattr(rt, "CACHE_LIMIT", 0)
    rt.empty_cache()
    c = train(25, config, seed=2)
    for other in (b, c):
        assert other[0] == a[0]
        for x, y in zip(a[1], other[1]):
            np.testing.assert_array_equal(x, y)
    assert a[0][-1] < a[0][0]


def test_half_overfits_one_small_batch(half_mode):
    """和 test_transformer 的同名测试一样:两条随机序列能背下来。"""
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
    assert losses[0] > 1.0 and losses[-1] < 0.02


def test_half_training_does_not_leak(half_mode):
    """关掉循环 GC,half 模式训练几十步,每步再建一张图、不 backward 就扔掉:显存和活着的 DeviceBuffer 个数都不涨。
    量显存之前先 empty_cache(),量的只是活着的 buffer。模型、优化器都删掉、再 empty_cache(),DeviceBuffer 回到开始之前
    的个数、显存不比训练中还高:激活的 half 副本跟着 Tensor 走,没有被别处留住。"""
    def live_buffers():
        return sum(isinstance(o, rt.DeviceBuffer) for o in gc.get_objects())
    rt.empty_cache()
    gc.collect()
    gc.disable()
    try:
        start = live_buffers()
        model = GPT(**GPT_SMALL, seed=0)
        opt = AdamW(model.parameters(), lr=1e-3)
        idx = rng.integers(0, GPT_SMALL["vocab"], (4, GPT_SMALL["context"]))
        targets = Tensor.from_numpy(rng.integers(0, GPT_SMALL["vocab"], 4 * GPT_SMALL["context"]).astype(np.uint32))

        def step():
            cross_entropy(model(idx), targets).backward()
            opt.step()
            cross_entropy(model(idx), targets)   # 建了图、不 backward
        for _ in range(5):
            step()
        rt.synchronize()
        cached_before = rt._cached_bytes   # 缓存自己也不能一步步涨(那样清掉再量就看不出来)
        rt.empty_cache()
        before, buffers_before = rt.memory_allocated(), live_buffers()
        for _ in range(50):
            step()
        rt.synchronize()
        assert rt._cached_bytes == cached_before
        rt.empty_cache()
        after, buffers_after = rt.memory_allocated(), live_buffers()
        del model, opt, targets
        rt.empty_cache()
        rt.synchronize()
        assert live_buffers() == start
        assert rt.memory_allocated() <= before
    finally:
        gc.enable()
    assert after - before < (1 << 20), f"50 步之后多占了 {(after - before) / 2**20:.1f} MB"
    assert buffers_after == buffers_before, f"50 步之后多了 {buffers_after - buffers_before} 个 DeviceBuffer"
