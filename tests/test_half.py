"""混合精度(half.metal、layer3_half.py、layer4_half.py)的测试,从下往上:

1. 第 1 层:matmul_half_nn / nt / tn / tt 和 scale 两种 kernel 和 numpy(float64)对拍。形状含不整除 64 的边、
   K = 1 到 5000(不是 8、16 的倍数的也有)、M = 1、N = 1、batch > 1(各组起点不对齐的也有);grid 第三维多发一组;
   C 先整块填哨兵值,后面再带哨兵尾巴;连着发、中间不同步。
   Linear 的 epilogue(linear_half*,16 种组合):和 numpy 对拍,也和「不融合的那一串 kernel」逐位比;哨兵、多发的块、
   连发 100 次、拿缓存里带旧数据的 buffer 当输出。
2. 第 3 层:接口、grid 覆盖、尺寸检查、正好 128 个线程;拆 K(split)和不拆、和 numpy 比,什么时候报错。
3. 第 4 层:开关;运算的 vjp 和「在同样的地方舍入成 half」的 numpy 参照比;half 副本的缓存;梯度缩放;
   整个小 GPT 的 loss 和每个参数的梯度和 MLX(float64)比;训练可复现、第 2 层的缓存开不开逐位相同;不漏显存。
   拆 K 什么时候拆、拆了的梯度和不拆的比;融合的 Linear 和不融合的逐位相同(含 relu 输入是 NaN、±inf 的格子),
   GPT 训练每一步的 loss 也逐位相同;融合时真的只发了融合的 kernel,no_grad() 里不写 half 副本。
4. 反向少搬字节(half.metal 最后一节、layer3_half 的 column_sum / linear_grad / layer_norm_backward、layer4_half 的六个开关):
   新 kernel 和它们取代的那串旧 kernel 逐位比、和 numpy 比、哨兵尾巴、连发 100 次、缓存里的旧 buffer;缩放只乘在最后一轮;
   每个开关真的改变了发射的 kernel、开不开逐位相同;参数用两次、同一个输入出现两次、pending 经过每种闭包。

half 输入的矩阵乘误差照 test_matmul_ladder.py 开头的两步推导:输入的舍入让参照也做一遍(numpy 的 astype(np.float16)
和 GPU 的 float_to_half 逐位相同),剩下的只有 K 项 float 累加,|C - Ah·Bh| ≤ γ_K·(|Ah|·|Bh|),γ_K = K·u/(1 - K·u),u = 2⁻²⁴。
"""
import gc
import itertools
import math
import sys

import numpy as np
import pytest

from opencuda import layer2_runtime as rt
from opencuda import layer3_blas as blas
from opencuda import layer3_half as lh
from opencuda import layer4_half as half
from opencuda.layer4_autograd import Tensor, _topological_order, add_bias, cross_entropy, matmul, no_grad
from opencuda.layer4_nn import Linear
from opencuda.layer4_transformer import GPT, AdamW, bmm, linear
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


# ---------------------------------------------------------------- Linear 的 epilogue:linear_half*

VARIANTS = list(itertools.product([False, True], repeat=4))   # (bias, res, relu, h16)
VARIANT_IDS = ["".join(f for f, on in zip(("b", "r", "a", "h"), v) if on) or "none" for v in VARIANTS]
LINEAR_SHAPES = [(1, 1, 1), (1, 81, 7), (333, 1, 65), (130, 70, 33), (64, 64, 64), (65, 129, 200), (300, 517, 5),
                 (1000, 200, 129)]   # (M, N, K):M、N 不整除 64、等于 1;N = 81 是 GPT 的字符表
HALF_SENTINEL = np.float16(1234.0)
u32 = np.uint32


def linear_name(flags):
    bias, res, relu, h16 = flags
    return "linear_half" + "_bias" * bias + "_res" * res + "_relu" * relu + "_h16" * h16


def linear_inputs(M, N, K, seed=0):
    r = np.random.default_rng(seed)
    A = (r.standard_normal((M, K)) * 0.5).astype(np.float16)
    B = (r.standard_normal((K, N)) * 0.5).astype(np.float16)
    return A, B, r.standard_normal(N).astype(np.float32), r.standard_normal((M, N)).astype(np.float32)


def unfused_chain(flags, a, b, bias, res, M, N, K):
    """不融合时一步步做:matmul_half_nn → add_bias → 加残差(add,残差在前)→ relu → float_to_half。返回 (C, C16 或 None)。"""
    has_bias, has_res, relu, h16 = flags
    c = lh.matmul(a, b, 1, M, N, K)
    if has_bias:
        c = blas.add_bias(c, bias, M, N)
    if has_res:
        c = blas.add(res, c, M * N)
    if relu:
        c = blas.relu(c, M * N)
    return c, (lh.to_half(c, M * N) if h16 else None)


def bits(x):
    return x.view(np.uint16 if x.dtype == np.float16 else np.uint32)


def assert_bitwise(got, want):
    np.testing.assert_array_equal(bits(got), bits(want))


@pytest.mark.parametrize("M,N,K", LINEAR_SHAPES)
@pytest.mark.parametrize("flags", VARIANTS, ids=VARIANT_IDS)
def test_linear_half_kernel(flags, M, N, K):
    """直接 launch。grid 每一维多发一块(多出来的整组什么都不做);C、C16 整块先填哨兵,后面再带尾巴,尾巴留到「多一个行块、
    多一个列块」那么远。三样检查:
    * 和 numpy(float64)比:输入先舍入成 half,v = A·B 的误差照文件开头的 γ_K 界,之后加 bias、加残差各舍入一次
      (相对误差 u = 2⁻²⁴,两步合起来不超过 2.01·u·(|A|·|B| + |bias| + |res|)),relu 不放大误差;
    * 和「不融合的那一串 kernel」(matmul_half_nn、add_bias、add、relu、float_to_half)逐位相同;
    * C16 和 C 转成 half(numpy 的 astype 和 GPU 的 float_to_half 逐位相同)逐位相同。"""
    has_bias, has_res, relu, h16 = flags
    A, B, bias, R = linear_inputs(M, N, K)
    a, b, bb, rr = rt.to_device(A), rt.to_device(B), rt.to_device(bias), rt.to_device(R)
    tail = 64 * N + 128
    c = out_with_tail(M * N, tail)
    c16 = rt.to_device(np.full(M * N + tail, HALF_SENTINEL, np.float16))
    args = [u32(M), u32(N), u32(K), a, b] + [bb] * has_bias + [rr] * has_res + [c] + [c16] * h16
    rt.load_module("half.metal", rt.LANGUAGE_VERSION_4_0).kernel(linear_name(flags)).launch(
        (blocks_for(N, 64) + 1, blocks_for(M, 64) + 1), 128, *args)
    assert_tail_untouched(c, M * N, tail)
    got = rt.to_host(c, np.float32, (M, N))
    Ah, Bh = A.astype(np.float64), B.astype(np.float64)
    want = ref64(Ah, Bh) + (bias if has_bias else 0.0) + (R if has_res else 0.0)
    if relu:
        want = np.maximum(want, 0.0)
    P = ref64(np.abs(Ah), np.abs(Bh))
    bound = gamma(K) * P + 2.01 * 2.0 ** -24 * (P + np.abs(bias) * has_bias + np.abs(R) * has_res)
    assert np.all(np.abs(got - want) <= bound)
    want_c, want_c16 = unfused_chain(flags, a, b, bb, rr, M, N, K)
    assert_bitwise(got, rt.to_host(want_c, np.float32, (M, N)))
    got16 = rt.to_host(c16, np.float16, M * N + tail)
    if h16:
        assert_bitwise(got16[:M * N], got.reshape(-1).astype(np.float16))
        assert_bitwise(got16[:M * N], rt.to_host(want_c16, np.float16, M * N))
        assert np.all(got16[M * N:] == HALF_SENTINEL)
    else:   # 不写 C16 的 kernel 根本没拿到这块 buffer
        assert np.all(got16 == HALF_SENTINEL)


def test_linear_half_repeated_without_sync():
    """连发 100 次、各写各的输出、中间不同步(matmul2d 有偶发静默算错的历史),每次结果逐位相同,第一次和不融合的逐位相同。"""
    M, N, K = 130, 70, 33
    flags = (True, True, True, True)
    A, B, bias, R = linear_inputs(M, N, K, seed=1)
    a, b, bb, rr = rt.to_device(A), rt.to_device(B), rt.to_device(bias), rt.to_device(R)
    outs = [lh.linear(a, b, M, N, K, bb, rr, relu=True, half_out=True) for _ in range(100)]
    first = [rt.to_host(outs[0][0], np.float32, M * N), rt.to_host(outs[0][1], np.float16, M * N)]
    want = unfused_chain(flags, a, b, bb, rr, M, N, K)
    assert_bitwise(first[0], rt.to_host(want[0], np.float32, M * N))
    assert_bitwise(first[1], rt.to_host(want[1], np.float16, M * N))
    for c, c16 in outs[1:]:
        assert_bitwise(rt.to_host(c, np.float32, M * N), first[0])
        assert_bitwise(rt.to_host(c16, np.float16, M * N), first[1])


@pytest.mark.parametrize("flags", VARIANTS, ids=VARIANT_IDS)
def test_linear_half_output_from_cache(flags):
    """输出拿的是缓存里带旧数据的 buffer(先整块填 0xFF,float 和 half 都是 NaN)时,结果仍和不融合的逐位相同:kernel 把
    输出的每一格都写到了。确认 lh.linear 拿到的正是那两块旧 buffer。"""
    has_bias, has_res, relu, h16 = flags
    M, N, K = 130, 70, 33
    A, B, bias, R = linear_inputs(M, N, K, seed=2)
    a, b, bb, rr = rt.to_device(A), rt.to_device(B), rt.to_device(bias), rt.to_device(R)
    want_c, want_c16 = unfused_chain(flags, a, b, bb, rr, M, N, K)
    want = rt.to_host(want_c, np.float32, M * N), (rt.to_host(want_c16, np.float16, M * N) if h16 else None)
    rt.empty_cache()
    old = [rt.to_device(np.full(n, 0xFF, np.uint8)) for n in (4 * M * N, 2 * M * N)]
    ids = [buf._mtl for buf in old]
    del old   # 进缓存
    c, c16 = lh.linear(a, b, M, N, K, bb if has_bias else None, rr if has_res else None, relu=relu, half_out=h16)
    assert c._mtl is ids[0]
    assert_bitwise(rt.to_host(c, np.float32, M * N), want[0])
    if h16:
        assert c16._mtl is ids[1]
        assert_bitwise(rt.to_host(c16, np.float16, M * N), want[1])
    else:
        assert c16 is None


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


@pytest.fixture
def launches(monkeypatch):
    """记下之后每次 launch 的 (kernel 名, grid)。"""
    seen = []
    real_launch = rt.Kernel.launch

    def spy(kernel, grid, block, *args):
        seen.append((kernel.name, rt._dim3(grid, "grid")))
        return real_launch(kernel, grid, block, *args)
    monkeypatch.setattr(rt.Kernel, "launch", spy)
    return seen


def test_linear_launches_exactly_128_threads(monkeypatch):
    """16 个 linear_half* 都按 128 个线程发,grid 是 (列块, 行块)。"""
    M, N, K = 70, 130, 90
    a, b = rt.to_device(np.zeros(M * K, np.float16)), rt.to_device(np.zeros(K * N, np.float16))
    bias, res = rt.to_device(np.zeros(N, np.float32)), rt.to_device(np.zeros(M * N, np.float32))
    seen = []
    real_launch = rt.Kernel.launch

    def spy(kernel, grid, block, *args):
        seen.append((kernel.name, rt._dim3(block, "block"), rt._dim3(grid, "grid")))
        return real_launch(kernel, grid, block, *args)
    monkeypatch.setattr(rt.Kernel, "launch", spy)
    for has_bias, has_res, relu, h16 in VARIANTS:
        lh.linear(a, b, M, N, K, bias if has_bias else None, res if has_res else None, relu, h16)
    assert seen == [(linear_name(v), (128, 1, 1), (3, 2, 1)) for v in VARIANTS]


def test_layer3_linear_checks_sizes():
    a, b = rt.to_device(np.zeros(12, np.float16)), rt.to_device(np.zeros(20, np.float16))
    with pytest.raises(ValueError, match="B 应该有 20 个 half"):
        lh.linear(a, a, 3, 5, 4)
    with pytest.raises(ValueError, match="bias 应该有 5 个"):
        lh.linear(a, b, 3, 5, 4, bias=rt.to_device(np.zeros(4, np.float32)))
    with pytest.raises(ValueError, match="residual 应该有 15 个"):
        lh.linear(a, b, 3, 5, 4, residual=rt.to_device(np.zeros(14, np.float32)))


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("K", [8, 1000, 4096, 16384])
def test_layer3_split_k(K, fast, launches):
    """拆 K:A 存成 K×M、B 存成 K×N,切成 8 段当一批算(matmul_half_tn,grid 第三维是 8)、再按列加起来(fast 时用
    half.metal 的 column_sum_scale,否则 bias.metal 的 column_sum,两者逐位相同)。
    和 numpy 比照文件开头的 γ_K 界(任何加法顺序都在这个界里);和不拆的比,两者各自离精确值不超过 γ_K·(|A|·|B|),
    所以相差不超过两倍。K = 8 时每段只有 1 项。带 scale(2 的幂)时结果正好是不带的 scale 倍。"""
    M, N = 70, 130
    A, B = rand(K, M).astype(np.float16), rand(K, N).astype(np.float16)
    a, b = rt.to_device(A), rt.to_device(B)
    launches.clear()
    c = lh.matmul(a, b, 1, M, N, K, trans_a=True, split=8, fast=fast)
    assert [name for name, _ in launches] == ["matmul_half_tn", "column_sum_scale" if fast else "column_sum"]
    assert launches[0][1] == (3, 2, 8)
    got = blas.download(c, np.float32, (M, N))
    check_half_product(got, A.T, B)
    plain = blas.download(lh.matmul(a, b, 1, M, N, K, trans_a=True), np.float32, (M, N))
    assert np.all(np.abs(got - plain) <= 2 * gamma(K) * ref64(np.abs(A.T), np.abs(B)))
    other = blas.download(lh.matmul(a, b, 1, M, N, K, trans_a=True, split=8, fast=not fast), np.float32, (M, N))
    assert_bitwise(got, other)
    launches.clear()
    scaled = blas.download(lh.matmul(a, b, 1, M, N, K, trans_a=True, split=8, scale=2.0 ** -14, fast=fast), np.float32, (M, N))
    assert [name for name, _ in launches] == ["matmul_half_tn", "column_sum_scale"]   # 乘 scale 的那一轮总是它
    assert_bitwise(scaled, got * np.float32(2.0 ** -14))


def test_layer3_split_k_rejects_other_shapes():
    """拆 K 只在 batch = 1、trans_a、不 trans_b、K 被段数整除时成立(否则各段在内存里不连续),其余报错,不悄悄算错。"""
    a = rt.to_device(np.zeros(4096, np.float16))
    for batch, K, flags in [(2, 16, dict(trans_a=True)), (1, 16, dict()), (1, 16, dict(trans_a=True, trans_b=True)),
                            (1, 12, dict(trans_a=True))]:
        with pytest.raises(ValueError, match="拆 K"):
            lh.matmul(a, a, batch, 4, 4, K, split=8, **flags)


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


@pytest.mark.parametrize("reuse", [False, True])
def test_half_copies_converted_once(reuse, half_mode, monkeypatch):
    """激活 x(relu 的输出,要梯度、不是叶子)的 half 副本只转一次:喂给三个矩阵乘(像 q、k、v),前向反向都用它。
    参数在前向用时现转(不缓存在叶子上);梯度每个闭包转一次。REUSE_HALF 时反向直接用前向转好的那份参数副本(闭包捕获),
    关掉时反向再给参数现转一次(以前的做法)。x.buf 被整块换掉时重转。"""
    monkeypatch.setattr(half, "REUSE_HALF", reuse)
    converted = []
    real = lh.to_half
    monkeypatch.setattr(lh, "to_half", lambda buf, n: converted.append(n) or real(buf, n))
    x = Tensor.from_numpy(rand(40, 16), requires_grad=True).relu()
    Ws = [Tensor.from_numpy(rand(16, 8), requires_grad=True) for _ in range(3)]
    outs = [matmul(x, W) for W in Ws]
    assert converted == [640, 128, 128, 128]                    # x 一次,三个参数各一次
    for out in outs:
        out._backward(blas.upload(rand(40, 8)))
    per_closure = [320] if reuse else [320, 128]               # 梯度一次;关掉 REUSE_HALF 时参数再一次(算 dx 要);x 用缓存
    assert converted[4:] == per_closure * 3
    assert all(W._half is None for W in Ws)                     # 参数的副本从来不挂在叶子上
    x.buf = blas.upload(rand(40, 16))
    matmul(x, Ws[0])
    assert converted[4 + 3 * len(per_closure):] == [640, 128]


@pytest.mark.parametrize("reuse", [False, True])
def test_reused_weight_copy_is_the_forward_one(reuse, half_mode, monkeypatch):
    """REUSE_HALF 时反向的 dx = dC·Wᵀ 用的是前向那一刻的 W(闭包捕获的副本):建图之后把 W 原地改掉再反向,dx 仍按旧 W 算
    (这才是前向那个函数的梯度);关掉时反向现转,用的是改过的 W(以前的行为,CLAUDE.md 记过「原地更新没有版本检查」)。"""
    monkeypatch.setattr(half, "REUSE_HALF", reuse)
    X, W0, R = rand(40, 16), rand(16, 8), rand(40, 8)
    x, W = Tensor.from_numpy(X, requires_grad=True), Tensor.from_numpy(W0, requires_grad=True)
    out = matmul(x, W)
    rt.memcpy_htod(W.buf, W0 * np.float32(3.0))                 # 原地改参数(像优化器那样,buffer 还是同一块)
    dx = blas.download(out._backward(blas.upload(R))[0], np.float32, (40, 16))
    used = W0 if reuse else W0 * np.float32(3.0)
    check_half_product(dx[None], h(R)[None], h(used).T[None])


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


def test_gpt_matches_mlx_with_and_without_half(launches):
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
            launches.clear()
            loss = cross_entropy(model(idx), Tensor.from_numpy(targets.reshape(-1).astype(np.uint32)))
            loss.backward()
        finally:
            half.set_matmul(previous)
        if mode == "half":   # 这次对拍覆盖到融合的 Linear 和拆 K(3 × 8 = 24 行,能被 8 整除)
            assert "linear_half_bias_relu_h16" in [name for name, _ in launches]
            assert (1, 1, 8) in [grid for name, grid in launches if name == "matmul_half_tn"]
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


# ---------------------------------------------------------------- 拆 K:权重梯度 Aᵀ·dC

def summing(names):
    """launch 的名字里有没有按列求和(bias.metal 的 column_sum 或 half.metal 的 column_sum_scale)。"""
    return any(name in ("column_sum", "column_sum_scale") for name in names)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("rows,split", [(48, True), (8, True), (50, False), (4, False)])
def test_weight_grad_splits_only_when_rows_divide_by_8(rows, split, fast, half_mode, launches, monkeypatch):
    """matmul 的反向里 dW = xᵀ·dC 的 K 是行数:能被 8 整除才拆(matmul_half_tn 的 grid 第三维是 8,后面跟一次按列求和:
    FAST_COLSUM 时是 column_sum_scale,关掉时是 column_sum),否则一次算完。dx = dC·Wᵀ(matmul_half_nt)从来不拆。"""
    monkeypatch.setattr(half, "FAST_COLSUM", fast)
    x = Tensor.from_numpy(rand(rows, 16), requires_grad=True)
    out = matmul(x, Tensor.from_numpy(rand(16, 8), requires_grad=True))
    launches.clear()
    out._backward(blas.upload(rand(rows, 8)))
    assert [grid for name, grid in launches if name == "matmul_half_tn"] == [(1, 1, 8 if split else 1)]
    assert [grid for name, grid in launches if name == "matmul_half_nt"] == [(1, 1, 1)]
    names = [name for name, _ in launches]
    assert summing(names) == split
    assert ("column_sum_scale" if fast else "column_sum") in names or not split


@pytest.mark.parametrize("width,out,split", [(384, 448, True), (448, 448, False), (64, 3072, True), (64, 3136, False)])
def test_weight_grad_does_not_split_large_outputs(width, out, split, half_mode, launches):
    """dW 的输出超过 SPLIT_MAX_BLOCKS(48)个 64×64 的块就不拆:块多了不拆也喂得饱 GPU,拆了反而多读写一遍部分和
    (K = 4096 时 64 块以上拆了慢 7% 到 22%)。6×7 = 42 块、1×48 = 48 块拆;7×7 = 49 块、1×49 = 49 块不拆。"""
    assert half.SPLIT_MAX_BLOCKS == 48
    x = Tensor.from_numpy(rand(16, width), requires_grad=True)
    result = matmul(x, Tensor.from_numpy(rand(width, out), requires_grad=True))
    launches.clear()
    result._backward(blas.upload(rand(16, out)))
    assert [grid for name, grid in launches if name == "matmul_half_tn"] == [(-(-out // 64), -(-width // 64), 8 if split else 1)]
    assert summing([name for name, _ in launches]) == split


def test_no_split_for_attention_bmm_or_when_switched_off(half_mode, launches, monkeypatch):
    """注意力的 bmm(n > 1 组)不拆;SPLIT_K = 1 时 n = 1 也不拆。"""
    a, b = (Tensor.from_numpy(rand(3, 16, 9), requires_grad=True) for _ in range(2))
    for out in (bmm(a, b, transpose_b=True), bmm(a, Tensor.from_numpy(rand(3, 9, 16), requires_grad=True))):
        launches.clear()
        out._backward(blas.upload(rand(3, 16, 16)))
        assert {grid[2] for name, grid in launches if name.startswith("matmul_half")} == {3}
        assert not summing([name for name, _ in launches])
    monkeypatch.setattr(half, "SPLIT_K", 1)
    out = matmul(Tensor.from_numpy(rand(48, 16), requires_grad=True), Tensor.from_numpy(rand(16, 8), requires_grad=True))
    launches.clear()
    out._backward(blas.upload(rand(48, 8)))
    assert [grid for name, grid in launches if name == "matmul_half_tn"] == [(1, 1, 1)]


def test_split_weight_grad_against_reference_and_unsplit(half_mode, monkeypatch):
    """拆 K 的 dW 是一次梯度检查:和 float64 参照(输入、上游梯度在同样的地方舍入成 half)比,γ_K 界;和不拆的(SPLIT_K = 1)
    相差不超过 2·γ_K·(|x|ᵀ·|R|);两者不逐位相同(求和顺序确实变了)。K = 4096,输出 64×100,和 GPT 的 dW 一样「长 K、块少」。"""
    rows, k_in, n_out = 4096, 64, 100
    X, W0, R = rand(rows, k_in), rand(k_in, n_out), rand(rows, n_out)

    def dW(split):
        monkeypatch.setattr(half, "SPLIT_K", split)
        out = matmul(Tensor.from_numpy(X, requires_grad=True), Tensor.from_numpy(W0, requires_grad=True))
        return blas.download(out._backward(blas.upload(R))[1], np.float32, (k_in, n_out))
    split, plain = dW(8), dW(1)
    for got in (split, plain):
        check_half_product(got, h(X).T, h(R))
    assert np.all(np.abs(split - plain) <= 2 * gamma(rows) * ref64(np.abs(h(X).T), np.abs(h(R))))
    assert not np.array_equal(split, plain)


# ---------------------------------------------------------------- 融合的 Linear(epilogue)和不融合的逐位相同

def graph_vjp(out, cotangent, leaves):
    """从 out 出发、以 cotangent 为上游梯度走一遍反向,返回 leaves 各自收到的梯度(主机数组)。遍历和累加的写法照
    Tensor.backward(倒着走拓扑序,同一个 Tensor 的几路梯度依次相加),只是不从标量起步、不缩放、不拆图。"""
    grads, got = {id(out): blas.upload(cotangent)}, {}
    for node in reversed(_topological_order(out)):
        grad = grads.pop(id(node), None)
        if grad is None:
            continue
        if node._backward is None:
            got[id(node)] = grad
            continue
        for parent, g in zip(node._parents, node._backward(grad)):
            if g is not None:
                grads[id(parent)] = blas.add(grads[id(parent)], g, parent.size) if id(parent) in grads else g
    return [blas.download(got[id(t)], np.float32, t.shape) for t in leaves]


@pytest.mark.parametrize("relu,residual,half_copy", list(itertools.product([False, True], repeat=3)))
def test_fused_linear_matches_unfused_bitwise(relu, residual, half_copy, half_mode, monkeypatch):
    """layer4_transformer.linear 融合(一次 launch)和不融合(matmul、add_bias、add、relu 各自一个运算)比:前向输出、half 副本、
    x / W / b / residual 的梯度全部逐位相同。72 行,dW 两边都拆 K。bias 有几列是特殊值:NaN、+inf、-inf、-0.0,
    让 relu 的输入出现 NaN、±inf;融合的反向拿输出当掩码(fmax(NaN, 0) = 0,不放行),不融合的拿输入判断(NaN > 0 为假),
    两者要一样。不做 relu 时 NaN、±inf 一直传到输出(两边一样),照样只比位。"""
    M, K, N = 72, 33, 50
    layer = Linear(K, N, np.random.default_rng(3))
    bias = layer.bias.numpy()
    bias[:4] = [np.nan, np.inf, -np.inf, -0.0]
    layer.bias = Tensor.from_numpy(bias, requires_grad=True)
    X, Rres, cot = rand(M, K), rand(M, N), rand(M, N)
    results = []
    for fuse in (False, True):
        monkeypatch.setattr(half, "FUSE_EPILOGUE", fuse)
        x, r = Tensor.from_numpy(X, requires_grad=True), Tensor.from_numpy(Rres, requires_grad=True)
        out = linear(layer, x, relu=relu, residual=r if residual else None, half_copy=half_copy)
        if fuse:
            assert len(out._parents) == 3 + residual   # 一个运算
            assert (out._half is not None) == half_copy
        copy16 = out._half[1] if out._half is not None else lh.to_half(out.buf, out.size)
        leaves = [x, layer.weight, layer.bias] + ([r] if residual else [])
        results.append([out.numpy(), blas.download(copy16, np.float16, out.shape)] + graph_vjp(out, cot, leaves))
    for got, want in zip(results[1], results[0]):
        assert_bitwise(got, want)
    if relu:
        assert np.all(results[1][0][:, 0] == 0) and np.all(results[1][0][:, 2] == 0)   # NaN、-inf 那两列被 relu 挡住
        assert results[1][4][0] == 0 and results[1][4][2] == 0 and results[1][4][1] != 0   # db:掩码挡住这两列,+inf 那列放行


def test_fused_linear_without_graph_writes_no_half_copy(half_mode, launches):
    """no_grad() 里(或者输入都不要梯度)结果不进计算图:发不写 C16 的 kernel,结果上不挂 half 副本(no_grad 的结果和叶子
    一样不缓存 half 副本)。进计算图时才写、才挂。"""
    layer = Linear(16, 24, np.random.default_rng(0))
    x = Tensor.from_numpy(rand(40, 16))
    with no_grad():
        launches.clear()
        out = linear(layer, x, relu=True, half_copy=True)
    assert out._half is None and [name for name, _ in launches if name.startswith("linear")] == ["linear_half_bias_relu"]
    launches.clear()
    out = linear(layer, x, relu=True, half_copy=True)
    assert out._half is not None and out._half[0] is out.buf
    assert [name for name, _ in launches if name.startswith("linear")] == ["linear_half_bias_relu_h16"]


def test_fused_gpt_launches_and_uses_the_half_copy(half_mode, launches, monkeypatch):
    """一次前向:融合时每个 Linear 一次 launch(q、k、v、head 是 linear_half_bias,proj、out 带残差,fc 带 relu 并写 half 副本),
    没有单独的 relu 和残差的 add;out 直接用 fc 写出的 half 副本,所以转 half 的次数比不融合时每层少一次。
    no_grad() 里 fc 不写副本,两边转 half 的次数一样。"""
    model = GPT(**GPT_SMALL, seed=0)
    idx = rng.integers(0, GPT_SMALL["vocab"], (3, GPT_SMALL["context"]))
    layers = GPT_SMALL["layers"]
    counts = {}
    for fuse in (False, True):
        monkeypatch.setattr(half, "FUSE_EPILOGUE", fuse)
        for grad in (True, False):
            launches.clear()
            if grad:
                model(idx)
            else:
                with no_grad():
                    model(idx)
            names = [name for name, _ in launches]
            counts[fuse, grad] = names.count("float_to_half")
            if fuse:
                assert names.count("linear_half_bias") == 3 * layers + 1
                assert names.count("linear_half_bias_res") == 2 * layers
                assert names.count("linear_half_bias_relu" + "_h16" * grad) == layers
                assert "relu" not in names and "add" not in names
            else:
                assert not any(name.startswith("linear_half") for name in names)
    assert counts[False, True] - counts[True, True] == layers
    assert counts[False, False] == counts[True, False]


@pytest.mark.parametrize("split", [1, 8])
def test_gpt_training_fused_matches_unfused_bitwise(split, half_mode, monkeypatch):
    """训练 20 步(MID:每次矩阵乘好几块、384 行,拆 K 时 dW 真的拆),融合和不融合每一步的 loss、最后的每个参数逐位相同。
    拆不拆 K 各比一次:拆 K 会改变数值,两边要在同样的拆法下比。"""
    monkeypatch.setattr(half, "SPLIT_K", split)
    runs = []
    for fuse in (False, True):
        monkeypatch.setattr(half, "FUSE_EPILOGUE", fuse)
        runs.append(train(20, MID, seed=5))
    assert runs[0][0] == runs[1][0]
    for a, b in zip(runs[0][1], runs[1][1]):
        assert_bitwise(a, b)


# ================================================================== 4. 反向少搬字节(half.metal 的「反向的按列求和」等)
# 每个新 kernel:和它取代的那串旧 kernel 逐位比(随机 float,加法顺序、FMA 合并一变就差在末位),和 numpy 比(小整数时精确),
# 输出后面带哨兵尾巴、grid 多发一个 block,连发 100 次结果不变,输出拿缓存里带旧数据的 buffer 也对。
# 第 4 层:六个开关(FUSE_GRAD、FOLD_UNSCALE、REUSE_HALF、FUSE_LN_GRAD、FAST_COLSUM、ABSORB_ADD)各自真的起作用
# (看发了哪些 kernel),开不开逐位相同。

SWITCHES = ("FUSE_GRAD", "FOLD_UNSCALE", "REUSE_HALF", "FUSE_LN_GRAD", "FAST_COLSUM", "ABSORB_ADD")
COLSUM_SHAPES = [(1, 1), (1, 130), (17, 1), (17, 33), (255, 7), (256, 129), (257, 3), (300, 81), (4111, 5)]
f32 = np.float32


def half_kernel(name):
    return rt.load_module("half.metal", rt.LANGUAGE_VERSION_4_0).kernel(name)


def half_with_tail(count, tail):
    return rt.to_device(np.full(count + tail, HALF_SENTINEL, np.float16))


def assert_half_tail(buf, count, tail):
    assert np.all(rt.to_host(buf, np.float16, count + tail)[count:] == HALF_SENTINEL)


def specials(shape, seed):
    """标准正态的 float32,夹几个 NaN、±inf、±0。"""
    r = np.random.default_rng(seed)
    x = r.standard_normal(shape).astype(np.float32)
    flat = x.reshape(-1)
    picks = r.choice(flat.size, size=min(flat.size, 6), replace=False)
    flat[picks] = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, np.nan], np.float32)[:len(picks)]
    return x


def colsum_ref(x, rows, cols):
    """bias.metal 的 column_sum 跑一轮(参照):返回 [段数 × cols] 的部分和。"""
    segs = blocks_for(rows, 256)
    out = rt.malloc(4 * segs * cols)
    blas._kernel("bias.metal", "column_sum").launch(blocks_for(segs * cols, 256), 256, u32(rows), u32(cols), x, out)
    return rt.to_host(out, np.float32, segs * cols)


def segment_sums(X):
    """numpy:每 256 行一段按列求和(整数输入时精确)。"""
    return np.array([X[i:i + 256].sum(axis=0) for i in range(0, len(X), 256)], np.float64).reshape(-1)


@pytest.mark.parametrize("rows,cols", COLSUM_SHAPES)
@pytest.mark.parametrize("block", [96, 128])
def test_column_sum_scale_kernel(rows, cols, block):
    """column_sum_scale 一轮:随机 float 时和 bias.metal 的 column_sum(同一轮)逐位相同;小整数时和 numpy 精确相等(漏加、
    多加一行就差一个整数)。行数含不整除 16(先读 16 行的那段)、不整除 256(段)的,行数、列数等于 1。s = 2⁻¹⁴ 时逐位等于
    不带 s 的结果乘 s;s = 1 时原样。grid 多发一个 block,输出带哨兵尾巴。"""
    segs = blocks_for(rows, 256)
    tail = 2 * block
    r = np.random.default_rng(rows * 1000 + cols)
    for data in (r.standard_normal((rows, cols)).astype(np.float32), r.integers(-8, 9, (rows, cols)).astype(np.float32)):
        x = rt.to_device(data)
        got = {}
        for s in (1.0, 2.0 ** -14):
            out = out_with_tail(segs * cols, tail)
            half_kernel("column_sum_scale").launch(blocks_for(segs * cols, block) + 1, block, u32(rows), u32(cols), f32(s), x, out)
            assert_tail_untouched(out, segs * cols, tail)
            got[s] = rt.to_host(out, np.float32, segs * cols)
        ref = colsum_ref(x, rows, cols)
        assert_bitwise(got[1.0], ref)
        assert_bitwise(got[2.0 ** -14], ref * f32(2.0 ** -14))
    np.testing.assert_array_equal(got[1.0], segment_sums(data))


GRAD_VARIANTS = [(False, False), (True, False), (True, True)]   # (relu, gz)
GRAD_SHAPES = [(1, 1), (1, 81), (17, 1), (300, 33), (257, 130), (4111, 7)]


def grad_names(relu, gz):
    return "linear_grad" + "_relu" * relu + "_gz" * gz


@pytest.mark.parametrize("rows,cols", GRAD_SHAPES)
@pytest.mark.parametrize("relu,gz", GRAD_VARIANTS)
def test_linear_grad_kernel(rows, cols, relu, gz):
    """linear_grad*:一遍读 grad(和 y),写 g16、(gz)和 db 第一轮的部分和。和分开的三个 kernel(relu_backward 拿 y 当掩码、
    float_to_half、column_sum)逐位相同。y 里有 NaN、±inf、±0(只有 y > 0 放行),grad 里也有(放行的原样传下去)。
    小整数的 grad 时部分和和 numpy 精确相等。s = 2⁻¹⁴ 只乘在部分和上。所有输出带哨兵尾巴,grid 多发一个 block。"""
    n, segs, tail = rows * cols, blocks_for(rows, 256), 256
    for G in (specials((rows, cols), 1), np.random.default_rng(2).integers(-8, 9, (rows, cols)).astype(np.float32)):
        Y = specials((rows, cols), 3)
        g, y = rt.to_device(G), rt.to_device(Y)
        if relu:
            gz_ref = rt.malloc(4 * n)
            blas._kernel("elementwise.metal", "relu_backward").launch(blocks_for(n, 256), 256, u32(n), y, g, gz_ref)
        else:
            gz_ref = g
        g16_ref = lh.to_half(gz_ref, n)
        part_ref = colsum_ref(gz_ref, rows, cols)
        for s in (1.0, 2.0 ** -14):
            g16, part = half_with_tail(n, tail), out_with_tail(segs * cols, tail)
            gz_out = out_with_tail(n, tail) if gz else None
            args = [g] + [y] * relu + [g16] + [gz_out] * gz + [part]
            half_kernel(grad_names(relu, gz)).launch(blocks_for(segs * cols, 128) + 1, 128, u32(rows), u32(cols), f32(s), *args)
            assert_half_tail(g16, n, tail)
            assert_tail_untouched(part, segs * cols, tail)
            assert_bitwise(rt.to_host(g16, np.float16, n), rt.to_host(g16_ref, np.float16, n))
            assert_bitwise(rt.to_host(part, np.float32, segs * cols), part_ref * f32(s))
            if gz:
                assert_tail_untouched(gz_out, n, tail)
                assert_bitwise(rt.to_host(gz_out, np.float32, n), rt.to_host(gz_ref, np.float32, n))
    want = np.where(Y > 0, G, 0.0) if relu else G   # 最后一轮的 G 是小整数
    np.testing.assert_array_equal(rt.to_host(part, np.float32, segs * cols), segment_sums(want) * (2.0 ** -14))


LN_SHAPES = [(1, 1), (1, 130), (17, 1), (300, 33), (257, 128), (4111, 7)]


def ln_inputs(rows, cols, seed):
    r = np.random.default_rng(seed)
    X = r.standard_normal((rows, cols)).astype(np.float32)
    mean = X.mean(axis=1).astype(np.float32)
    rstd = (1.0 / np.sqrt(X.var(axis=1) + 1e-5)).astype(np.float32)
    return [rt.to_device(a) for a in (X, r.standard_normal(cols).astype(np.float32), mean, rstd,
                                       r.standard_normal((rows, cols)).astype(np.float32),
                                       r.standard_normal((rows, cols)).astype(np.float32))]


@pytest.mark.parametrize("rows,cols", LN_SHAPES)
def test_layernorm_backward_kernels(rows, cols):
    """layernorm_backward_dx、_dx_res、layernorm_backward_res、layernorm_param_grads 和 layernorm.metal 的 layernorm_backward
    (再加 elementwise 的 add、bias.metal 的 column_sum 第一轮)逐位相同:随机 float,x̂ = (x - μ)·rstd、dy·x̂、dx 的式子照抄,
    写法一变、或者编译器把乘加合成 FMA,就会差在末位。部分和乘 s(两个各自的 s)。所有输出带哨兵尾巴、grid 多发一个 block。"""
    x, gamma, mean, rstd, dy, res = ln_inputs(rows, cols, rows + cols)
    n, segs, tail = rows * cols, blocks_for(rows, 256), 256
    dx_ref, xhat_ref = rt.malloc(4 * n), rt.malloc(4 * n)
    blas._kernel("layernorm.metal", "layernorm_backward").launch(blocks_for(rows, 256), 256, u32(rows), u32(cols),
                                                                  x, gamma, mean, rstd, dy, dx_ref, xhat_ref)
    want_dx = rt.to_host(dx_ref, np.float32, n)
    want_sum = rt.to_host(blas.add(res, dx_ref, n), np.float32, n)
    common = (u32(rows), u32(cols), x, gamma, mean, rstd, dy)
    grid = blocks_for(rows, 256) + 1
    dx = out_with_tail(n, tail)
    half_kernel("layernorm_backward_dx").launch(grid, 256, *common, dx)
    assert_tail_untouched(dx, n, tail)
    assert_bitwise(rt.to_host(dx, np.float32, n), want_dx)
    dx = out_with_tail(n, tail)
    half_kernel("layernorm_backward_dx_res").launch(grid, 256, *common, res, dx)
    assert_tail_untouched(dx, n, tail)
    assert_bitwise(rt.to_host(dx, np.float32, n), want_sum)
    dx, xhat = out_with_tail(n, tail), out_with_tail(n, tail)
    half_kernel("layernorm_backward_res").launch(grid, 256, *common, res, dx, xhat)
    assert_tail_untouched(dx, n, tail)
    assert_tail_untouched(xhat, n, tail)
    assert_bitwise(rt.to_host(dx, np.float32, n), want_sum)
    assert_bitwise(rt.to_host(xhat, np.float32, n), rt.to_host(xhat_ref, np.float32, n))
    pg, pb = out_with_tail(segs * cols, tail), out_with_tail(segs * cols, tail)
    half_kernel("layernorm_param_grads").launch(blocks_for(segs * cols, 128) + 1, 128, u32(rows), u32(cols),
                                                f32(2.0 ** -14), f32(0.5), x, mean, rstd, dy, pg, pb)
    assert_tail_untouched(pg, segs * cols, tail)
    assert_tail_untouched(pb, segs * cols, tail)
    assert_bitwise(rt.to_host(pg, np.float32, segs * cols), colsum_ref(xhat_ref, rows, cols) * f32(2.0 ** -14))
    assert_bitwise(rt.to_host(pb, np.float32, segs * cols), colsum_ref(dy, rows, cols) * f32(0.5))


@pytest.mark.parametrize("M,N,K", [(1, 1, 1), (1, 81, 7), (333, 1, 65), (130, 70, 33), (64, 64, 64), (300, 517, 5),
                                   (1000, 200, 129)])
def test_matmul_half_nt_res_kernel(M, N, K):
    """matmul_half_nt_res:C = res + A·Bᵀ,和 matmul_half_nt 写出 C、再 add(res, C) 逐位相同;和 numpy 比(γ_K 界加上加法的
    一次舍入)。grid 每一维多发一块,C 带哨兵尾巴。"""
    r = np.random.default_rng(M + N + K)
    A = (r.standard_normal((M, K)) * 0.5).astype(np.float16)
    Bt = (r.standard_normal((N, K)) * 0.5).astype(np.float16)
    R = r.standard_normal((M, N)).astype(np.float32)
    a, b, res = rt.to_device(A), rt.to_device(Bt), rt.to_device(R)
    tail = 64 * N + 128
    c = out_with_tail(M * N, tail)
    half_kernel("matmul_half_nt_res").launch((blocks_for(N, 64) + 1, blocks_for(M, 64) + 1), 128, u32(M), u32(N), u32(K),
                                             a, b, res, c)
    assert_tail_untouched(c, M * N, tail)
    got = rt.to_host(c, np.float32, (M, N))
    plain = lh.matmul(a, b, 1, M, N, K, trans_b=True)
    assert_bitwise(got, rt.to_host(blas.add(res, plain, M * N), np.float32, (M, N)))
    P = ref64(np.abs(A.astype(np.float64)), np.abs(Bt.astype(np.float64)).T)
    bound = gamma(K) * P + 1.01 * 2.0 ** -24 * (P + np.abs(R))
    assert np.all(np.abs(got - (ref64(A.astype(np.float64), Bt.astype(np.float64).T) + R)) <= bound)


def backward_kernel_calls(seed):
    """每个新 kernel 的一次调用(随机输入),返回 [(名字, 发射函数, 输出 buffer 的字节数列表)]:发射函数收输出 buffer。"""
    r = np.random.default_rng(seed)
    rows, cols, M, N, K = 300, 33, 130, 70, 33
    n, segs = rows * cols, blocks_for(rows, 256)
    g, y, xin = (rt.to_device(r.standard_normal(n).astype(np.float32)) for _ in range(3))
    x, gamma, mean, rstd, dy, res = ln_inputs(rows, cols, seed)
    a, b = rt.to_device(r.standard_normal(M * K).astype(np.float16)), rt.to_device(r.standard_normal(N * K).astype(np.float16))
    resmm = rt.to_device(r.standard_normal(M * N).astype(np.float32))
    pass_grid = blocks_for(segs * cols, 128)
    calls = [("column_sum_scale", lambda o: half_kernel("column_sum_scale").launch(pass_grid, 128, u32(rows), u32(cols), f32(0.5), xin, *o),
              [4 * segs * cols])]
    for relu, gz in GRAD_VARIANTS:
        nbytes = [2 * n] + [4 * n] * gz + [4 * segs * cols]
        calls.append((grad_names(relu, gz), lambda o, relu=relu, gz=gz: half_kernel(grad_names(relu, gz)).launch(
            pass_grid, 128, u32(rows), u32(cols), f32(0.5), g, *([y] * relu), *o), nbytes))
    ln = (u32(rows), u32(cols), x, gamma, mean, rstd, dy)
    calls += [("layernorm_backward_dx", lambda o: half_kernel("layernorm_backward_dx").launch(blocks_for(rows, 256), 256, *ln, *o), [4 * n]),
              ("layernorm_backward_dx_res", lambda o: half_kernel("layernorm_backward_dx_res").launch(blocks_for(rows, 256), 256, *ln, res, *o),
               [4 * n]),
              ("layernorm_backward_res", lambda o: half_kernel("layernorm_backward_res").launch(blocks_for(rows, 256), 256, *ln, res, *o),
               [4 * n, 4 * n]),
              ("layernorm_param_grads", lambda o: half_kernel("layernorm_param_grads").launch(
                  pass_grid, 128, u32(rows), u32(cols), f32(0.25), f32(2.0), x, mean, rstd, dy, *o), [4 * segs * cols] * 2),
              ("matmul_half_nt_res", lambda o: half_kernel("matmul_half_nt_res").launch(
                  (blocks_for(N, 64), blocks_for(M, 64)), 128, u32(M), u32(N), u32(K), a, b, resmm, *o), [4 * M * N])]
    return calls


def read_all(bufs, sizes):
    return [rt.to_host(buf, np.uint8, size) for buf, size in zip(bufs, sizes)]


def test_backward_kernels_repeated_without_sync():
    """每个新 kernel 连发 100 次、各写各的输出、中间不同步:每次结果逐位相同。"""
    for name, launch, sizes in backward_kernel_calls(7):
        outs = [[rt.malloc(size) for size in sizes] for _ in range(100)]
        for o in outs:
            launch(o)
        first = read_all(outs[0], sizes)
        for o in outs[1:]:
            for got, want in zip(read_all(o, sizes), first):
                np.testing.assert_array_equal(got, want, err_msg=name)


def test_backward_kernels_write_every_output_byte():
    """输出拿缓存里带旧数据的 buffer(先整块填 0xFF,float、half 都是 NaN)和拿全新的(全 0)结果逐位相同:每个新 kernel
    都把输出写满了。确认拿到的正是那几块旧 buffer。"""
    for name, launch, sizes in backward_kernel_calls(8):
        fresh = [rt.to_device(np.zeros(size, np.uint8)) for size in sizes]
        launch(fresh)
        want = read_all(fresh, sizes)
        rt.empty_cache()
        old = [rt.to_device(np.full(size, 0xFF, np.uint8)) for size in sizes]
        ids = [buf._mtl for buf in old]
        del old   # 进缓存
        bufs = [rt.malloc(size) for size in sizes]
        assert sorted(id(buf._mtl) for buf in bufs) == sorted(id(i) for i in ids), name
        launch(bufs)
        for got, w in zip(read_all(bufs, sizes), want):
            np.testing.assert_array_equal(got, w, err_msg=name)


# ---------------------------------------------------------------- 第 3 层

@pytest.mark.parametrize("rows,cols", [(r, c) for r in (1, 17, 256, 257, 300, 4111) for c in (1, 3, 129)]
                         + [(65537, 1), (65537, 3)])   # 三轮的情况 1、3 列就够了
def test_layer3_column_sum(rows, cols, launches):
    """layer3_half.column_sum 一轮轮做到只剩一段(65537 行要 3 轮):小整数时和 numpy 精确相等;随机 float 时和
    layer3_blas.column_sum 逐位相同,fast = False 也一样;scale 只乘在最后一轮,逐位等于 blas 的结果乘 scale。
    fast 时只发 column_sum_scale;fast = False 时只有乘 scale 的最后一轮发 column_sum_scale,其余是 column_sum。"""
    r = np.random.default_rng(rows + cols)
    I = r.integers(-8, 9, (rows, cols)).astype(np.float32)
    np.testing.assert_array_equal(blas.download(lh.column_sum(blas.upload(I), rows, cols), np.float32, cols), I.sum(axis=0))
    x = blas.upload(r.standard_normal((rows, cols)).astype(np.float32))
    want = blas.download(blas.column_sum(x, rows, cols), np.float32, cols)
    rounds = 1 if rows <= 256 else 2 if rows <= 65536 else 3
    for fast in (True, False):
        for s in (1.0, 2.0 ** -14):
            launches.clear()
            got = blas.download(lh.column_sum(x, rows, cols, s, fast), np.float32, cols)
            assert_bitwise(got, want * f32(s))
            names = [name for name, _ in launches]
            if fast:
                assert names == ["column_sum_scale"] * rounds
            else:
                assert names == ["column_sum"] * (rounds - 1) + ["column_sum_scale" if s != 1.0 else "column_sum"]


def test_layer3_scale_lands_on_the_last_round():
    """乘 scale 只在最后一轮:一列的第 0 行是 2¹¹⁴、第 256 行是 -2¹¹⁴(两段),scale = 2¹⁴。先加完再乘是 0;要是在第一轮就乘,
    两段的部分和各自溢出成 ±inf,加起来是 NaN。Linear 反向的那一遍(linear_grad)同样只在最后一轮乘。
    (梯度缩放用的是 2⁻¹⁴,乘早了是部分和掉进 float 的非规格化区、末位不同;这里用溢出,不依赖 GPU 怎么处理非规格化数。)"""
    rows, cols = 300, 2
    X = np.zeros((rows, cols), np.float32)
    X[0, 0], X[256, 0] = 2.0 ** 114, -(2.0 ** 114)
    X[:, 1] = 1.0
    x = blas.upload(X)
    for fast in (True, False):
        got = blas.download(lh.column_sum(x, rows, cols, 2.0 ** 14, fast), np.float32, cols)
        np.testing.assert_array_equal(got, [0.0, 300.0 * 2 ** 14])
    _, _, db = lh.linear_grad(x, rows, cols, scale=2.0 ** 14)
    np.testing.assert_array_equal(blas.download(db, np.float32, cols), [0.0, 300.0 * 2 ** 14])


@pytest.mark.parametrize("rows,cols", [(1, 1), (17, 33), (300, 81), (4111, 129)])
@pytest.mark.parametrize("relu,gz", GRAD_VARIANTS)
@pytest.mark.parametrize("fast", [False, True])
def test_layer3_linear_grad(rows, cols, relu, gz, fast, launches):
    """layer3_half.linear_grad 和不并的做法(relu_backward、to_half、layer3_blas.column_sum,再 scale)逐位相同:g16、gz、db。
    第一遍之后的几轮照旧(fast 时 column_sum_scale,否则 column_sum)。只有一段时 scale 直接乘在第一遍里。"""
    r = np.random.default_rng(rows * cols)
    G, Y = r.standard_normal((rows, cols)).astype(np.float32), r.standard_normal((rows, cols)).astype(np.float32)
    g, y = blas.upload(G), blas.upload(Y)
    n = rows * cols
    gz_ref = blas.relu_backward(g, y, n) if relu else g
    for s in (1.0, 2.0 ** -14):
        launches.clear()
        g16, gz_out, db = lh.linear_grad(g, rows, cols, y=y if relu else None, write_gz=gz, scale=s, fast=fast)
        names = [name for name, _ in launches]
        assert names[0] == grad_names(relu, gz) and len(names) == (1 if rows <= 256 else 2)
        assert_bitwise(blas.download(g16, np.float16, n), blas.download(lh.to_half(gz_ref, n), np.float16, n))
        assert_bitwise(blas.download(db, np.float32, cols), blas.download(blas.column_sum(gz_ref, rows, cols), np.float32, cols) * f32(s))
        assert (gz_out is None) == (not gz)
        if gz:
            assert_bitwise(blas.download(gz_out, np.float32, n), blas.download(gz_ref, np.float32, n))
    with pytest.raises(ValueError, match="不带 relu"):
        lh.linear_grad(g, rows, cols, write_gz=True)


@pytest.mark.parametrize("rows,cols", [(1, 1), (17, 33), (300, 128), (4111, 7)])
@pytest.mark.parametrize("fuse", [False, True])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("with_res", [False, True])
def test_layer3_layer_norm_backward(rows, cols, fuse, fast, with_res, launches):
    """layer3_half.layer_norm_backward 和 layer3_transformer.layer_norm_backward(再 add 残差、再各自 scale)逐位相同。
    fuse 时不发写 dy·x̂ 的 layernorm_backward(_res),发 layernorm_backward_dx(_res) 和 layernorm_param_grads。"""
    from opencuda import layer3_transformer as lt
    x, gamma, mean, rstd, dy, res = ln_inputs(rows, cols, 5)
    n = rows * cols
    want = lt.layer_norm_backward(x, gamma, mean, rstd, dy, rows, cols)
    launches.clear()
    got = lh.layer_norm_backward(x, gamma, mean, rstd, dy, rows, cols, 2.0 ** -14, 0.5, fuse=fuse, fast=fast,
                                 residual=res if with_res else None)
    names = [name for name, _ in launches]
    writes_xhat = {"layernorm_backward", "layernorm_backward_res"} & set(names)   # 写出 dy·x̂ 的那两个
    assert bool(writes_xhat) == (not fuse) and ("layernorm_param_grads" in names) == fuse
    want_dx = blas.add(res, want[0], n) if with_res else want[0]
    assert_bitwise(blas.download(got[0], np.float32, n), blas.download(want_dx, np.float32, n))
    assert_bitwise(blas.download(got[1], np.float32, cols), blas.download(want[1], np.float32, cols) * f32(2.0 ** -14))
    assert_bitwise(blas.download(got[2], np.float32, cols), blas.download(want[2], np.float32, cols) * f32(0.5))


def test_layer3_matmul_residual():
    """layer3_half.matmul 带 residual:和不带的结果再 add(residual, ·) 逐位相同;只收 batch 1、只转置 B、不拆 K 的形状,
    residual 大小不对报错。"""
    M, N, K = 150, 70, 37
    A, Bt = rand(M, K).astype(np.float16), rand(N, K).astype(np.float16)
    a, b, res = rt.to_device(A), rt.to_device(Bt), blas.upload(rand(M, N))
    got = lh.matmul(a, b, 1, M, N, K, trans_b=True, residual=res)
    want = blas.add(res, lh.matmul(a, b, 1, M, N, K, trans_b=True), M * N)
    assert_bitwise(blas.download(got, np.float32, M * N), blas.download(want, np.float32, M * N))
    for kwargs in (dict(trans_b=False), dict(trans_b=True, trans_a=True)):
        with pytest.raises(ValueError, match="residual"):
            lh.matmul(a, b, 1, M, N, K, residual=res, **kwargs)
    with pytest.raises(ValueError, match="residual 应该有"):
        lh.matmul(a, b, 1, M, N, K, trans_b=True, residual=blas.upload(rand(M * N - 1)))


# ---------------------------------------------------------------- 第 4 层:每个开关真的起作用、开不开逐位相同

@pytest.fixture
def switches(monkeypatch):
    """set(on) 把六个开关设成「on 里的开、其余关」;测试结束自动换回(monkeypatch)。"""
    def set_on(on):
        for name in SWITCHES:
            monkeypatch.setattr(half, name, name in on)
    return set_on


SWITCH_GPT = dict(vocab=67, context=48, width=64, heads=4, layers=2)   # batch 8 → 384 行(两段);每个 dW 都拆 K


def backward_once(on, set_on, launches, seed=0):
    """SWITCH_GPT 前向、反向一次(half,带缩放),返回 (反向发的 kernel 名, 每个参数的梯度)。"""
    set_on(on)
    model = GPT(**SWITCH_GPT, seed=seed)
    randomize(model, seed=seed + 1)
    r = np.random.default_rng(seed)
    idx = r.integers(0, SWITCH_GPT["vocab"], (8, SWITCH_GPT["context"]))
    labels = Tensor.from_numpy(r.integers(0, SWITCH_GPT["vocab"], 8 * SWITCH_GPT["context"]).astype(np.uint32))
    loss = cross_entropy(model(idx), labels)
    launches.clear()
    loss.backward()
    return [name for name, _ in launches], [p.grad.numpy() for p in model.parameters()]


@pytest.mark.parametrize("switch", SWITCHES)
def test_each_switch_changes_the_kernels_and_not_the_numbers(switch, half_mode, switches, launches):
    """每个开关:只开它、和全关比,反向发的 kernel 按这个开关该有的样子变了(开关失灵、什么都没做的话,只比数值看不出来),
    每个参数的梯度逐位相同;全开、和只关掉它比,梯度也逐位相同。SWITCH_GPT 的每个 dW 都拆 K、行数 384 要两轮求和。
    (全开时 FAST_COLSUM 在这些形状上已经没有活干:第一轮都并进了 linear_grad、layernorm_param_grads,最后一轮都要乘 1/S。)"""
    layers, n_params = SWITCH_GPT["layers"], 16 * SWITCH_GPT["layers"] + 6
    alone, none = backward_once({switch}, switches, launches), backward_once(set(), switches, launches)
    for a, b in zip(alone[1], none[1]):
        assert_bitwise(a, b)
    for a, b in zip(backward_once(set(SWITCHES), switches, launches)[1],
                    backward_once(set(SWITCHES) - {switch}, switches, launches)[1]):
        assert_bitwise(a, b)
    names_on, names_off = alone[0], none[0]
    if switch == "FUSE_GRAD":      # Linear 反向不再单独 relu_backward、转 half(每层 6 个 Linear,加上 head)
        assert "relu_backward" not in names_on and names_off.count("relu_backward") == layers
        assert names_on.count("linear_grad_relu") == layers and names_on.count("linear_grad") == 5 * layers + 1
        assert names_off.count("float_to_half") - names_on.count("float_to_half") == 6 * layers + 1
    elif switch == "FOLD_UNSCALE":  # 每个参数只收到一份梯度、每个 dW 都拆 K:一次 scale 都不发
        assert "scale" not in names_on and names_off.count("scale") == n_params
    elif switch == "REUSE_HALF":   # 反向不再给参数(6 个 W/层、head 的 W)和词嵌入的 one-hot 现转 half
        assert names_off.count("float_to_half") - names_on.count("float_to_half") == 6 * layers + 2
    elif switch == "FUSE_LN_GRAD":
        assert "layernorm_backward" not in names_on and names_off.count("layernorm_backward") == 2 * layers + 1
        assert names_on.count("layernorm_param_grads") == 2 * layers + 1
    elif switch == "FAST_COLSUM":
        assert "column_sum" not in names_on and "column_sum" in names_off
    elif switch == "ABSORB_ADD":   # 每层 4 处汇合(两处残差、q/k/v 的输入两次)
        assert "add" not in names_on and names_off.count("add") == 4 * layers
        assert names_on.count("layernorm_backward_res") == 2 * layers and names_on.count("matmul_half_nt_res") == 2 * layers


def test_all_switches_off_is_the_old_backward(half_mode, switches, launches):
    """六个开关全关时,反向发的 kernel 和全开时的梯度一样(逐位),而且一个新 kernel 都不发(就是以前的做法)。"""
    names, grads = backward_once(set(), switches, launches)
    new = {"column_sum_scale", "linear_grad", "linear_grad_relu", "linear_grad_relu_gz", "layernorm_param_grads",
           "layernorm_backward_dx", "layernorm_backward_dx_res", "layernorm_backward_res", "matmul_half_nt_res"}
    assert not new & set(names)
    for a, b in zip(grads, backward_once(set(SWITCHES), switches, launches)[1]):
        assert_bitwise(a, b)


def test_switches_training_bitwise(half_mode, switches):
    """MID 上训练 20 步(384 行、每次矩阵乘好几块):六个开关全关、全开、每个单独开,每一步的 loss 和最后的每个参数逐位相同。
    (开发时另在 S、M 配置上训练 200 步、L 配置 40 步,和改动前的代码逐位比过。)"""
    switches(set())
    base = train(20, MID, seed=6)
    for on in [set(SWITCHES)] + [{s} for s in SWITCHES]:
        switches(on)
        other = train(20, MID, seed=6)
        assert other[0] == base[0], on
        for a, b in zip(other[1], base[1]):
            assert_bitwise(a, b)


def test_shared_parameter_is_summed_then_unscaled(half_mode, switches, launches):
    """同一个 Linear 用两次(参数各收到两份梯度):backward() 先把两份相加、再乘 1/S(和以前一样);开不开 FOLD_UNSCALE、
    ABSORB_ADD 逐位相同。这时 W、b 都不交给闭包缩放,还是单独 scale 两次。"""
    layer = Linear(16, 16, np.random.default_rng(1))
    X = rand(48, 16)
    results = []
    for on in (set(), set(SWITCHES)):
        switches(on)
        x = Tensor.from_numpy(X, requires_grad=True)
        y = linear(layer, linear(layer, x, relu=True))
        loss = cross_entropy(y, Tensor.from_numpy(np.arange(48, dtype=np.uint32) % 16))
        launches.clear()
        loss.backward()
        results.append([t.grad.numpy() for t in (x, layer.weight, layer.bias)])
        # 两种做法都是 3 次 scale:W、b 两份相加后由 backward() 乘;x 只有一份,开 FOLD_UNSCALE 时由闭包单独乘(dx 不是求和)
        assert [name for name, _ in launches].count("scale") == 3
    for a, b in zip(*results):
        assert_bitwise(a, b)


def test_leaf_twice_in_one_node(half_mode, switches):
    """同一个叶子在一个运算的输入里出现两次(W @ W),而且 W 之前已经从别的路收到了梯度(先处理的 add):这个节点不拿
    pending(否则两项都会把已有的那份加一遍,后一项再把前一项盖掉),也不交给闭包缩放;开不开开关逐位相同。"""
    from opencuda.layer4_transformer import add
    W0 = rand(16, 16)
    grads = []
    for on in (set(), set(SWITCHES)):
        switches(on)
        W = Tensor.from_numpy(W0, requires_grad=True)
        cross_entropy(add(matmul(W, W), W), Tensor.from_numpy(np.arange(16, dtype=np.uint32))).backward()
        grads.append(W.grad.numpy())
    assert_bitwise(grads[0], grads[1])


def test_pending_through_matmul_and_layer_norm(half_mode, switches):
    """pending(已经收到的梯度)交给认提示的闭包时,每一路都要加上:x 喂给两个矩阵乘(第二个处理的那个拿到 x 的 pending),
    同一个 LayerNorm 用两次(γ、β 第二次拿到 pending)。开不开开关逐位相同。"""
    from opencuda.layer4_transformer import LayerNorm, add
    X, W1, W2 = rand(48, 16), rand(16, 16), rand(16, 16)
    grads = []
    for on in (set(), set(SWITCHES)):
        switches(on)
        x = Tensor.from_numpy(X, requires_grad=True)
        w1, w2 = Tensor.from_numpy(W1, requires_grad=True), Tensor.from_numpy(W2, requires_grad=True)
        ln = LayerNorm(16)
        h = add(matmul(ln(x), w1), matmul(x, w2))
        cross_entropy(ln(h), Tensor.from_numpy(np.arange(48, dtype=np.uint32) % 16)).backward()
        grads.append([t.grad.numpy() for t in (x, w1, w2, ln.gamma, ln.beta)])
    for a, b in zip(*grads):
        assert_bitwise(a, b)


def test_unsplit_weight_grad_still_unscaled(half_mode, switches, launches):
    """输出超过 48 块、不拆 K 的 dW(大配置的 fc、out 就是这样):FOLD_UNSCALE 开着时由闭包单独乘一次 1/S(一次 scale),
    和关着时(backward() 乘)逐位相同。"""
    X, W0 = rand(16, 64), rand(64, 3136) * np.float32(0.1)
    results = []
    for on in (set(), set(SWITCHES)):
        switches(on)
        x, W = Tensor.from_numpy(X), Tensor.from_numpy(W0, requires_grad=True)
        loss = cross_entropy(matmul(x, W), Tensor.from_numpy(np.arange(16, dtype=np.uint32)))
        launches.clear()
        loss.backward()
        names = [name for name, _ in launches]
        assert names.count("scale") == 1 and [g for n, g in launches if n == "matmul_half_tn"][0][2] == 1
        results.append(W.grad.numpy())
    assert_bitwise(results[0], results[1])
