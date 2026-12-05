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
5. 注意力合成一个节点(第 5 版):见那一节开头。
6. 少发 launch(第 6 版:*_once、*_x4,layer4_half 的 COLSUM_ONE_LAUNCH、BATCH_NODE_GRADS):新 kernel 和它们取代的做法逐位比、
   小整数时和 numpy 比,段数 1 到 256,哨兵尾巴、grid 多发一组、没用到的槽位不许碰、连发 100 次、缓存里的旧 buffer;第 3 层什么
   时候一次做完、什么时候退回;两个开关真的改变了发射的 kernel、开不开逐位相同;注意力节点的各种接法开、关都和不合并的比。
7. 只存 half 的中间量(第 7 版:layer4_half 的 HALF_P、FUSE_MLP、HALF_DC、HALF_DQKV,打开会改变数值的末几位):新 kernel 和「在同样
   位置舍入成 half 的参照」逐位比、和 float64 按舍入推出来的界比;每个开关只改了该改的那几个数(其余逐位相同),改了的等于同样位置
   舍入的参照或在界里;MLP 节点的各种接法;整个 GPT 和 MLX 比(第 3 节那个测试的 v7_on)。前几节那些「逐位相同」的测试在第 7 版的
   开关关着时跑(v7_off),它们钉的是前几版的性质。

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


V7_SWITCHES = ("HALF_P", "FUSE_MLP", "HALF_DC", "HALF_DQKV")   # 第 7 版(只存 half 的中间量)在 layer4_half 上的开关,测试见第 7 节


def v7_off(monkeypatch):
    """把第 7 版的四个开关关掉(测试结束由 monkeypatch 换回)。第 7 版打开会改变数值的末几位,所以前几版那些「合并和不合并逐位
    相同」「开关开不开逐位相同」「数 kernel」的测试要在关着时跑:它们钉的是前几版的性质,第 7 版的性质另有测试(第 7 节)。"""
    for name in V7_SWITCHES:
        monkeypatch.setattr(half, name, False)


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

def mlx_gpt_loss(mx, params, idx, targets, heads, layers, mm, v7=None):
    """和 test_transformer 的参照同样的结构,只是所有矩阵乘(含词嵌入的 one-hot 乘表)都交给 mm(a, b, transpose_b)。
    v7(第 7 版多出来的舍入,见 half_v7)给了的话,q、k、v、fc 四个 Linear 交给 v7["linear"],fc 之后的 relu 交给 v7["relu"],
    注意力的 softmax 交给 v7["softmax"](scale)。"""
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

        def linear_v7(z, W, b):   # q、k、v、fc:第 7 版时 bias 的梯度由舍入成 half 的梯度求和
            if v7 is None:
                return linear(z, W, b)
            return v7["linear"](z.reshape(batch * T, -1), W, b).reshape(batch, T, -1)
        relu = (lambda z: mx.maximum(z, 0.0)) if v7 is None else v7["relu"]
        softmax = (lambda z, scale: mlx_causal_softmax(mx, z, scale)) if v7 is None else v7["softmax"]
        hh = mlx_layer_norm(mx, x, g1, b1)
        q, k, v = (linear_v7(hh, W, b).reshape(batch, T, heads, D).transpose(0, 2, 1, 3).reshape(batch * heads, T, D)
                   for W, b in ((Wq, bq), (Wk, bk), (Wv, bv)))
        att = softmax(mm(q, k, True), 1.0 / math.sqrt(D))
        y = mm(att, v).reshape(batch, heads, T, D).transpose(0, 2, 1, 3).reshape(batch, T, C)
        x = x + linear(y, Wo, bo)
        x = x + linear(relu(linear_v7(mlx_layer_norm(mx, x, g2, b2), W1, c1)), W2, c2)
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


def half_v7(mx, S):
    """第 7 版(layer4_half 的 HALF_P、FUSE_MLP、HALF_DC、HALF_DQKV)多出来的三处舍入,给 mlx_gpt_loss 的 v7 参数:
    * linear(z, W, b):q、k、v、fc 四个 Linear。前向同 half_mm;反向的上游梯度 c 照 half_mm 舍入(r(S·c)/S),bias 的梯度也由
      这份舍入过的 c 求和(实现里 bias 梯度由只存 half 的梯度按列求和;不合并时由 float 的梯度求和,也就是 Σ c)。
    * relu:反向的掩码是 r(y) > 0(y 是 relu 的输出;实现里 fc 的输出只存 half)。
    * softmax(x, scale):反向的 y 是 r(y)(实现里前向只存 half 的权重 P16):dS = scale·r(y)·(c - Σ r(y)·c)。
    其余全是 float64。"""
    def r(z):
        return z.astype(mx.float16).astype(mx.float64)

    @mx.custom_function
    def linear(z, W, b):
        return r(z) @ r(W) + b

    @linear.vjp
    def linear_vjp(primals, c, out):
        z, W, b = primals
        c = r(c * S) / S
        return c @ mx.swapaxes(r(W), -1, -2), mx.swapaxes(r(z), -1, -2) @ c, mx.sum(c, axis=0)

    @mx.custom_function
    def relu(z):
        return mx.maximum(z, 0.0)

    @relu.vjp
    def relu_vjp(z, c, out):
        return c * (r(out) > 0)

    softmaxes = {}

    def softmax(x, scale):
        if scale not in softmaxes:
            @mx.custom_function
            def f(x):
                return mlx_causal_softmax(mx, x, scale)

            @f.vjp
            def f_vjp(x, c, out):
                y = r(out)
                return scale * y * (c - mx.sum(y * c, axis=-1, keepdims=True))
            softmaxes[scale] = f
        return softmaxes[scale](x)
    return {"linear": linear, "relu": relu, "softmax": softmax}


@pytest.mark.parametrize("v7", [False, True], ids=["v7_off", "v7_on"])
def test_gpt_matches_mlx_with_and_without_half(v7, launches, monkeypatch):
    """开关关着、开着,整个小 GPT 的 loss 和每个参数的梯度都和 MLX(float64)比。误差都是 max|差|/max|参照|。
    第 7 版(只存 half 的中间量,改变数值的末几位)关着、开着各比一次:开着时「在同样的地方舍入成 half」的参照多三处(half_v7:
    softmax 反向的 y、relu 的掩码、q/k/v/fc 的 bias 梯度由舍入过的梯度求和),判据不变(下面的 2D + ε;D 由两个参照算出来,
    多舍入几处 D 自然跟着变)。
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
    if not v7:
        v7_off(monkeypatch)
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
            names = [name for name, _ in launches]
            assert ("linear_half_bias_relu_h16only" if v7 else "linear_half_bias_relu_h16") in names
            assert (1, 1, 8) in [grid for name, grid in launches if name == "matmul_half_tn"]
            if v7:   # 第 7 版的几个 kernel 真的走到了
                assert {"attention_softmax_backward_y16", "matmul_half_nt_relu16_h16only", "attention_tn_h16only"} <= set(names)
        return loss.item(), [p.grad.numpy() for p in params]

    def theirs(mm, extra=None):
        with mx.stream(mx.cpu):
            loss, grads = mx.value_and_grad(lambda ps: mlx_gpt_loss(
                mx, ps, mx.array(idx), mx.array(targets), GPT_SMALL["heads"], GPT_SMALL["layers"], mm, extra))(
                [mx.array(p.numpy(), dtype=mx.float64) for p in params])
        return loss.item(), [np.array(g) for g in grads]

    def errors(a, b):
        (la, ga), (lb, gb) = a, b
        es = [scaled_error(x, y) for p, x, y in zip(params, ga, gb) if id(p) not in key_biases]
        return abs(la - lb) / abs(lb), max(es)
    plain = theirs(lambda a, b, transpose_b=False: a @ (mx.swapaxes(b, -1, -2) if transpose_b else b))
    rounded = theirs(half_mm(mx, half.LOSS_SCALE), half_v7(mx, half.LOSS_SCALE) if v7 else None)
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
    monkeypatch.setattr(half, "FUSE_ATTENTION", False)   # 数的是第 3 版的 kernel;第 5 版的开关另有测试
    monkeypatch.setattr(half, "LN_HALF_COPY", False)
    v7_off(monkeypatch)                                   # 第 7 版的 MLP 节点也关掉(同上)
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
    拆不拆 K 各比一次:拆 K 会改变数值,两边要在同样的拆法下比。第 7 版的开关关掉(见 v7_off)。"""
    v7_off(monkeypatch)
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
V6_SWITCHES = ("COLSUM_ONE_LAUNCH", "BATCH_NODE_GRADS")   # 第 6 版(少发 launch)在 layer4_half 上的开关,测试见最后一节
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
    """set(on) 把六个开关设成「on 里的开、其余关」;测试结束自动换回(monkeypatch)。第 5 版的开关(注意力合成一个节点、
    LayerNorm 写 half 副本)在这里一律关掉:这一节数的是第 4 版的 kernel,第 5 版另有测试(V5_SWITCHES 那一节)。"""
    monkeypatch.setattr(half, "FUSE_ATTENTION", False)
    monkeypatch.setattr(half, "LN_HALF_COPY", False)
    for name in V6_SWITCHES:   # 第 6 版的开关(少发 launch)也关掉:这一节数的是第 4 版的 kernel,第 6 版另有测试
        monkeypatch.setattr(half, name, False)
    v7_off(monkeypatch)        # 第 7 版的也关掉(同上;FUSE_MLP 开着时 MLP 不再是两个 Linear)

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


# ================================================================== 5. 注意力合成一个节点(第 5 版,half.metal 的最后几节)
# 每个新 kernel 和它取代的那串旧 kernel(permute0213、matmul_half_*、causal_softmax_*、layernorm_forward、float_to_half、
# linear_half_bias、matmul_half_nt_res 的链)逐位比,输入里夹 NaN、±inf、±0;形状含 B = 1、T = 1、17、63、65、257(跨过 64 和
# 256 的边)、D = 5、7、64、65、H = 3;grid 每一维多发一块,输出整块先填哨兵、后面再带尾巴;写进 [B·T × C] 的那几个另外只发
# 一组,查别的头的列、别的行一个都没被动。第 3 层:连发 100 次结果一样,输出拿缓存里带旧数据的 buffer 也一样。
# 第 4 层:五个开关各自真的改变了发的 kernel、开不开逐位相同(GPT 的梯度、训练 20 步);节点本身和不合并的那一串运算比:
# 参数用了两次、residual 就是 h、residual / h / 某个参数不要梯度、h 另有用处(pending)、no_grad()、在 half 下建图换后端再反向。

V5_SWITCHES = ("FUSE_ATTENTION", "LN_HALF_COPY", "FUSE_QKV", "FUSE_SCORES", "FUSE_DX")
ATTN_SHAPES = [(1, 1, 1, 1), (1, 3, 17, 5), (2, 3, 17, 64), (1, 2, 65, 65), (2, 1, 64, 64), (1, 3, 63, 7),
               (1, 1, 257, 33), (2, 2, 129, 5), (1, 2, 256, 64)]   # (B, H, T, D)
ATTN_IDS = ["B%dH%dT%dD%d" % s for s in ATTN_SHAPES]


def half_specials(shape, seed, amp=0.5):
    """half 的随机数(标准正态乘 amp),夹几个 NaN、±inf、±0。"""
    r = np.random.default_rng(seed)
    x = (r.standard_normal(shape) * amp).astype(np.float16)
    flat = x.reshape(-1)
    k = min(flat.size, 5)
    flat[r.choice(flat.size, size=k, replace=False)] = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0], np.float16)[:k]
    return x


def float_specials(shape, seed, amp=1.0):
    r = np.random.default_rng(seed)
    x = (r.standard_normal(shape) * amp).astype(np.float32)
    flat = x.reshape(-1)
    k = min(flat.size, 5)
    flat[r.choice(flat.size, size=k, replace=False)] = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0], np.float32)[:k]
    return x


def to_heads(buf, B, T, H, D):
    """旧做法的拆头:[B·T × C] 的 float → (B·H, T, D)(layer3_transformer.permute0213,和 split_heads 一样)。"""
    from opencuda import layer3_transformer as lt
    return lt.permute0213(buf, B, T, H, D)


def from_heads(buf, B, T, H, D):
    """旧做法的并头:(B·H, T, D) → [B·T × C](merge_heads)。"""
    from opencuda import layer3_transformer as lt
    return lt.permute0213(buf, B, H, T, D)


def attn_inputs(B, H, T, D, seed):
    """一组注意力的输入:q、k 是 float 的 [B·T × C](旧做法从 float 拆头、再转 half;新做法整块转 half),P 是 (n, T, T) 的 half。"""
    n, C = B * H, H * D
    q = rt.to_device(float_specials((B * T, C), seed))
    k = rt.to_device(float_specials((B * T, C), seed + 1))
    p = rt.to_device(half_specials((n, T, T), seed + 2))
    return q, k, p


def mixed_sentinel(count, tail, half_out):
    return half_with_tail(count, tail) if half_out else out_with_tail(count, tail)


def host(buf, count, half_out=False):
    return rt.to_host(buf, np.float16 if half_out else np.float32, count)


@pytest.mark.parametrize("B,H,T,D", ATTN_SHAPES, ids=ATTN_IDS)
def test_attention_nt_kernel(B, H, T, D):
    """attention_nt(直接在 [B·T × C] 上按头取子矩阵):和旧做法「拆头(permute0213)→ 转 half → matmul_half_nt」逐位相同。
    grid 每一维多发一块,输出先整块填哨兵、后面带尾巴。"""
    n, C = B * H, H * D
    q, k, _ = attn_inputs(B, H, T, D, B + H + T + D)
    want = lh.matmul(lh.to_half(to_heads(q, B, T, H, D), B * T * C), lh.to_half(to_heads(k, B, T, H, D), B * T * C),
                     n, T, T, D, trans_b=True)
    tail = 64 * T + 128
    c = out_with_tail(n * T * T, tail)
    half_kernel("attention_nt").launch((blocks_for(T, 64) + 1, blocks_for(T, 64) + 1, n + 1), 128, u32(n), u32(H), u32(T),
                                       u32(D), lh.to_half(q, B * T * C), lh.to_half(k, B * T * C), c)
    assert_tail_untouched(c, n * T * T, tail)
    assert_bitwise(host(c, n * T * T), host(want, n * T * T))


@pytest.mark.parametrize("B,H,T,D", ATTN_SHAPES, ids=ATTN_IDS)
@pytest.mark.parametrize("name", ["attention_nn", "attention_tn", "attention_nn_h16only", "attention_tn_h16only"])
def test_attention_mix_kernels(name, B, H, T, D):
    """attention_nn / tn / nn_h16only:op(P_g)·V_g 直接写进 [B·T × C](并头之后的位置)。和旧做法「拆头 → 转 half →
    matmul_half_nn/tn → 并头(→ 转 half)」逐位相同。grid 多发一块、哨兵尾巴;另外只发第 0 组(grid 的第三维是 1):
    除了第 0 组的那 T 行 D 列,整块(别的头的列、别的序列的行)都还是哨兵,也就是没有写到子矩阵外面去。
    attention_tn_h16only 是第 7 版的(反向的 dV、dK 只写 half),和 float64 的比较另见 test_attention_tn_h16only_against_numpy。"""
    n, C, rows = B * H, H * D, B * T
    half_out, ta = name.endswith("h16only"), name.startswith("attention_tn")
    _, v, p = attn_inputs(B, H, T, D, 3 * (B + H + T + D))
    v16 = lh.to_half(v, rows * C)
    old = from_heads(lh.matmul(p, lh.to_half(to_heads(v, B, T, H, D), rows * C), n, T, D, T, trans_a=ta), B, T, H, D)
    want = host(lh.to_half(old, rows * C) if half_out else old, rows * C, half_out)
    tail = 64 * C + 128
    kernel = half_kernel(name)
    out = mixed_sentinel(rows * C, tail, half_out)
    kernel.launch((blocks_for(D, 64) + 1, blocks_for(T, 64) + 1, n + 1), 128, u32(n), u32(H), u32(T), u32(D), p, v16, out)
    got = host(out, rows * C + tail, half_out)
    assert_bitwise(got[:rows * C], want)
    sentinel = HALF_SENTINEL if half_out else SENTINEL
    assert np.all(got[rows * C:] == sentinel)
    out = mixed_sentinel(rows * C, tail, half_out)
    kernel.launch((blocks_for(D, 64), blocks_for(T, 64), 1), 128, u32(n), u32(H), u32(T), u32(D), p, v16, out)
    got = host(out, rows * C + tail, half_out)
    mine = np.zeros(rows * C + tail, bool)
    mine[:rows * C].reshape(rows, C)[:T, :D] = True          # 第 0 组:第 0 条序列的 T 行、第 0 个头的 D 列
    assert_bitwise(got[mine], want.reshape(rows, C)[:T, :D].reshape(-1))
    assert np.all(got[~mine] == sentinel)


@pytest.mark.parametrize("rows,cols", [(1, 1), (17, 17), (63 * 2, 63), (65 * 3, 65), (257, 257), (300, 1)])
@pytest.mark.parametrize("amp", [1.0, 40.0])
def test_causal_softmax_half_kernels(rows, cols, amp):
    """causal_softmax_h16 / _h16only / causal_softmax_backward_h16only:和 attention.metal 的 causal_softmax_forward、
    causal_softmax_backward(再 float_to_half)逐位相同。值域放大到 40 倍(exp 溢出、下溢都有),夹 NaN、±inf、±0。
    grid 多发一个 block,所有输出带哨兵尾巴。"""
    from opencuda import layer3_transformer as lt
    x, dy = rt.to_device(float_specials((rows, cols), rows, amp)), rt.to_device(float_specials((rows, cols), cols, amp))
    scale = 0.125
    y_old = lt.causal_softmax(x, rows, cols, scale)
    want_y, want_y16 = host(y_old, rows * cols), host(lh.to_half(y_old, rows * cols), rows * cols, True)
    want_dx16 = host(lh.to_half(lt.causal_softmax_backward(y_old, dy, rows, cols, scale), rows * cols), rows * cols, True)
    n, tail, grid = rows * cols, 256, blocks_for(rows, 256) + 1
    y, y16 = out_with_tail(n, tail), half_with_tail(n, tail)
    half_kernel("causal_softmax_h16").launch(grid, 256, u32(rows), u32(cols), f32(scale), x, y, y16)
    assert_tail_untouched(y, n, tail)
    assert_half_tail(y16, n, tail)
    assert_bitwise(host(y, n), want_y)
    assert_bitwise(host(y16, n, True), want_y16)
    y16 = half_with_tail(n, tail)
    half_kernel("causal_softmax_h16only").launch(grid, 256, u32(rows), u32(cols), f32(scale), x, y16)
    assert_half_tail(y16, n, tail)
    assert_bitwise(host(y16, n, True), want_y16)
    dx16 = half_with_tail(n, tail)
    half_kernel("causal_softmax_backward_h16only").launch(grid, 256, u32(rows), u32(cols), f32(scale), y_old, dy, dx16)
    assert_half_tail(dx16, n, tail)
    assert_bitwise(host(dx16, n, True), want_dx16)


@pytest.mark.parametrize("B,H,T,D", ATTN_SHAPES, ids=ATTN_IDS)
@pytest.mark.parametrize("amp", [0.5, 8.0])
def test_attention_softmax_kernels(B, H, T, D, amp):
    """打分并进 softmax:attention_softmax(写 y、y16)、_h16only(只写 y16)和 attention_softmax_backward(只写 dS16),
    和分开做(attention_nt 写出打分、再 causal_softmax_h16 / causal_softmax_backward_h16only,上面两个测试已经和最旧的那串比过)
    逐位相同。amp = 8 时打分到上百、exp 在 float 里溢出和下溢都有;q、k、dO 里有 NaN、±inf。grid 每一维多发一块(x 也多发,
    多出来的那一列整组返回),输出带哨兵尾巴。"""
    n, C, rows = B * H, H * D, B * T
    r = np.random.default_rng(B * 1000 + T)
    q, k, do, v = (rt.to_device(half_specials((rows, C), seed, amp)) for seed in r.integers(0, 2 ** 31, 4))
    scale = 1.0 / math.sqrt(D)
    y_old, y16_old = lh.causal_softmax(lh.attention_scores(q, k, B, H, T, D), n * T, T, scale)
    ds_old = lh.causal_softmax_backward(y_old, lh.attention_scores(do, v, B, H, T, D), n * T, T, scale)
    m, tail = n * T * T, 64 * T + 128
    grid = (2, blocks_for(T, 64) + 1, n + 1)
    common = (u32(n), u32(H), u32(T), u32(D))
    y, y16 = out_with_tail(m, tail), half_with_tail(m, tail)
    half_kernel("attention_softmax").launch(grid, 128, *common, q, k, f32(scale), y, y16)
    assert_tail_untouched(y, m, tail)
    assert_half_tail(y16, m, tail)
    assert_bitwise(host(y, m), host(y_old, m))
    assert_bitwise(host(y16, m, True), host(y16_old, m, True))
    y16 = half_with_tail(m, tail)
    half_kernel("attention_softmax_h16only").launch(grid, 128, *common, q, k, f32(scale), y16)
    assert_half_tail(y16, m, tail)
    assert_bitwise(host(y16, m, True), host(y16_old, m, True))
    ds = half_with_tail(m, tail)
    half_kernel("attention_softmax_backward").launch(grid, 128, *common, do, v, f32(scale), y_old, ds)
    assert_half_tail(ds, m, tail)
    assert_bitwise(host(ds, m, True), host(ds_old, m, True))


@pytest.mark.parametrize("rows,cols", [(1, 1), (17, 33), (300, 128), (4111, 7), (257, 65)])
def test_layernorm_forward_h16_kernel(rows, cols):
    """layernorm_forward_h16:y、mean、rstd 和 layernorm.metal 的 layernorm_forward 逐位相同,y16 和 float_to_half(y) 逐位相同。
    x 的值域很宽(到 1e4、加一个大的平移),夹 NaN、±inf、±0。grid 多发一个 block,所有输出带哨兵尾巴。"""
    from opencuda import layer3_transformer as lt
    r = np.random.default_rng(rows + cols)
    X = float_specials((rows, cols), rows, 1e4) + np.float32(7.0)
    x, g, b = rt.to_device(X), rt.to_device(r.standard_normal(cols).astype(np.float32)), rt.to_device(r.standard_normal(cols).astype(np.float32))
    want = lt.layer_norm(x, g, b, rows, cols)
    n, tail = rows * cols, 256
    y, mean, rstd, y16 = out_with_tail(n, tail), out_with_tail(rows, tail), out_with_tail(rows, tail), half_with_tail(n, tail)
    half_kernel("layernorm_forward_h16").launch(blocks_for(rows, 256) + 1, 256, u32(rows), u32(cols), x, g, b, y, mean, rstd, y16)
    for buf, count, w in ((y, n, want[0]), (mean, rows, want[1]), (rstd, rows, want[2])):
        assert_tail_untouched(buf, count, tail)
        assert_bitwise(host(buf, count), host(w, count))
    assert_half_tail(y16, n, tail)
    assert_bitwise(host(y16, n, True), host(lh.to_half(want[0], n), n, True))


@pytest.mark.parametrize("M,N,K", [(1, 1, 1), (1, 81, 7), (333, 1, 65), (130, 70, 33), (64, 64, 64), (300, 517, 5)])
def test_half_only_linear_and_nt_kernels(M, N, K):
    """只写 half 的两个:linear_half_bias_h16only 和 linear_half_bias(再 float_to_half)逐位相同;
    matmul_half_nt_h16only 和 matmul_half_nt(再 float_to_half)逐位相同。linear_half_bias_h16only_x3 的每一套都和单独发一次
    linear_half_bias_h16only 逐位相同(grid 的第三维多发一套、什么都不写)。grid 多发一块,输出带哨兵尾巴。"""
    A, B, bias, _ = linear_inputs(M, N, K, seed=M + N + K)
    A[0, 0], B[-1, -1] = np.float16(np.inf), np.float16(np.nan)
    a, b, bb = rt.to_device(A), rt.to_device(B), rt.to_device(bias)
    n, tail = M * N, 64 * N + 128
    grid = (blocks_for(N, 64) + 1, blocks_for(M, 64) + 1)
    c16 = half_with_tail(n, tail)
    half_kernel("linear_half_bias_h16only").launch(grid, 128, u32(M), u32(N), u32(K), a, b, bb, c16)
    assert_half_tail(c16, n, tail)
    want = host(lh.to_half(lh.linear(a, b, M, N, K, bias=bb)[0], n), n, True)
    assert_bitwise(host(c16, n, True), want)
    Bs = [rt.to_device(linear_inputs(M, N, K, seed=s)[1]) for s in (1, 2)]
    biases = [rt.to_device(np.random.default_rng(s).standard_normal(N).astype(np.float32)) for s in (3, 4)]
    outs = [half_with_tail(n, tail) for _ in range(3)]
    half_kernel("linear_half_bias_h16only_x3").launch(grid + (4,), 128, u32(M), u32(N), u32(K), a, b, *Bs, bb, *biases, *outs)
    for out, bw, bi in zip(outs, [b] + Bs, [bb] + biases):
        assert_half_tail(out, n, tail)
        assert_bitwise(host(out, n, True), host(lh.linear(a, bw, M, N, K, bias=bi, float_out=False)[1], n, True))
    Bt = rt.to_device((np.random.default_rng(5).standard_normal(N * K) * 0.5).astype(np.float16))
    c16 = half_with_tail(n, tail)
    half_kernel("matmul_half_nt_h16only").launch(grid, 128, u32(M), u32(N), u32(K), a, Bt, c16)
    assert_half_tail(c16, n, tail)
    assert_bitwise(host(c16, n, True), host(lh.to_half(lh.matmul(a, Bt, 1, M, N, K, trans_b=True), n), n, True))


@pytest.mark.parametrize("M,N,K", [(1, 1, 1), (17, 5, 3), (130, 70, 33), (300, 517, 65), (4096, 128, 128)])
def test_matmul_half_nt_sum3_kernels(M, N, K):
    """matmul_half_nt_sum3[_res]:((res +) A0·B0ᵀ + A1·B1ᵀ) + A2·B2ᵀ,和一条链(matmul_half_nt、matmul_half_nt_res、
    matmul_half_nt_res)逐位相同。res 里夹 NaN、±inf、±0。grid 多发一块,输出带哨兵尾巴。"""
    r = np.random.default_rng(M * N + K)
    As = [rt.to_device((r.standard_normal(M * K) * 0.5).astype(np.float16)) for _ in range(3)]
    Bs = [rt.to_device((r.standard_normal(N * K) * 0.5).astype(np.float16)) for _ in range(3)]
    res = rt.to_device(float_specials(M * N, M + K))
    n, tail = M * N, 64 * N + 128
    grid = (blocks_for(N, 64) + 1, blocks_for(M, 64) + 1)
    for with_res in (False, True):
        chain = lh.matmul(As[0], Bs[0], 1, M, N, K, trans_b=True, residual=res if with_res else None)
        for a, b in zip(As[1:], Bs[1:]):
            chain = lh.matmul(a, b, 1, M, N, K, trans_b=True, residual=chain)
        c = out_with_tail(n, tail)
        half_kernel("matmul_half_nt_sum3" + "_res" * with_res).launch(grid, 128, u32(M), u32(N), u32(K), *As, *Bs,
                                                                         *([res] if with_res else []), c)
        assert_tail_untouched(c, n, tail)
        assert_bitwise(host(c, n), host(chain, n))


@pytest.mark.parametrize("n", [1, 1000, 70001])
def test_float_to_half_x4_kernel(n):
    """float_to_half_x4:四块各自和 float_to_half 逐位相同(值域到 1e5,超出 half 的变 ±inf,很小的变非规格化数)。
    grid 多发一个 block,四个输出都带哨兵尾巴。"""
    xs = [rt.to_device(float_specials(n, s + 10, 10.0 ** s)) for s in range(-6, 6, 3)]
    tail = 256
    ys = [half_with_tail(n, tail) for _ in range(4)]
    half_kernel("float_to_half_x4").launch(blocks_for(4 * n, 256) + 1, 256, u32(n), *xs, *ys)
    for x, y in zip(xs, ys):
        assert_half_tail(y, n, tail)
        assert_bitwise(host(y, n, True), host(lh.to_half(x, n), n, True))


def attention_kernel_calls(seed):
    """第 5 版每个新 kernel 经第 3 层的一次调用,返回 [(名字, 调用函数)]:调用函数返回输出 buffer 的列表。"""
    B, H, T, D = 2, 3, 70, 5
    n, C, rows = B * H, H * D, B * T
    r = np.random.default_rng(seed)
    hq, hk, hv, hd = (rt.to_device(half_specials((rows, C), int(s))) for s in r.integers(0, 2 ** 31, 4))
    p16 = rt.to_device(half_specials((n, T, T), seed + 7))
    xf = rt.to_device(float_specials((n * T, T), seed + 8, 4.0))
    y = lh.causal_softmax(xf, n * T, T, 0.3)[0]
    w = [rt.to_device((r.standard_normal(C * C) * 0.5).astype(np.float16)) for _ in range(3)]
    bias = [rt.to_device(r.standard_normal(C).astype(np.float32)) for _ in range(3)]
    gamma, beta = rt.to_device(r.standard_normal(C).astype(np.float32)), rt.to_device(r.standard_normal(C).astype(np.float32))
    xs = [rt.to_device(r.standard_normal(C * C).astype(np.float32)) for _ in range(4)]
    res = rt.to_device(r.standard_normal(rows * C).astype(np.float32))
    xr = rt.to_device(float_specials((rows, C), seed + 9))
    return [("attention_nt", lambda: [lh.attention_scores(hq, hk, B, H, T, D)]),
            ("attention_nn", lambda: [lh.attention_mix(p16, hv, B, H, T, D)]),
            ("attention_tn", lambda: [lh.attention_mix(p16, hv, B, H, T, D, trans_a=True)]),
            ("attention_nn_h16only", lambda: [lh.attention_mix(p16, hv, B, H, T, D, half_out=True)]),
            ("causal_softmax_h16", lambda: list(lh.causal_softmax(xf, n * T, T, 0.3))),
            ("causal_softmax_h16only", lambda: [lh.causal_softmax(xf, n * T, T, 0.3, keep_float=False)[1]]),
            ("causal_softmax_backward_h16only", lambda: [lh.causal_softmax_backward(y, xf, n * T, T, 0.3)]),
            ("attention_softmax", lambda: list(lh.attention_softmax(hq, hk, B, H, T, D, 0.3))),
            ("attention_softmax_h16only", lambda: [lh.attention_softmax(hq, hk, B, H, T, D, 0.3, keep_float=False)[1]]),
            ("attention_softmax_backward", lambda: [lh.attention_softmax_backward(hd, hv, y, B, H, T, D, 0.3)]),
            ("layernorm_forward_h16", lambda: list(lh.layer_norm(xr, gamma, beta, rows, C))),
            ("linear_half_bias_h16only", lambda: [lh.linear(hq, w[0], rows, C, C, bias=bias[0], float_out=False)[1]]),
            ("linear_half_bias_h16only_x3", lambda: lh.linear_x3(hq, w, bias, rows, C, C)),
            ("matmul_half_nt_h16only", lambda: [lh.matmul(hq, w[0], 1, rows, C, C, trans_b=True, half_out=True)]),
            ("matmul_half_nt_sum3", lambda: [lh.matmul_nt_sum3([hq, hk, hv], w, rows, C, C)]),
            ("matmul_half_nt_sum3_res", lambda: [lh.matmul_nt_sum3([hq, hk, hv], w, rows, C, C, residual=res)]),
            ("float_to_half_x4", lambda: lh.to_half_x4(xs, C * C))]


def test_attention_kernels_cover_every_new_kernel(launches):
    """attention_kernel_calls 每一项真的只发了那一个 kernel(下面两个测试靠它覆盖到第 5 版的每个新 kernel)。"""
    for name, call in attention_kernel_calls(1):
        launches.clear()
        call()
        assert [k for k, _ in launches] == [name]


def test_attention_kernels_repeated_without_sync():
    """每个新 kernel 连发 100 次、各写各的输出、中间不同步:每次结果逐位相同。"""
    for name, call in attention_kernel_calls(2):
        outs = [call() for _ in range(100)]
        first = [rt.to_host(b, np.uint8, b.nbytes) for b in outs[0]]
        for o in outs[1:]:
            for got, want in zip(o, first):
                np.testing.assert_array_equal(rt.to_host(got, np.uint8, got.nbytes), want, err_msg=name)


def test_attention_kernels_write_every_output_byte(monkeypatch):
    """输出拿缓存里带旧数据的 buffer(第 2 层的 malloc 从缓存拿到的先整块填 0xFF:float、half 都是 NaN)和拿全新的(全 0)
    结果逐位相同:每个新 kernel 都把输出写满了。"""
    for name, call in attention_kernel_calls(3):
        want = [rt.to_host(b, np.uint8, b.nbytes) for b in call()]
        real_malloc, poisoned = rt.malloc, []

        def malloc(nbytes):
            before = rt._cached_bytes
            buf = real_malloc(nbytes)
            if rt._cached_bytes < before:
                rt.synchronize()
                buf._host(np.uint8, nbytes)[:] = 0xFF
                poisoned.append(nbytes)
            return buf
        rt.synchronize()
        monkeypatch.setattr(rt, "malloc", malloc)
        got = call()
        monkeypatch.undo()
        assert sum(b.nbytes for b in got) <= sum(poisoned), name   # 输出确实是从缓存拿的旧 buffer
        for g, w in zip(got, want):
            np.testing.assert_array_equal(rt.to_host(g, np.uint8, g.nbytes), w, err_msg=name)


def test_layer3_attention_checks_sizes():
    a = rt.to_device(np.zeros(100, np.float16))   # B·T·C = 2·4·15 = 120 个 half,只有 100 个
    with pytest.raises(ValueError, match="A 应该有"):
        lh.attention_scores(a, a, 2, 3, 4, 5)
    with pytest.raises(ValueError, match="至少是 1"):
        lh.attention_scores(a, a, 0, 3, 4, 5)
    big = rt.to_device(np.zeros(1000, np.float16))
    with pytest.raises(ValueError, match="P 应该有"):
        lh.attention_mix(rt.to_device(np.zeros(90, np.float16)), big, 2, 3, 4, 5)   # P 要 6·4·4 = 96 个
    with pytest.raises(ValueError, match="只写 half 的 linear"):
        lh.linear(big, big, 4, 5, 6, float_out=False)
    with pytest.raises(ValueError, match="只写 half 的 linear"):   # 第 7 版:带 relu 的也只做了带 bias、不带残差的
        lh.linear(big, big, 4, 5, 6, bias=rt.to_device(np.zeros(5, np.float32)), residual=big, relu=True, float_out=False)
    with pytest.raises(ValueError, match="只写 half 只支持"):
        lh.matmul(big, big, 1, 4, 5, 6, half_out=True)
    with pytest.raises(ValueError, match="正好四块"):
        lh.to_half_x4([big] * 3, 4)


def test_attention_kernels_launch_exactly_128_threads(monkeypatch):
    """用到 matmul2d 的新 kernel 都按 128 个线程发(少发不报错,静默算错);grid 是 (列块, 行块, 组)。"""
    seen = []
    real_launch = rt.Kernel.launch

    def spy(kernel, grid, block, *args):
        seen.append((kernel.name, rt._dim3(block, "block"), rt._dim3(grid, "grid")))
        return real_launch(kernel, grid, block, *args)
    monkeypatch.setattr(rt.Kernel, "launch", spy)
    calls = dict(attention_kernel_calls(4))
    for name in ("attention_nt", "attention_nn", "attention_tn", "attention_nn_h16only", "attention_softmax",
                 "attention_softmax_h16only", "attention_softmax_backward", "linear_half_bias_h16only",
                 "linear_half_bias_h16only_x3", "matmul_half_nt_h16only", "matmul_half_nt_sum3", "matmul_half_nt_sum3_res"):
        seen.clear()
        calls[name]()
        assert [s[:2] for s in seen] == [(name, (128, 1, 1))]
    B, H, T, D = 2, 3, 70, 5   # attention_kernel_calls 的形状
    expect = {"attention_nt": (2, 2, 6), "attention_nn": (1, 2, 6), "attention_softmax": (1, 2, 6),
              "linear_half_bias_h16only_x3": (1, 3, 3)}
    for name, grid in expect.items():
        seen.clear()
        calls[name]()
        assert seen[0][2] == grid, name


# ---------------------------------------------------------------- 第 4 层:五个开关、节点本身和不合并的那一串运算比

@pytest.fixture
def v5(monkeypatch):
    """set(on) 把第 5 版的五个开关设成「on 里的开、其余关」(第 4 版的六个开关保持默认的全开,第 6 版的关掉:这一节数的是
    第 5 版的 kernel;第 7 版的也关掉,见 v7_off);测试结束自动换回。"""
    for name in V6_SWITCHES:
        monkeypatch.setattr(half, name, False)
    v7_off(monkeypatch)

    def set_on(on):
        for name in V5_SWITCHES:
            monkeypatch.setattr(half, name, name in on)
    return set_on


V5_GPT = dict(vocab=67, context=70, width=30, heads=3, layers=2)   # 每头 D = 10,T = 70 跨过 64,batch 4 → 280 行


def v5_backward_once(on, set_on, launches, seed=0, batch=4):
    """V5_GPT 前向、反向一次(half,带缩放),返回 (前向发的 kernel 名, 反向发的, 每个参数的梯度, loss)。"""
    set_on(on)
    model = GPT(**V5_GPT, seed=seed)
    randomize(model, seed=seed + 1)
    r = np.random.default_rng(seed)
    idx = r.integers(0, V5_GPT["vocab"], (batch, V5_GPT["context"]))
    labels = Tensor.from_numpy(r.integers(0, V5_GPT["vocab"], batch * V5_GPT["context"]).astype(np.uint32))
    launches.clear()
    loss = cross_entropy(model(idx), labels)
    forward = [name for name, _ in launches]
    launches.clear()
    loss.backward()
    return forward, [name for name, _ in launches], [p.grad.numpy() for p in model.parameters()], loss.numpy()


@pytest.mark.parametrize("switch", V5_SWITCHES)
def test_each_v5_switch_changes_the_kernels_and_not_the_numbers(switch, half_mode, v5, launches):
    """每个开关:只开它(后三个是节点内部的做法,连同 FUSE_ATTENTION 一起开)、和对照(全关;后三个的对照是只开 FUSE_ATTENTION)
    比,前向、反向发的 kernel 按这个开关该有的样子变了,loss 和每个参数的梯度逐位相同;全开、和只关掉它比,也逐位相同。"""
    layers = V5_GPT["layers"]
    inner = switch in ("FUSE_QKV", "FUSE_SCORES", "FUSE_DX")
    base_on = {"FUSE_ATTENTION"} if inner else set()
    on = v5_backward_once(base_on | {switch}, v5, launches)
    off = v5_backward_once(base_on, v5, launches)
    for a, b in zip(on[2] + [on[3]], off[2] + [off[3]]):
        assert_bitwise(a, b)
    for a, b in zip(v5_backward_once(set(V5_SWITCHES), v5, launches)[2],
                    v5_backward_once(set(V5_SWITCHES) - {switch}, v5, launches)[2]):
        assert_bitwise(a, b)
    (f_on, b_on), (f_off, b_off) = on[:2], off[:2]
    if switch == "FUSE_ATTENTION":   # 没有 permute,没有拆开的 bmm、softmax;q、k、v 只写 half
        assert "permute0213" not in f_on + b_on and f_off.count("permute0213") == 4 * layers
        assert b_off.count("permute0213") == 4 * layers
        assert f_on.count("linear_half_bias_h16only") == 3 * layers and f_on.count("attention_nn_h16only") == layers
        assert f_on.count("causal_softmax_h16") == layers and "causal_softmax_forward" not in f_on
        assert b_on.count("causal_softmax_backward_h16only") == layers and "causal_softmax_backward" not in b_on
        assert b_on.count("matmul_half_nt_h16only") == layers
        assert b_on.count("attention_tn") == 2 * layers and b_on.count("attention_nn") == layers
        assert b_on.count("attention_nt") == layers and f_on.count("attention_nt") == layers
        assert f_off.count("float_to_half") - f_on.count("float_to_half") == 5 * layers   # q、k、P、V、O 不再单独转
        assert b_off.count("float_to_half") - b_on.count("float_to_half") == 2 * layers   # dO、dS 不再单独转
    elif switch == "LN_HALF_COPY":   # 每层两个 LayerNorm、加上 ln_f:顺手写 half,各少转一次
        assert f_on.count("layernorm_forward_h16") == 2 * layers + 1 and "layernorm_forward" not in f_on
        assert f_off.count("float_to_half") - f_on.count("float_to_half") == 2 * layers + 1
    elif switch == "FUSE_QKV":
        assert f_on.count("float_to_half_x4") == layers and f_on.count("linear_half_bias_h16only_x3") == layers
        assert "linear_half_bias_h16only" not in f_on
        assert f_off.count("float_to_half") - f_on.count("float_to_half") == 4 * layers
    elif switch == "FUSE_SCORES":    # 打分、dP 不写出去
        assert f_on.count("attention_softmax") == layers and "attention_nt" not in f_on + b_on
        assert b_on.count("attention_softmax_backward") == layers and "causal_softmax_backward_h16only" not in b_on
    elif switch == "FUSE_DX":        # dh 的三次加法一个 kernel:少两次 matmul_half_nt(_res)
        assert b_on.count("matmul_half_nt_sum3") == layers
        assert sum(b_off.count(k) for k in ("matmul_half_nt", "matmul_half_nt_res")) - \
            sum(b_on.count(k) for k in ("matmul_half_nt", "matmul_half_nt_res")) == 3 * layers


def test_all_v5_switches_off_is_the_old_path(half_mode, v5, launches):
    """五个开关全关时一个第 5 版的新 kernel 都不发(就是第 4 版的做法),loss 和梯度和全开逐位相同。"""
    new = {"attention_nt", "attention_nn", "attention_tn", "attention_nn_h16only", "causal_softmax_h16", "causal_softmax_h16only",
           "causal_softmax_backward_h16only", "attention_softmax", "attention_softmax_h16only", "attention_softmax_backward",
           "layernorm_forward_h16", "linear_half_bias_h16only", "linear_half_bias_h16only_x3", "matmul_half_nt_h16only",
           "matmul_half_nt_sum3", "matmul_half_nt_sum3_res", "float_to_half_x4"}
    forward, backward, grads, loss = v5_backward_once(set(), v5, launches)
    assert not new & set(forward + backward)
    _, _, grads_on, loss_on = v5_backward_once(set(V5_SWITCHES), v5, launches)
    for a, b in zip(grads + [loss], grads_on + [loss_on]):
        assert_bitwise(a, b)


def test_v5_switches_training_bitwise(half_mode, v5):
    """MID 上训练 20 步:五个开关全关、全开、每个单独开(后三个连同 FUSE_ATTENTION),每一步的 loss 和最后的每个参数逐位相同;
    拆不拆 K 各比一次(拆 K 改变数值,两边要在同样的拆法下比)。(开发时另在 S、M 配置上训练 200 步、L 配置 40 步,和改动前的
    代码逐位比过。)"""
    for split in (8, 1):
        half.SPLIT_K = split
        try:
            v5(set())
            base = train(20, MID, seed=7)
            for on in [set(V5_SWITCHES), {"FUSE_ATTENTION"}, {"LN_HALF_COPY"}] + \
                      [{"FUSE_ATTENTION", s} for s in ("FUSE_QKV", "FUSE_SCORES", "FUSE_DX")]:
                v5(on)
                other = train(20, MID, seed=7)
                assert other[0] == base[0], (split, on)
                for a, b in zip(other[1], base[1]):
                    assert_bitwise(a, b)
        finally:
            half.SPLIT_K = 8


class _Attn:
    """测试用的四个 Linear(q、k、v、proj),可以指定哪几个是同一个对象。"""
    def __init__(self, C, seed, share=None):
        r = np.random.default_rng(seed)
        self.layers = [Linear(C, C, r) for _ in range(4)]
        for layer in self.layers:   # bias 也随机,别让 0 盖住广播方向的错
            layer.bias = Tensor.from_numpy(r.uniform(-0.5, 0.5, C).astype(np.float32), requires_grad=True)
        for i, j in share or ():
            self.layers[i] = self.layers[j]

    def params(self):
        seen, out = set(), []
        for layer in self.layers:
            for p in (layer.weight, layer.bias):
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out


def attention_case(case, fuse, monkeypatch, T=17, naive_backward=False):
    """用 Block.attention 的两种做法(合成一个节点 / 不合并)算同一个小例子的前向、反向,返回 (输出, 各叶子的梯度, loss)。
    case 决定怎么接(见 ATTN_CASES):默认 h = Linear(x)、residual = x(x 是要梯度的叶子),和 GPT 里一样是两个不同的 Tensor。
    T 是序列长(batch 2;T = 16 时 32 行,权重梯度拆 K)。naive_backward 时在 half 下建图、换成 naive 再 backward(不缩放)。"""
    from opencuda.layer4_transformer import Block, add
    monkeypatch.setattr(half, "FUSE_ATTENTION", fuse)
    B, H, T, D = (1, 3, 15, 5) if case == "h_is_weight" else (2, 3, T, 5)   # h_is_weight 要 B·T = C
    C, rows = H * D, B * T
    share = {"q_is_k": [(1, 0)], "all_same": [(1, 0), (2, 0), (3, 0)]}.get(case)
    attn = _Attn(C, 5, share)
    r = np.random.default_rng(6)
    X, R = r.standard_normal((rows, C)).astype(np.float32), r.standard_normal((rows, C)).astype(np.float32)
    frozen_x = ("h_no_grad", "proj_only", "res_only", "v_proj_only", "k_only", "q_only")
    x = Tensor.from_numpy(X, requires_grad=case not in frozen_x)
    block = Block.__new__(Block)
    block.heads = H
    block.query, block.key, block.value, block.proj = attn.layers
    if case == "param_no_grad":
        attn.layers[1].weight.requires_grad = False
        attn.layers[3].bias.requires_grad = False
    trainable = {"v_proj_only": (4, 5, 6, 7), "proj_only": (6, 7), "res_only": (), "k_only": (2, 3), "q_only": (0, 1)}.get(case)
    if trainable is not None:   # 只有这几个参数(按 Wq、bq、Wk、bk、Wv、bv、Wo、bo 编号)要梯度
        for i, p in enumerate(t for layer in attn.layers for t in (layer.weight, layer.bias)):
            p.requires_grad = i in trainable
    h, residual = linear(Linear(C, C, np.random.default_rng(7)), x), x
    if case in ("h_is_residual", "h_no_grad", "res_pending_alias", "v_proj_only", "k_only", "q_only", "h_is_weight"):
        h = x                                       # h 就是 residual(都是 x)
        if case == "h_is_weight":                   # h 又是 q 的权重(x 是 C × C 的叶子):dh 里还要加上 dWq,加在 q 那一路之后
            attn.layers[0].weight = x
    elif case in ("proj_only", "res_only"):         # h 不要梯度;residual 是另一个要梯度的叶子
        h, residual = Tensor.from_numpy(X), Tensor.from_numpy(R, requires_grad=True)
    elif case == "h_leaf":                          # h 是只在这里用的叶子,residual 是另一个叶子
        h, residual = x, Tensor.from_numpy(R, requires_grad=True)
    elif case in ("res_no_grad", "res_leaf"):       # residual 是另一个(只在这里用的)叶子,要不要梯度两种
        residual = Tensor.from_numpy(R, requires_grad=case == "res_leaf")
    elif case == "no_residual":
        residual = None
    elif case == "shared_input":   # residual、h 是两个不同的运算、都读 x;x 另外还有一条先处理的路(见下),一共三份梯度,
        residual = linear(Linear(C, C, np.random.default_rng(11)), x)   # 加的先后由节点 parents 的顺序决定,顺序错了末位就差
    out = block.attention(h, B, residual=residual)
    if case in ("res_pending", "res_pending_alias"):   # residual 另有用处、先处理:反向走到注意力时 residual 已经有 pending
        out = add(add(out, residual), linear(attn.layers[1], residual))
    if case == "h_used_elsewhere":   # h 另有用处:那两个运算先处理,反向走到注意力时 h 已经收到了梯度(pending)
        out = add(add(out, h), linear(attn.layers[0], h))
    if case == "param_used_elsewhere":
        out = add(out, linear(attn.layers[2], out))
    if case == "shared_input":
        out = add(out, linear(Linear(C, C, np.random.default_rng(12)), x))
    labels = Tensor.from_numpy(np.arange(rows, dtype=np.uint32) % C)
    extra_leaf = residual is not None and residual is not x and residual._backward is None   # 不是叶子的 residual 没有 .grad
    loss = cross_entropy(out, labels)
    if naive_backward:
        half.set_matmul("naive")
    try:
        loss.backward()
    finally:
        half.set_matmul("half")
    leaves = [x] + attn.params() + ([residual] if extra_leaf else [])
    assert all(t.requires_grad == (t.grad is not None) for t in leaves)   # 要梯度的都拿到了,不要的都没有
    return out.numpy(), [None if t.grad is None else t.grad.numpy() for t in leaves], loss.numpy()


ATTN_CASES = ["plain", "no_residual", "q_is_k", "all_same", "h_is_residual", "h_leaf", "res_no_grad", "res_leaf",
              "param_no_grad", "h_no_grad", "h_used_elsewhere", "param_used_elsewhere", "res_pending", "res_pending_alias",
              "v_proj_only", "proj_only", "res_only", "k_only", "q_only", "h_is_weight", "shared_input"]


@pytest.mark.parametrize("case", ATTN_CASES)
@pytest.mark.parametrize("v4_switches", ["all", "none"])
def test_fused_attention_matches_unfused(case, v4_switches, half_mode, monkeypatch):
    """Block.attention 合成一个节点(FUSE_ATTENTION)和不合并(三个 linear、拆头、bmm、softmax、bmm、并头、带残差的 linear)
    比:输出、loss、每个叶子的梯度逐位相同。各种接法:不带残差;q 和 k 用同一个 Linear、四个用同一个(参数在节点里当了好几个
    角色);residual 就是 h;h 是叶子(要梯度,只在这里用);residual 不要梯度 / 是叶子;某个参数不要梯度;h 不要梯度(只有参数
    要);h 另有用处(反向时 h 已经收到了 pending);某个参数在节点外又用了一次;residual 另有用处(residual 收到 pending,
    residual 是不是 h 各一次);只有 v、proj 两路要梯度(P 不要梯度,前向不留 float 的 P);只有 proj 和 residual 要
    (不算 dO);只有 residual 要;只有 k 的参数要、只有 q 的参数要(P 要梯度,另一路不算);h 同时是 q 的权重(dh 和 dWq
    加给同一个 Tensor,先后要对;这时 dh 不走 FUSE_DX 的一次加完);residual 和 h 是两个读同一个 x 的运算、x 还有一条先处理的路
    (shared_input:三份梯度加的先后由节点 parents 的顺序决定,第 7 版补的)。第 4 版的六个开关全开、全关各比一次(全关时 ABSORB_ADD 不给 pending,节点仍然要拿到
    pending 才能按原来的顺序加:with_hints 的 always)。"""
    v7_off(monkeypatch)   # 第 7 版打开时节点和不合并的不再逐位相同(差在哪、怎么比见第 7 节)
    if v4_switches == "none":
        for name in SWITCHES:
            monkeypatch.setattr(half, name, False)
    results = [attention_case(case, fuse, monkeypatch) for fuse in (False, True)]
    (o0, g0, l0), (o1, g1, l1) = results
    assert_bitwise(o1, o0)
    assert_bitwise(l1, l0)
    assert len(g0) == len(g1)
    for a, b in zip(g1, g0):
        assert (a is None) == (b is None)
        if a is not None:
            assert_bitwise(a, b)


def test_fused_attention_is_one_node_with_deduplicated_parents(half_mode):
    """合成之后整段注意力是计算图里的一个运算,输入是 (residual,) h 和八个参数、去掉重复的(residual 就是 h、两个 Linear 是同一个
    时只算一次),反向闭包认 always 的提示。"""
    from opencuda.layer4_transformer import fused_attention
    attn = _Attn(6, 1)
    h = Tensor.from_numpy(rand(8, 6), requires_grad=True)
    out = fused_attention(h, 2, 2, attn.layers, residual=h)
    assert out._parents == (h,) + tuple(attn.params()) and out._backward.hints == "always"
    shared = _Attn(6, 1, share=[(1, 0)])
    out = fused_attention(h, 2, 2, shared.layers)
    assert out._parents == (h,) + tuple(shared.params()) and len(out._parents) == 1 + 6
    with pytest.raises(ValueError, match="拆不成"):
        fused_attention(h, 3, 2, attn.layers)
    with pytest.raises(ValueError, match="residual"):
        fused_attention(h, 2, 2, attn.layers, residual=Tensor.from_numpy(rand(8, 5)))


def test_fused_attention_no_grad_and_switching_backend(half_mode, launches, monkeypatch):
    """no_grad() 里:合成和不合并的输出逐位相同,只写 half 的 softmax(不写 float 的 P),结果上不挂 half 副本,也不进计算图。
    在 half 下建图、换成 naive 再 backward(不缩放,两个提示里 unscale_for 不给、pending 照样给):和不合并的做法同样这么做时
    逐位相同。"""
    from opencuda.layer4_transformer import Block
    v7_off(monkeypatch)   # 比的是第 5 版的性质(逐位相同);第 7 版的对应测试见第 7 节
    attn = _Attn(15, 2)
    block = Block.__new__(Block)
    block.heads = 3
    block.query, block.key, block.value, block.proj = attn.layers
    X = rand(34, 15)
    outs = []
    for fuse in (False, True):
        monkeypatch.setattr(half, "FUSE_ATTENTION", fuse)
        with no_grad():
            launches.clear()
            out = block.attention(Tensor.from_numpy(X), 2, residual=Tensor.from_numpy(X))
        assert out._parents == () and out._half is None
        if fuse:
            assert "attention_softmax_h16only" in [n for n, _ in launches]
        outs.append(out.numpy())
    assert_bitwise(outs[1], outs[0])
    grads = []
    for fuse in (False, True):
        monkeypatch.setattr(half, "FUSE_ATTENTION", fuse)
        half.set_matmul("half")
        x = Tensor.from_numpy(X, requires_grad=True)
        loss = cross_entropy(block.attention(x, 2, residual=x), Tensor.from_numpy(np.arange(34, dtype=np.uint32) % 15))
        half.set_matmul("naive")
        loss.backward()
        grads.append([t.grad.numpy() for t in [x] + attn.params()])
    for a, b in zip(*grads):
        assert_bitwise(a, b)


def test_layer_norm_half_copy(half_mode, launches, monkeypatch):
    """layer_norm(…, half_copy=True):half 模式、LN_HALF_COPY 开着、结果进计算图时,一个 kernel(layernorm_forward_h16)顺手写
    half 副本挂在结果上,和 to_half(结果) 逐位相同,后面的矩阵乘直接用它(不再发 float_to_half);no_grad()、别的后端、
    开关关着、half_copy=False 时都不写不挂,发原来的 layernorm_forward。输出、梯度和不写时逐位相同。"""
    from opencuda.layer4_transformer import LayerNorm
    ln = LayerNorm(33)
    ln.gamma = Tensor.from_numpy(rand(33) + np.float32(1.0), requires_grad=True)
    ln.beta = Tensor.from_numpy(rand(33), requires_grad=True)
    W = Tensor.from_numpy(rand(33, 7), requires_grad=True)
    X = rand(70, 33)
    results = []
    for copy in (False, True):
        monkeypatch.setattr(half, "LN_HALF_COPY", copy)
        x = Tensor.from_numpy(X, requires_grad=True)
        launches.clear()
        y = ln(x, half_copy=True)
        names = [n for n, _ in launches]
        assert names == ["layernorm_forward_h16" if copy else "layernorm_forward"]
        assert (y._half is not None) == copy
        if copy:
            assert y._half[0] is y.buf
            assert_bitwise(blas.download(y._half[1], np.float16, y.size), blas.download(lh.to_half(y.buf, y.size), np.float16, y.size))
        launches.clear()
        out = matmul(y, W)
        assert [n for n, _ in launches].count("float_to_half") == (1 if copy else 2)   # W 每次现转;y 用副本
        cross_entropy(out, Tensor.from_numpy(np.arange(70, dtype=np.uint32) % 7)).backward()
        results.append([y.numpy(), out.numpy()] + [t.grad.numpy() for t in (x, ln.gamma, ln.beta, W)])
    for a, b in zip(*results):
        assert_bitwise(a, b)
    x = Tensor.from_numpy(X, requires_grad=True)
    for setup in ("no_grad", "naive", "no_flag"):
        launches.clear()
        if setup == "no_grad":
            with no_grad():
                y = ln(x, half_copy=True)
        elif setup == "naive":
            half.set_matmul("naive")
            y = ln(x, half_copy=True)
            half.set_matmul("half")
        else:
            y = ln(x)
        assert y._half is None and [n for n, _ in launches] == ["layernorm_forward"], setup


# ================================================================== 6. 第 6 版:少发 launch(*_once、*_x4,layer4_half 的两个开关)
# 新 kernel 和它取代的做法(「第一轮 + 第二轮」两次 launch,或者分开发几次)逐位比:随机 float 夹 NaN、±inf、±0,加法顺序一变就差在
# 末位;小整数时和 numpy 精确相等(漏加、多加一行就差一个整数)。段数 1、2、16、17、64、256;行数不整除 16、256;列数不整除每组列数;
# grid 多发一组;输出带哨兵尾巴;连发 100 次;输出拿缓存里填满 0xFF 的旧 buffer。第 3 层:什么时候一次做完、什么时候退回。
# 第 4 层:两个开关(COLSUM_ONE_LAUNCH、BATCH_NODE_GRADS)真的改变了发的 kernel、开不开逐位相同;注意力节点的各种接法。

ONCE_SHAPES = [(1, 1), (17, 33), (256, 7), (257, 5), (300, 33), (4096, 1), (4111, 13), (16384, 3), (65536, 2)]
# 段数:1、1、1、2、2、16、17、64、256


def once_reference(name, x, y, rows, cols, s, stats=None):
    """*_once 要和的旧做法(第 3 层 once = False,第一轮 + 第二轮):返回 {输出名: 主机数组}。"""
    n = rows * cols
    if name == "column_sum_once":
        return {"out": rt.to_host(lh.column_sum(x, rows, cols, s), np.float32, cols)}
    if name == "layernorm_param_grads_once":
        xx, gamma, mean, rstd, dy = stats
        _, dg, db = lh.layer_norm_backward(xx, gamma, mean, rstd, dy, rows, cols, s, 0.5)
        return {"dgamma": rt.to_host(dg, np.float32, cols), "dbeta": rt.to_host(db, np.float32, cols)}
    relu, gz = "relu" in name, "gz" in name
    g16, gz_buf, db = lh.linear_grad(x, rows, cols, y=y if relu else None, write_gz=gz, scale=s)
    out = {"g16": rt.to_host(g16, np.float16, n), "db": rt.to_host(db, np.float32, cols)}
    if gz:
        out["gz"] = rt.to_host(gz_buf, np.float32, n)
    return out


def launch_once(name, x, y, rows, cols, cpt, s, stats=None, extra_groups=1):
    """直接发 *_once:每组 段数 × cpt 个线程,grid 多发 extra_groups 组;输出都带哨兵尾巴。返回 {输出名: (buffer, 个数, 尾巴, dtype)}。"""
    segs, n = blocks_for(rows, 256), rows * cols
    tail = 2 * cpt + 64
    groups = blocks_for(cols, cpt) + extra_groups
    if name == "layernorm_param_grads_once":
        xx, gamma, mean, rstd, dy = stats
        dg, db = out_with_tail(cols, tail), out_with_tail(cols, tail)
        half_kernel(name).launch(groups, segs * cpt, u32(rows), u32(cols), u32(cpt), f32(s), f32(0.5), xx, mean, rstd, dy, dg, db)
        return {"dgamma": (dg, cols, tail, np.float32), "dbeta": (db, cols, tail, np.float32)}
    if name == "column_sum_once":
        out = out_with_tail(cols, tail)
        half_kernel(name).launch(groups, segs * cpt, u32(rows), u32(cols), u32(cpt), f32(s), x, out)
        return {"out": (out, cols, tail, np.float32)}
    relu, gz = "relu" in name, "gz" in name
    outs = {"g16": (half_with_tail(n, tail), n, tail, np.float16)}
    if gz:
        outs["gz"] = (out_with_tail(n, tail), n, tail, np.float32)
    outs["db"] = (out_with_tail(cols, tail), cols, tail, np.float32)
    half_kernel(name).launch(groups, segs * cpt, u32(rows), u32(cols), u32(cpt), f32(s), x, *([y] if relu else []),
                             *(buf for buf, _, _, _ in outs.values()))
    return outs


def check_launched(outs, want):
    for key, (buf, count, tail, dtype) in outs.items():
        host = rt.to_host(buf, dtype, count + tail)
        sentinel = HALF_SENTINEL if dtype == np.float16 else SENTINEL
        assert np.all(host[count:] == sentinel), f"{key} 的哨兵尾巴被写了"
        assert_bitwise(host[:count], want[key])


ONCE_NAMES = ["column_sum_once", "linear_grad_once", "linear_grad_relu_once", "linear_grad_relu_gz_once",
              "layernorm_param_grads_once"]


@pytest.mark.parametrize("rows,cols", ONCE_SHAPES)
@pytest.mark.parametrize("name", ONCE_NAMES)
def test_once_kernels(name, rows, cols):
    """*_once 一次 launch 和第 3 层的旧做法(第一轮 + 段数 > 1 时第二轮)逐位相同:每组列数取 1、3、4、16、32(放得下的),
    grid 多发一组(列数不整除时最后一组只有一部分列在界内),s = 1 和 2⁻¹⁴(只乘在最后)。y 里夹 NaN、±inf、±0(relu 的掩码)。
    小整数输入时和 numpy 精确相等。"""
    segs = blocks_for(rows, 256)
    r = np.random.default_rng(rows * 7 + cols)
    for data in ("float", "int"):
        if data == "float":
            X = specials((rows, cols), rows + cols) if "relu" in name else r.standard_normal((rows, cols)).astype(np.float32)
        else:
            X = r.integers(-8, 9, (rows, cols)).astype(np.float32)
        Y = specials((rows, cols), rows * cols + 1)
        x, y = rt.to_device(X), rt.to_device(Y)
        stats = None
        if name == "layernorm_param_grads_once":
            stats = ln_inputs(rows, cols, rows + 3 * cols)[:5]
            if data == "int":   # dy 换成小整数、x̂ 换成 x - 0(mean = 0、rstd = 1):dγ = Σ dy·x 精确
                stats = [rt.to_device(X), stats[1], rt.to_device(np.zeros(rows, np.float32)), rt.to_device(np.ones(rows, np.float32)),
                         rt.to_device(r.integers(-8, 9, (rows, cols)).astype(np.float32))]
        for s in (1.0, 2.0 ** -14):
            want = once_reference(name, x, y, rows, cols, s, stats)
            for cpt in (1, 3, 4, 16, 32):
                if segs * cpt > 1024:
                    continue
                check_launched(launch_once(name, x, y, rows, cols, cpt, s, stats), want)
        if data == "int":   # 和 numpy 精确比(s = 2⁻¹⁴ 是 2 的幂,乘完仍精确)
            if name == "layernorm_param_grads_once":
                D = rt.to_host(stats[4], np.float32, (rows, cols))
                np.testing.assert_array_equal(want["dgamma"], (X.astype(np.float64) * D).sum(axis=0) * 2.0 ** -14)
                np.testing.assert_array_equal(want["dbeta"], D.astype(np.float64).sum(axis=0) * 0.5)
            else:
                masked = np.where(Y > 0, X, 0.0) if "relu" in name else X
                key = "out" if name == "column_sum_once" else "db"
                np.testing.assert_array_equal(want[key], masked.astype(np.float64).sum(axis=0) * 2.0 ** -14)


X4_NAMES = {"column_sum_scale_x4": "column_sum_scale", "linear_grad_x4": "linear_grad", "linear_grad_once_x4": "linear_grad_once"}


@pytest.mark.parametrize("name", list(X4_NAMES))
@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("rows,cols", [(8, 33), (300, 33), (4111, 13), (257, 130)])
def test_x4_kernels(name, count, rows, cols):
    """*_x4 一次做 count 份(每份不同的输入、s),每份和单独发的同名 kernel(column_sum_scale、linear_grad、linear_grad_once)
    逐位相同;grid 第三维多发一份、第一维多发一个 block;count 份以外的槽位绑的是另外的哨兵 buffer,一个字节都不许碰;
    输出都带哨兵尾巴。"""
    segs, n = blocks_for(rows, 256), rows * cols
    single = half_kernel(X4_NAMES[name])
    once = name.endswith("once_x4")
    cpt = 4
    if once and segs * cpt > 1024:
        return
    tail = 2 * 128 + 64
    xs = [rt.to_device(specials((rows, cols), 100 * i + rows)) for i in range(4)]
    scales = [1.0, 2.0 ** -14, 0.5, 2.0 ** 3][:4]
    out_count = segs * cols if name == "column_sum_scale_x4" else n
    part_count = cols if once else segs * cols
    if name == "column_sum_scale_x4":
        outs = [[(out_with_tail(out_count, tail), out_count, tail, np.float32)] for _ in range(4)]
    else:
        outs = [[(half_with_tail(n, tail), n, tail, np.float16), (out_with_tail(part_count, tail), part_count, tail, np.float32)]
                for _ in range(4)]
    head = [u32(rows), u32(cols), u32(count)] + [f32(s) for s in scales] + ([u32(cpt)] if once else [])
    bufs = [list(xs)] + [[o[k][0] for o in outs] for k in range(len(outs[0]))]
    flat = [b for group in bufs for b in group]
    if once:
        grid = (blocks_for(cols, cpt) + 1, 1, count + 1)
        half_kernel(name).launch(grid, segs * cpt, *head, *flat)
    else:
        grid = (blocks_for(segs * cols, 128) + 1, 1, count + 1)
        half_kernel(name).launch(grid, 128, *head, *flat)
    for w in range(4):
        if w >= count:   # 没用到的槽位:原样是哨兵
            for buf, cnt, tl, dtype in outs[w]:
                sentinel = HALF_SENTINEL if dtype == np.float16 else SENTINEL
                assert np.all(rt.to_host(buf, dtype, cnt + tl) == sentinel), (name, w)
            continue
        refs = [(half_with_tail(n, 0) if dtype == np.float16 else rt.malloc(4 * cnt)) for _, cnt, _, dtype in outs[w]]
        if once:
            single.launch(blocks_for(cols, cpt), segs * cpt, u32(rows), u32(cols), u32(cpt), f32(scales[w]), xs[w], *refs)
        else:
            single.launch(blocks_for(segs * cols, 128), 128, u32(rows), u32(cols), f32(scales[w]), xs[w], *refs)
        check_launched({k: o for k, o in enumerate(outs[w])},
                       {k: rt.to_host(ref, dtype, cnt) for k, (ref, (_, cnt, _, dtype)) in enumerate(zip(refs, outs[w]))})


def v6_kernel_calls(seed):
    """第 6 版每个新 kernel 的一次调用(随机输入),格式同 backward_kernel_calls:[(名字, 发射函数, 输出 buffer 的字节数列表)]。"""
    r = np.random.default_rng(seed)
    rows, cols, cpt = 300, 33, 4
    n, segs = rows * cols, blocks_for(rows, 256)
    g, y, xin = (rt.to_device(r.standard_normal(n).astype(np.float32)) for _ in range(3))
    x, gamma, mean, rstd, dy, _ = ln_inputs(rows, cols, seed)
    grid = blocks_for(cols, cpt)
    head = (u32(rows), u32(cols), u32(cpt), f32(0.5))
    calls = [("column_sum_once", lambda o: half_kernel("column_sum_once").launch(grid, segs * cpt, *head, xin, *o), [4 * cols]),
             ("linear_grad_once", lambda o: half_kernel("linear_grad_once").launch(grid, segs * cpt, *head, g, *o),
              [2 * n, 4 * cols]),
             ("linear_grad_relu_once", lambda o: half_kernel("linear_grad_relu_once").launch(grid, segs * cpt, *head, g, y, *o),
              [2 * n, 4 * cols]),
             ("linear_grad_relu_gz_once", lambda o: half_kernel("linear_grad_relu_gz_once").launch(
                 grid, segs * cpt, *head, g, y, *o), [2 * n, 4 * n, 4 * cols]),
             ("layernorm_param_grads_once", lambda o: half_kernel("layernorm_param_grads_once").launch(
                 grid, segs * cpt, u32(rows), u32(cols), u32(cpt), f32(0.25), f32(2.0), x, mean, rstd, dy, *o), [4 * cols] * 2)]
    x4 = (u32(rows), u32(cols), u32(3), f32(1.0), f32(0.5), f32(2.0), f32(0.25))
    ins = [g, y, xin, xin]
    pass_grid = (blocks_for(segs * cols, 128), 1, 3)

    def pad(o, k):   # 三份:输出列表 o 每 k 块一组,第 4 个槽位重复第 3 份
        groups = [o[i:i + 3] + [o[i + 2]] for i in range(0, 3 * k, 3)]
        return [b for grp in groups for b in grp]
    calls += [("column_sum_scale_x4", lambda o: half_kernel("column_sum_scale_x4").launch(pass_grid, 128, *x4, *ins, *pad(o, 1)),
               [4 * segs * cols] * 3),
              ("linear_grad_x4", lambda o: half_kernel("linear_grad_x4").launch(pass_grid, 128, *x4, *ins, *pad(o, 2)),
               [2 * n] * 3 + [4 * segs * cols] * 3),
              ("linear_grad_once_x4", lambda o: half_kernel("linear_grad_once_x4").launch(
                  (grid, 1, 3), segs * cpt, *x4, u32(cpt), *ins, *pad(o, 2)), [2 * n] * 3 + [4 * cols] * 3)]
    return calls


def test_v6_kernels_repeated_without_sync():
    """第 6 版每个新 kernel 连发 100 次、各写各的输出、中间不同步:每次结果逐位相同。"""
    for name, launch, sizes in v6_kernel_calls(9):
        outs = [[rt.malloc(size) for size in sizes] for _ in range(100)]
        for o in outs:
            launch(o)
        first = read_all(outs[0], sizes)
        for o in outs[1:]:
            for got, want in zip(read_all(o, sizes), first):
                np.testing.assert_array_equal(got, want, err_msg=name)


def test_v6_kernels_write_every_output_byte():
    """输出拿缓存里填满 0xFF 的旧 buffer 和拿全新的(全 0)结果逐位相同,确认拿到的正是那几块旧 buffer。"""
    for name, launch, sizes in v6_kernel_calls(10):
        fresh = [rt.to_device(np.zeros(size, np.uint8)) for size in sizes]
        launch(fresh)
        want = read_all(fresh, sizes)
        rt.empty_cache()
        old = [rt.to_device(np.full(size, 0xFF, np.uint8)) for size in sizes]
        ids = [buf._mtl for buf in old]
        del old
        bufs = [rt.malloc(size) for size in sizes]
        assert sorted(id(buf._mtl) for buf in bufs) == sorted(id(i) for i in ids), name
        launch(bufs)
        for got, w in zip(read_all(bufs, sizes), want):
            np.testing.assert_array_equal(got, w, err_msg=name)


# ---------------------------------------------------------------- 第 3 层:什么时候一次做完

def colsum_case_names(fn, launches):
    launches.clear()
    out = fn()
    return out, [name for name, _ in launches]


@pytest.mark.parametrize("rows,cols", [(17, 33), (300, 33), (4096, 128), (4111, 81), (8192, 5), (16384, 3), (65536, 2), (70001, 2)])
@pytest.mark.parametrize("limit", [16, 256, 10 ** 6])
def test_layer3_once_matches_and_falls_back(rows, cols, limit, launches, monkeypatch):
    """第 3 层 column_sum、linear_grad(三种)、layer_norm_backward 的 once = True 和 once = False 逐位相同(s = 2⁻¹⁴);段数在
    2 到 ONCE_SEGMENT_LIMIT 之间时发 *_once、一次 launch 求完,1 段和段数更多时发的和 once = False 一模一样。ONCE_SEGMENT_LIMIT 取
    默认的 16、256 和不设限:段数超过 256 时不管它是多少都要退回(逐位相同的上限:70001 行 274 段,旧做法要三轮)。"""
    monkeypatch.setattr(lh, "ONCE_SEGMENT_LIMIT", limit)
    segs = blocks_for(rows, 256)
    used = 2 <= segs <= min(limit, 256)
    r = np.random.default_rng(rows + cols)
    x, y = blas.upload(r.standard_normal((rows, cols)).astype(np.float32)), blas.upload(specials((rows, cols), 3))
    s = 2.0 ** -14
    a, names_a = colsum_case_names(lambda: lh.column_sum(x, rows, cols, s), launches)
    b, names_b = colsum_case_names(lambda: lh.column_sum(x, rows, cols, s, once=True), launches)
    assert_bitwise(blas.download(b, np.float32, cols), blas.download(a, np.float32, cols))
    assert names_b == (["column_sum_once"] if used else names_a)
    for relu, gz in GRAD_VARIANTS:
        a, names_a = colsum_case_names(lambda: lh.linear_grad(x, rows, cols, y=y if relu else None, write_gz=gz, scale=s), launches)
        b, names_b = colsum_case_names(lambda: lh.linear_grad(x, rows, cols, y=y if relu else None, write_gz=gz, scale=s,
                                                              once=True), launches)
        assert names_b == ([grad_names(relu, gz) + "_once"] if used else names_a)
        for u, v, count, dtype in zip(a, b, (rows * cols, rows * cols, cols), (np.float16, np.float32, np.float32)):
            assert (u is None) == (v is None)
            if u is not None:
                assert_bitwise(blas.download(v, dtype, count), blas.download(u, dtype, count))
    if rows <= 16384:
        xx, gamma, mean, rstd, dy, res = ln_inputs(rows, cols, 1)
        for fuse in (True, False):
            a, names_a = colsum_case_names(lambda: lh.layer_norm_backward(xx, gamma, mean, rstd, dy, rows, cols, s, 0.5, fuse=fuse,
                                                                          residual=res), launches)
            b, names_b = colsum_case_names(lambda: lh.layer_norm_backward(xx, gamma, mean, rstd, dy, rows, cols, s, 0.5, fuse=fuse,
                                                                          residual=res, once=True), launches)
            if fuse:
                assert ("layernorm_param_grads_once" in names_b) == used and len(names_b) == (2 if used else len(names_a))
            else:
                assert names_b.count("column_sum_once") == (2 if used else 0)
            for u, v, count in zip(a, b, (rows * cols, cols, cols)):
                assert_bitwise(blas.download(v, np.float32, count), blas.download(u, np.float32, count))


def test_layer3_once_scale_lands_on_the_last_round():
    """一次做完时 1/S 也只乘在最后:第 0 行 2¹¹⁴、第 256 行 -2¹¹⁴(两段),scale = 2¹⁴。加完再乘是 0;乘在部分和上会各自溢出成 ±inf,
    加起来是 NaN。column_sum、linear_grad、layer_norm_backward(dβ = Σ dy)的 once 路径都查。"""
    rows, cols = 300, 2
    X = np.zeros((rows, cols), np.float32)
    X[0, 0], X[256, 0] = 2.0 ** 114, -(2.0 ** 114)
    X[:, 1] = 1.0
    x = blas.upload(X)
    want = [0.0, 300.0 * 2 ** 14]
    np.testing.assert_array_equal(blas.download(lh.column_sum(x, rows, cols, 2.0 ** 14, once=True), np.float32, cols), want)
    _, _, db = lh.linear_grad(x, rows, cols, scale=2.0 ** 14, once=True)
    np.testing.assert_array_equal(blas.download(db, np.float32, cols), want)
    ones, zeros = blas.upload(np.ones(rows, np.float32)), blas.upload(np.zeros(rows, np.float32))
    _, _, dbeta = lh.layer_norm_backward(x, blas.upload(np.ones(cols, np.float32)), zeros, ones, x, rows, cols, 1.0, 2.0 ** 14,
                                         once=True)
    np.testing.assert_array_equal(blas.download(dbeta, np.float32, cols), want)
    for once in (False, True):   # 几份一起做的两个函数:每一份的 scale 也只乘在最后
        for (_, db), got in zip(lh.linear_grad_x4([x, x], rows, cols, [2.0 ** 14, 2.0 ** 14], once=once),
                                lh.column_sum_x4([x, x], rows, cols, [2.0 ** 14, 2.0 ** 14])):
            np.testing.assert_array_equal(blas.download(db, np.float32, cols), want)
            np.testing.assert_array_equal(blas.download(got, np.float32, cols), want)


def test_once_plan_columns_per_group_and_cap(monkeypatch):
    """每组列数:32、16、8、4 里取最大的、而且至少还有 16 组的那个,都不够 16 组时取 4;一组线程数 = 段数 × 每组列数。pipeline 的
    线程上限小到放不下全部段时退回(返回 None),小到放不下 32 列时往下取。"""
    monkeypatch.setattr(lh, "_plans", {})
    monkeypatch.setattr(lh, "ONCE_SEGMENT_LIMIT", 256)
    plan = lh._once_plan
    assert plan("column_sum_once", 4096, 128)[1:] == (8, 128, 16)     # 16 段:32、16 列都不到 16 组
    assert plan("column_sum_once", 4096, 512)[1:] == (32, 512, 16)
    assert plan("column_sum_once", 4096, 81)[1:] == (4, 64, 21)
    assert plan("column_sum_once", 300, 3)[1:] == (4, 8, 1)
    assert plan("column_sum_once", 16384, 1536)[1:] == (16, 1024, 96)  # 64 段:32 列放不下
    assert plan("column_sum_once", 65536, 2)[1:] == (4, 1024, 1)
    assert plan("column_sum_once", 256, 99) is None and plan("column_sum_once", 65537, 2) is None
    kernel = lh._kernel("half.metal", "column_sum_once")
    monkeypatch.setattr(kernel, "max_threads_per_block", 8)
    monkeypatch.setattr(lh, "_plans", {})
    assert plan("column_sum_once", 4096, 128) is None                 # 16 段 > 8 个线程
    assert plan("column_sum_once", 1024, 128)[1:] == (2, 8, 64)       # 4 段:每组最多 2 列
    x = blas.upload(np.arange(1024 * 128, dtype=np.float32).reshape(1024, 128) % 7)
    for rows in (1024, 4096):   # 上限变小、退回旧做法:结果照样逐位相同
        assert_bitwise(blas.download(lh.column_sum(x, rows // 8, 128, 0.5, once=True), np.float32, 128),
                       blas.download(lh.column_sum(x, rows // 8, 128, 0.5), np.float32, 128))


@pytest.mark.parametrize("count", [1, 3, 4])
@pytest.mark.parametrize("rows,cols", [(8, 70), (300, 33), (4096, 17), (8192, 5), (65537, 3)])
@pytest.mark.parametrize("once", [False, True])
def test_layer3_x4(count, rows, cols, once, launches):
    """column_sum_x4、linear_grad_x4:每份和单独调 column_sum(fast)、linear_grad 逐位相同(每份不同的 scale);每一轮只发一次 launch
    (column_sum_x4 在 65537 行时三轮);份数不对、scale 个数不对报错。"""
    xs = [blas.upload(specials((rows, cols), 10 * i + rows)) for i in range(count)]
    scales = [2.0 ** -14, 1.0, 0.5, 4.0][:count]
    rounds = 1 if rows <= 256 else 2 if rows <= 65536 else 3
    launches.clear()
    got = lh.column_sum_x4(xs, rows, cols, scales)
    assert [n for n, _ in launches] == ["column_sum_scale_x4"] * rounds
    for x, s, g in zip(xs, scales, got):
        assert_bitwise(blas.download(g, np.float32, cols), blas.download(lh.column_sum(x, rows, cols, s), np.float32, cols))
    if rows > 65536:
        return
    launches.clear()
    got = lh.linear_grad_x4(xs, rows, cols, scales, once=once)
    names = [n for n, _ in launches]
    segs = blocks_for(rows, 256)
    if once and 2 <= segs <= lh.ONCE_SEGMENT_LIMIT:
        assert names == ["linear_grad_once_x4"]
    else:
        assert names == ["linear_grad_x4"] + ["column_sum_scale_x4"] * (segs > 1)
    for x, s, (g16, db) in zip(xs, scales, got):
        w16, _, wdb = lh.linear_grad(x, rows, cols, scale=s, once=once)
        assert_bitwise(blas.download(g16, np.float16, rows * cols), blas.download(w16, np.float16, rows * cols))
        assert_bitwise(blas.download(db, np.float32, cols), blas.download(wdb, np.float32, cols))
    with pytest.raises(ValueError, match="1 到 4 份"):
        lh.column_sum_x4(xs * 5, rows, cols, scales * 5)
    with pytest.raises(ValueError, match="scale"):
        lh.linear_grad_x4(xs, rows, cols, scales + [1.0])
    with pytest.raises(ValueError, match="1 到 4 份"):
        lh.linear_grad_x4([], rows, cols, [])


# ---------------------------------------------------------------- 第 4 层:两个开关、注意力节点的各种接法

V6_GPT = dict(vocab=67, context=48, width=64, heads=4, layers=2)   # batch 8 → 384 行(两段);每个 dW 都拆 K


@pytest.fixture
def v6(monkeypatch):
    """set(on) 把第 6 版在 layer4_half 上的开关设成「on 里的开、其余关」;别的开关保持默认(全开),第 7 版的关掉(见 v7_off)。
    测试结束自动换回。"""
    v7_off(monkeypatch)

    def set_on(on):
        for name in V6_SWITCHES:
            monkeypatch.setattr(half, name, name in on)
    return set_on


def v6_backward_once(on, set_on, launches, seed=0):
    set_on(on)
    model = GPT(**V6_GPT, seed=seed)
    randomize(model, seed=seed + 1)
    r = np.random.default_rng(seed)
    idx = r.integers(0, V6_GPT["vocab"], (8, V6_GPT["context"]))
    labels = Tensor.from_numpy(r.integers(0, V6_GPT["vocab"], 8 * V6_GPT["context"]).astype(np.uint32))
    loss = cross_entropy(model(idx), labels)
    launches.clear()
    loss.backward()
    return [name for name, _ in launches], [p.grad.numpy() for p in model.parameters()] + [loss.numpy()]


@pytest.mark.parametrize("switch", V6_SWITCHES)
def test_each_v6_switch_changes_the_kernels_and_not_the_numbers(switch, half_mode, v6, launches):
    """每个开关:只开它和全关比、全开和只关它比,反向发的 kernel 按它该有的样子变了,loss 和每个参数的梯度逐位相同。"""
    layers = V6_GPT["layers"]
    (n_on, g_on), (n_off, g_off) = v6_backward_once({switch}, v6, launches), v6_backward_once(set(), v6, launches)
    for a, b in zip(g_on, g_off):
        assert_bitwise(a, b)
    for a, b in zip(v6_backward_once(set(V6_SWITCHES), v6, launches)[1],
                    v6_backward_once(set(V6_SWITCHES) - {switch}, v6, launches)[1]):
        assert_bitwise(a, b)
    once = {n for n in n_on if n.endswith("_once")}
    if switch == "COLSUM_ONE_LAUNCH":   # 每层 6 个 Linear、2 个 LayerNorm,加上 head、ln_f:后几轮都并掉
        assert not any(n.endswith("_once") for n in n_off)
        assert once == {"linear_grad_once", "linear_grad_relu_once", "layernorm_param_grads_once"}
        assert n_on.count("linear_grad_once") == 5 * layers + 1 and n_on.count("layernorm_param_grads_once") == 2 * layers + 1
        assert n_off.count("column_sum_scale") - n_on.count("column_sum_scale") == 6 * layers + 1 + 2 * (2 * layers + 1)
        assert len(n_off) - len(n_on) == 6 * layers + 1 + 2 * (2 * layers + 1)
    else:                               # 每层:v、k、q 的第一遍一次(加上第二轮一次),四个 dW 的相加一次
        assert not any(n.endswith("_x4") for n in n_off)
        assert n_on.count("linear_grad_x4") == layers and n_on.count("column_sum_scale_x4") == 2 * layers
        assert n_off.count("linear_grad") - n_on.count("linear_grad") == 3 * layers
        assert len(n_off) - len(n_on) == 7 * layers


def test_v6_switches_training_bitwise(half_mode, v6, monkeypatch):
    """MID 上训练 20 步(384 行):第 6 版的开关(layer4_half 的两个,加上 layer4_transformer 的 FUSE_ADAMW)全关、全开、每个单独关,
    每一步的 loss 和最后的每个参数逐位相同。(开发时另在 S、M 配置上训练 200 步、L 配置 40 步,和改动前的代码逐位比过。)"""
    from opencuda import layer4_transformer as tr
    names = V6_SWITCHES + ("FUSE_ADAMW",)

    def set_all(on):
        v6(on)
        monkeypatch.setattr(tr, "FUSE_ADAMW", "FUSE_ADAMW" in on)
    set_all(set())
    base = train(20, MID, seed=8)
    for on in [set(names)] + [set(names) - {s} for s in names]:
        set_all(on)
        other = train(20, MID, seed=8)
        assert other[0] == base[0], on
        for a, b in zip(other[1], base[1]):
            assert_bitwise(a, b)


@pytest.mark.parametrize("case", ATTN_CASES)
@pytest.mark.parametrize("T", [16, 17])
def test_batched_node_grads_match_unfused(case, T, half_mode, monkeypatch, launches):
    """注意力节点的反向开、关 BATCH_NODE_GRADS,和不合并的那一串运算比:输出、loss、每个叶子的梯度逐位相同。T = 16 时 32 行,
    权重梯度拆 K(四个的相加一次 launch 的那条路),T = 17 时 34 行不拆。七个参数都要梯度、各只当一个角色时(plain 等)真的
    一次做(发了 *_x4);参数当了几个角色(q_is_k、all_same)、有参数不要梯度时退回逐个做,一个 *_x4 都不发。"""
    v7_off(monkeypatch)   # 比的是第 6 版的性质(逐位相同);第 7 版的对应测试见第 7 节
    unfused = attention_case(case, False, monkeypatch, T=T)
    for batch in (True, False):
        monkeypatch.setattr(half, "BATCH_NODE_GRADS", batch)
        launches.clear()
        fused = attention_case(case, True, monkeypatch, T=T)
        x4 = [n for n, _ in launches if n in X4_NAMES]
        if not batch or case in ("q_is_k", "all_same", "param_no_grad", "proj_only", "res_only", "k_only", "q_only"):
            assert not x4, case
        elif case in ("plain", "no_residual", "h_leaf", "res_leaf", "res_pending"):
            assert x4 and (("column_sum_scale_x4" in x4) == (T == 16)), (case, x4)
        (o0, g0, l0), (o1, g1, l1) = unfused, fused
        assert_bitwise(o1, o0)
        assert_bitwise(l1, l0)
        for a, b in zip(g1, g0):
            assert (a is None) == (b is None)
            if a is not None:
                assert_bitwise(a, b)


# ================================================================== 7. 只存 half 的中间量(第 7 版:layer4_half 的 HALF_P、FUSE_MLP、HALF_DC、HALF_DQKV)
# 这一版打开会改变数值的末几位(舍入成 half 的位置多了),所以测法和前几版不同:
# * 新 kernel:和「在同样位置舍入成 half 的参照」逐位比(把 half 在主机上转回 float、喂给旧 kernel;half → float 是精确的),
#   再和 float64 的 numpy 参照比,容差按舍入推出来(γ_K 那一套,外加最后舍入成 half 的一次:正规区相对 2⁻¹¹,非规格化区绝对 2⁻²⁵)。
#   形状含不整除 64、256 的;哨兵尾巴、grid 多发、只发一组时别的头的列不许动、连发 100 次、输出拿缓存里填满 0xFF 的旧 buffer。
# * 节点:每个开关单独开,和「关着」(关着时和不合并的逐位相同,前几节钉住)比:只有该变的那几个数变了,而且等于同样位置舍入的
#   参照(HALF_P)或在按舍入推出来的界里(HALF_DC、HALF_DQKV 的 bias 梯度),其余逐位相同;各种接法都比。
# * 整个 GPT:和 MLX(float64)比,参照在同样的地方舍入(test_gpt_matches_mlx_with_and_without_half 的 v7_on)。

U_H = 2.0 ** -11      # half 正规区舍入的相对误差上限
H_SUB = 2.0 ** -25    # half 非规格化区舍入的绝对误差上限(间距 2⁻²⁴ 的一半)


def rounded_bound(exact, err):
    """v_f 离精确值 exact 不超过 err,再舍入成 half:|half(v_f) - exact| ≤ err + 2⁻¹¹·|v_f| + 2⁻²⁵ ≤ err + 2⁻¹¹·(|exact| + err) + 2⁻²⁵。"""
    return err + U_H * (np.abs(exact) + err) + H_SUB


def tiny_half(shape, seed):
    """relu 掩码用的 half:正负都有,夹 ±0、最小的非规格化数 ±2⁻²⁴(> 0 的放行)、NaN、±inf。"""
    r = np.random.default_rng(seed)
    y = (r.standard_normal(shape) * 0.5).astype(np.float16)
    flat = y.reshape(-1)
    picks = r.choice(flat.size, size=min(flat.size, 8), replace=False)
    flat[picks] = np.array([0.0, -0.0, 2.0 ** -24, -(2.0 ** -24), np.nan, np.inf, -np.inf, 2.0 ** -14], np.float16)[:len(picks)]
    return y


def as_float_on_device(x16):
    """同样位置舍入的参照:主机上把 half 转成 float(精确)再传上去。"""
    return rt.to_device(np.asarray(x16, np.float16).astype(np.float32))


@pytest.mark.parametrize("rows,cols", COLSUM_SHAPES)
@pytest.mark.parametrize("block", [96, 128])
def test_column_sum_h16_kernel(rows, cols, block):
    """column_sum_h16(只存 half 的输入按列求和的一轮):和「输入转回 float、再 column_sum_scale」逐位相同(夹 NaN、±inf、±0);
    s 只乘在部分和上;小整数时和 numpy 精确相等;随机 half 时和 float64 比:每段 ≤ 256 项的 float 累加,|和 - 精确| ≤ γ_256·Σ|x|。
    grid 多发一个 block,输出带哨兵尾巴。"""
    segs, tail = blocks_for(rows, 256), 256
    r = np.random.default_rng(rows * 31 + cols)
    datas = [half_specials((rows, cols), rows + cols, 4.0), r.integers(-8, 9, (rows, cols)).astype(np.float16),
             (r.standard_normal((rows, cols)) * 4).astype(np.float16)]
    for k, X16 in enumerate(datas):
        x16, xf = rt.to_device(X16), as_float_on_device(X16)
        for s in (1.0, 2.0 ** -14):
            out = out_with_tail(segs * cols, tail)
            half_kernel("column_sum_h16").launch(blocks_for(segs * cols, block) + 1, block, u32(rows), u32(cols), f32(s), x16, out)
            assert_tail_untouched(out, segs * cols, tail)
            got = rt.to_host(out, np.float32, segs * cols)
            ref = rt.malloc(4 * segs * cols)
            half_kernel("column_sum_scale").launch(blocks_for(segs * cols, 128), 128, u32(rows), u32(cols), f32(s), xf, ref)
            assert_bitwise(got, rt.to_host(ref, np.float32, segs * cols))
        X = X16.astype(np.float64)
        if k == 1:
            np.testing.assert_array_equal(got, segment_sums(X) * 2.0 ** -14)
        elif k == 2:
            assert np.all(np.abs(got - segment_sums(X) * 2.0 ** -14) <= gamma(256) * segment_sums(np.abs(X)) * 2.0 ** -14)


@pytest.mark.parametrize("rows,cols", GRAD_SHAPES)
@pytest.mark.parametrize("block", [96, 128])
def test_linear_grad_relu16_kernel(rows, cols, block):
    """linear_grad_relu16(掩码读 half 的 y):和 linear_grad_relu 拿「y16 转回 float」当 y 逐位相同(g16 和部分和);y16 里有 ±0、
    ±2⁻²⁴、NaN、±inf(只有 > 0 的放行),grad 里也有特殊值。小整数的 grad 时部分和和 numpy 精确相等。grid 多发一个 block,输出带哨兵尾巴。"""
    n, segs, tail = rows * cols, blocks_for(rows, 256), 256
    Y16 = tiny_half((rows, cols), rows + 5 * cols)
    y16, yf = rt.to_device(Y16), as_float_on_device(Y16)
    for G in (specials((rows, cols), 4), np.random.default_rng(6).integers(-8, 9, (rows, cols)).astype(np.float32)):
        g = rt.to_device(G)
        for s in (1.0, 2.0 ** -14):
            g16, part = half_with_tail(n, tail), out_with_tail(segs * cols, tail)
            half_kernel("linear_grad_relu16").launch(blocks_for(segs * cols, block) + 1, block, u32(rows), u32(cols), f32(s), g, y16, g16, part)
            assert_half_tail(g16, n, tail)
            assert_tail_untouched(part, segs * cols, tail)
            ref16, ref_part = rt.malloc(2 * n), rt.malloc(4 * segs * cols)
            half_kernel("linear_grad_relu").launch(blocks_for(segs * cols, 128), 128, u32(rows), u32(cols), f32(s), g, yf, ref16, ref_part)
            assert_bitwise(rt.to_host(g16, np.float16, n), rt.to_host(ref16, np.float16, n))
            assert_bitwise(rt.to_host(part, np.float32, segs * cols), rt.to_host(ref_part, np.float32, segs * cols))
    want = np.where(Y16.astype(np.float32) > 0, G, 0.0)
    np.testing.assert_array_equal(rt.to_host(part, np.float32, segs * cols), segment_sums(want) * 2.0 ** -14)


V7_ONCE = {"column_sum_h16_once": "column_sum_once", "linear_grad_relu16_once": "linear_grad_relu_once"}


@pytest.mark.parametrize("rows,cols", ONCE_SHAPES)
@pytest.mark.parametrize("name", list(V7_ONCE))
def test_v7_once_kernels(name, rows, cols):
    """column_sum_h16_once、linear_grad_relu16_once:和同样位置舍入的参照(half 的输入或 y 转回 float,喂给 column_sum_once、
    linear_grad_relu_once,那两个已经和「第一轮 + 第二轮」逐位比过)逐位相同;每组列数 1、3、4、16、32(放得下的),grid 多发一组,
    s = 1 和 2⁻¹⁴,输出带哨兵尾巴;小整数时和 numpy 精确相等。段数 1、2、16、17、64、256。"""
    segs, n = blocks_for(rows, 256), rows * cols
    r = np.random.default_rng(rows * 13 + cols)
    for data in ("float", "int"):
        if data == "float":
            X16, G = half_specials((rows, cols), rows + cols, 4.0), specials((rows, cols), rows + 2 * cols)
        else:
            X16, G = r.integers(-8, 9, (rows, cols)).astype(np.float16), r.integers(-8, 9, (rows, cols)).astype(np.float32)
        Y16 = tiny_half((rows, cols), rows * cols + 1)
        x16, xf, g, y16, yf = rt.to_device(X16), as_float_on_device(X16), rt.to_device(G), rt.to_device(Y16), as_float_on_device(Y16)
        for s in (1.0, 2.0 ** -14):
            for cpt in (1, 3, 4, 16, 32):
                if segs * cpt > 1024:
                    continue
                tail = 2 * cpt + 64
                head = (u32(rows), u32(cols), u32(cpt), f32(s))
                if name == "column_sum_h16_once":
                    outs = {"out": (out_with_tail(cols, tail), cols, tail, np.float32)}
                    half_kernel(name).launch(blocks_for(cols, cpt) + 1, segs * cpt, *head, x16, outs["out"][0])
                    ref = rt.malloc(4 * cols)
                    half_kernel(V7_ONCE[name]).launch(blocks_for(cols, cpt), segs * cpt, *head, xf, ref)
                    want = {"out": rt.to_host(ref, np.float32, cols)}
                else:
                    outs = {"g16": (half_with_tail(n, tail), n, tail, np.float16), "db": (out_with_tail(cols, tail), cols, tail, np.float32)}
                    half_kernel(name).launch(blocks_for(cols, cpt) + 1, segs * cpt, *head, g, y16, outs["g16"][0], outs["db"][0])
                    ref16, refdb = rt.malloc(2 * n), rt.malloc(4 * cols)
                    half_kernel(V7_ONCE[name]).launch(blocks_for(cols, cpt), segs * cpt, *head, g, yf, ref16, refdb)
                    want = {"g16": rt.to_host(ref16, np.float16, n), "db": rt.to_host(refdb, np.float32, cols)}
                check_launched(outs, want)
            if data == "int" and s != 1.0:
                if name == "column_sum_h16_once":
                    np.testing.assert_array_equal(want["out"], X16.astype(np.float64).sum(axis=0) * s)
                else:
                    masked = np.where(Y16.astype(np.float32) > 0, G, 0.0)
                    np.testing.assert_array_equal(want["db"], masked.astype(np.float64).sum(axis=0) * s)


V7_X4 = {"column_sum_h16_x4": "column_sum_h16", "column_sum_h16_once_x4": "column_sum_h16_once"}


@pytest.mark.parametrize("name", list(V7_X4))
@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("rows,cols", [(8, 33), (300, 33), (4111, 13), (257, 130)])
def test_v7_x4_kernels(name, count, rows, cols):
    """column_sum_h16_x4、column_sum_h16_once_x4 一次做 count 份(不同的输入、s),每份和单独发的 column_sum_h16 / _once 逐位相同;
    grid 第三维多发一份、第一维多发一块;count 份以外的槽位绑的是另外的哨兵 buffer,一个字节都不许碰;输出都带哨兵尾巴。"""
    segs = blocks_for(rows, 256)
    once, cpt = name.endswith("once_x4"), 4
    if once and segs * cpt > 1024:
        return
    tail = 2 * 128 + 64
    xs = [rt.to_device(half_specials((rows, cols), 100 * i + rows, 4.0)) for i in range(4)]
    scales = [1.0, 2.0 ** -14, 0.5, 2.0 ** 3]
    out_count = cols if once else segs * cols
    outs = [out_with_tail(out_count, tail) for _ in range(4)]
    head = [u32(rows), u32(cols), u32(count)] + [f32(s) for s in scales] + ([u32(cpt)] if once else [])
    if once:
        half_kernel(name).launch((blocks_for(cols, cpt) + 1, 1, count + 1), segs * cpt, *head, *xs, *outs)
    else:
        half_kernel(name).launch((blocks_for(segs * cols, 128) + 1, 1, count + 1), 128, *head, *xs, *outs)
    for w in range(4):
        host_out = rt.to_host(outs[w], np.float32, out_count + tail)
        if w >= count:
            assert np.all(host_out == SENTINEL), (name, w)
            continue
        assert np.all(host_out[out_count:] == SENTINEL)
        ref = rt.malloc(4 * out_count)
        if once:
            half_kernel(V7_X4[name]).launch(blocks_for(cols, cpt), segs * cpt, u32(rows), u32(cols), u32(cpt), f32(scales[w]), xs[w], ref)
        else:
            half_kernel(V7_X4[name]).launch(blocks_for(segs * cols, 128), 128, u32(rows), u32(cols), f32(scales[w]), xs[w], ref)
        assert_bitwise(host_out[:out_count], rt.to_host(ref, np.float32, out_count))


@pytest.mark.parametrize("M,N,K", [(1, 1, 1), (1, 81, 7), (333, 1, 65), (130, 70, 33), (64, 64, 64), (300, 517, 5),
                                   (1000, 200, 129)])
def test_matmul_half_nt_relu16_h16only_kernel(M, N, K):
    """matmul_half_nt_relu16_h16only:C16 = half(Y16 > 0 ? A·Bᵀ : 0)。和同样位置舍入的参照逐位相同:matmul_half_nt 写出 float,
    再 linear_grad_relu 拿「Y16 转回 float」当掩码转 half(就是 HALF_DC 关着时 MLP 节点的那一串)。和 float64 比:A·Bᵀ 的 float 累加
    误差 ≤ γ_K·(|A|·|B|ᵀ),再舍入成 half 一次(rounded_bound);被挡住的格子正好是 0。Y16 里有 ±0、±2⁻²⁴、NaN、±inf。
    grid 每一维多发一块,C16 带哨兵尾巴。"""
    r = np.random.default_rng(M * 7 + N + K)
    A = (r.standard_normal((M, K)) * 0.5).astype(np.float16)
    Bt = (r.standard_normal((N, K)) * 0.5).astype(np.float16)
    Y16 = tiny_half((M, N), M + N)
    a, b, y16 = rt.to_device(A), rt.to_device(Bt), rt.to_device(Y16)
    n, tail = M * N, 64 * N + 128
    c16 = half_with_tail(n, tail)
    half_kernel("matmul_half_nt_relu16_h16only").launch((blocks_for(N, 64) + 1, blocks_for(M, 64) + 1), 128,
                                                        u32(M), u32(N), u32(K), a, b, y16, c16)
    assert_half_tail(c16, n, tail)
    got = rt.to_host(c16, np.float16, n)
    plain = lh.matmul(a, b, 1, M, N, K, trans_b=True)
    want16, _, _ = lh.linear_grad(plain, M, N, y=as_float_on_device(Y16))
    assert_bitwise(got, rt.to_host(want16, np.float16, n))
    mask = (Y16.astype(np.float32) > 0).reshape(-1)
    exact = ref64(A.astype(np.float64), Bt.astype(np.float64).T).reshape(-1)
    err = gamma(K) * ref64(np.abs(A.astype(np.float64)), np.abs(Bt.astype(np.float64)).T).reshape(-1)
    g = got.astype(np.float64)
    assert np.all(g[~mask] == 0)
    assert np.all(np.abs(g[mask] - exact[mask]) <= rounded_bound(exact[mask], err[mask]))


@pytest.mark.parametrize("M,N,K", LINEAR_SHAPES)
def test_linear_half_bias_relu_h16only_kernel(M, N, K):
    """linear_half_bias_relu_h16only(MLP 节点里 fc 的前向,只写 half):和 linear_half_bias_relu_h16 写出的 C16 逐位相同(那个和
    不融合的一串逐位比过),也就是和「写出 float、再 float_to_half」逐位相同;和 float64 比:A·B + bias 的误差照 test_linear_half_kernel
    (γ_K·P 加一次加法的舍入),relu 不放大误差,再舍入成 half 一次。grid 每一维多发一块,C16 带哨兵尾巴。"""
    A, B, bias, _ = linear_inputs(M, N, K, seed=M + 3 * N + K)
    a, b, bb = rt.to_device(A), rt.to_device(B), rt.to_device(bias)
    n, tail = M * N, 64 * N + 128
    c16 = half_with_tail(n, tail)
    half_kernel("linear_half_bias_relu_h16only").launch((blocks_for(N, 64) + 1, blocks_for(M, 64) + 1), 128,
                                                        u32(M), u32(N), u32(K), a, b, bb, c16)
    assert_half_tail(c16, n, tail)
    got = rt.to_host(c16, np.float16, n)
    _, want16 = lh.linear(a, b, M, N, K, bias=bb, relu=True, half_out=True)
    assert_bitwise(got, rt.to_host(want16, np.float16, n))
    Ah, Bh = A.astype(np.float64), B.astype(np.float64)
    P = ref64(np.abs(Ah), np.abs(Bh))
    exact = np.maximum(ref64(Ah, Bh) + bias, 0.0).reshape(-1)
    err = (gamma(K) * P + 2.01 * 2.0 ** -24 * (P + np.abs(bias))).reshape(-1)
    assert np.all(np.abs(got.astype(np.float64) - exact) <= rounded_bound(exact, err))


@pytest.mark.parametrize("B,H,T,D", ATTN_SHAPES, ids=ATTN_IDS)
def test_attention_tn_h16only_against_numpy(B, H, T, D):
    """attention_tn_h16only(反向的 dV = P16ᵀ·dO、dK = dS16ᵀ·Q 只写 half)和 float64 比:第 g 组写进 [B·T × C] 的位置,
    值 = Σ_k P_g[k, i]·V[b·T + k, h·D + j],float 累加误差 ≤ γ_T·(|P_g|ᵀ·|V_g|),再舍入成 half 一次。和旧 kernel 链的逐位比较、
    哨兵、只发一组时别的头的列不许动,在 test_attention_mix_kernels 里(它的参数表带上了这个 kernel)。"""
    n, C, rows = B * H, H * D, B * T
    r = np.random.default_rng(B * 100 + H * 10 + T + D)
    P = (np.abs(r.standard_normal((n, T, T))) * 0.3).astype(np.float16)
    V = (r.standard_normal((rows, C)) * 0.5).astype(np.float16)
    got = host(lh.attention_mix(rt.to_device(P), rt.to_device(V), B, H, T, D, trans_a=True, half_out=True), rows * C, True)
    got = got.astype(np.float64).reshape(B, T, H, D)
    Ph, Vh = P.astype(np.float64).reshape(B, H, T, T), V.astype(np.float64).reshape(B, T, H, D)
    exact = np.einsum("bhki,bkhj->bihj", Ph, Vh)
    err = gamma(T) * np.einsum("bhki,bkhj->bihj", np.abs(Ph), np.abs(Vh))
    assert np.all(np.abs(got - exact) <= rounded_bound(exact, err))


def softmax_backward_bound(Y, DY, scale, err_dy=None):
    """softmax 反向 dx = scale·y·(dy - Σ_j y·dy)(每行只看 j ≤ r % cols)在 float 里算、再舍入成 half 的误差界。Y 按精确值给
    (half 转成的 float64),DY 是 kernel 用的 dy 的精确值,err_dy 是 kernel 里 dy 本身的误差(dy 由矩阵乘现算时 ≤ γ_D·|dO|·|V|ᵀ,
    直接给的时候是 0)。推法:dot 是 n = r % cols + 1 项乘积顺着加,|dot_f - dot| ≤ Σ|y|·err_dy + γ_n·Σ|y|·(|dy| + err_dy);
    t = dy - dot 再减一次(相对 u);v = (scale·y)·t 两次乘法(γ_2);最后舍入成 half(rounded_bound)。返回 (精确值, 界, 掩码)。"""
    rows, cols = Y.shape
    j = np.arange(cols)[None, :]
    mask = j <= (np.arange(rows) % cols)[:, None]
    e_dy = np.zeros_like(DY) if err_dy is None else err_dy
    Ym = np.where(mask, Y, 0.0)
    dot = np.sum(Ym * DY, axis=1, keepdims=True)
    n_terms = (np.arange(rows) % cols + 1)[:, None]
    e_dot = np.sum(np.abs(Ym) * e_dy, axis=1, keepdims=True) + \
        (n_terms * 2.0 ** -24 / (1 - n_terms * 2.0 ** -24)) * np.sum(np.abs(Ym) * (np.abs(DY) + e_dy), axis=1, keepdims=True)
    t = DY - dot
    e_t = e_dy + e_dot + 2.0 ** -24 * (np.abs(t) + e_dy + e_dot)
    sy = np.abs(scale * Y)
    err = sy * e_t + gamma(2) * sy * (np.abs(t) + e_t)
    exact = np.where(mask, scale * Y * t, 0.0)
    return exact, np.where(mask, rounded_bound(exact, err), 0.0), mask


@pytest.mark.parametrize("rows,cols", [(1, 1), (17, 17), (63 * 2, 63), (65 * 3, 65), (257, 257), (300, 1)])
@pytest.mark.parametrize("amp", [1.0, 40.0])
@pytest.mark.parametrize("block", [96, 256])
def test_causal_softmax_backward_y16_kernel(rows, cols, amp, block):
    """causal_softmax_backward_y16(y 是只存 half 的权重 P16):和 causal_softmax_backward_h16only 拿「y16 转回 float」当 y 逐位相同
    (值域放大到 40 倍,夹 NaN、±inf、±0);y 是真的 softmax 输出(舍入成 half)、dy 有限时和 float64 比(softmax_backward_bound)。
    grid 多发一个 block,dx16 带哨兵尾巴。"""
    from opencuda import layer3_transformer as lt
    scale = 0.125
    x = rt.to_device(float_specials((rows, cols), rows, amp))
    dy = rt.to_device(float_specials((rows, cols), cols, amp))
    Y16 = rt.to_host(lh.to_half(lt.causal_softmax(x, rows, cols, scale), rows * cols), np.float16, rows * cols)
    y16, yf = rt.to_device(Y16), as_float_on_device(Y16)
    n, tail, grid = rows * cols, 256, blocks_for(rows, block) + 1
    dx16 = half_with_tail(n, tail)
    half_kernel("causal_softmax_backward_y16").launch(grid, block, u32(rows), u32(cols), f32(scale), y16, dy, dx16)
    assert_half_tail(dx16, n, tail)
    assert_bitwise(host(dx16, n, True), host(lh.causal_softmax_backward(yf, dy, rows, cols, scale), n, True))
    r = np.random.default_rng(rows + cols)
    X, DY = (r.standard_normal((rows, cols)) * amp).astype(np.float32), r.standard_normal((rows, cols)).astype(np.float32)
    Y16 = rt.to_host(lh.to_half(lt.causal_softmax(rt.to_device(X), rows, cols, scale), n), np.float16, (rows, cols))
    got = host(lh.causal_softmax_backward(rt.to_device(Y16), rt.to_device(DY), rows, cols, scale, y_half=True), n, True)
    exact, bound, mask = softmax_backward_bound(Y16.astype(np.float64), DY.astype(np.float64), scale)
    g = got.astype(np.float64).reshape(rows, cols)
    assert np.all(g[~mask] == 0) and np.all(np.abs(g - exact) <= bound)


@pytest.mark.parametrize("B,H,T,D", ATTN_SHAPES, ids=ATTN_IDS)
@pytest.mark.parametrize("amp", [0.5, 8.0])
def test_attention_softmax_backward_y16_kernel(B, H, T, D, amp):
    """attention_softmax_backward_y16(dP = dO·Vᵀ 并进 softmax 的反向,y 是只存 half 的 P16):和 attention_softmax_backward 拿
    「P16 转回 float」当 y 逐位相同(dO、V 里夹 NaN、±inf);有限输入时和 float64 比:dP 的 float 累加误差 ≤ γ_D·(|dO|·|V|ᵀ),其余照
    softmax_backward_bound。grid 每一维多发一块(x 也多发),dS16 带哨兵尾巴。"""
    n, C, rows = B * H, H * D, B * T
    r = np.random.default_rng(B * 1000 + T + 7)
    q, k, do, v = (rt.to_device(half_specials((rows, C), int(seed), amp)) for seed in r.integers(0, 2 ** 31, 4))
    scale = 1.0 / math.sqrt(D)
    _, P16 = lh.attention_softmax(q, k, B, H, T, D, scale, keep_float=False)
    P16h = host(P16, n * T * T, True)
    m, tail = n * T * T, 64 * T + 128
    grid = (2, blocks_for(T, 64) + 1, n + 1)
    ds = half_with_tail(m, tail)
    half_kernel("attention_softmax_backward_y16").launch(grid, 128, u32(n), u32(H), u32(T), u32(D), do, v, f32(scale), P16, ds)
    assert_half_tail(ds, m, tail)
    want = lh.attention_softmax_backward(do, v, as_float_on_device(P16h), B, H, T, D, scale)
    assert_bitwise(host(ds, m, True), host(want, m, True))
    # 有限输入和 float64 比
    Q, K, DO, V = ((r.standard_normal((rows, C)) * amp).astype(np.float16) for _ in range(4))
    _, P16 = lh.attention_softmax(rt.to_device(Q), rt.to_device(K), B, H, T, D, scale, keep_float=False)
    got = host(lh.attention_softmax_backward(rt.to_device(DO), rt.to_device(V), P16, B, H, T, D, scale, y_half=True), m, True)
    Y = host(P16, m, True).astype(np.float64).reshape(n, T, T)
    DOh, Vh = DO.astype(np.float64).reshape(B, T, H, D), V.astype(np.float64).reshape(B, T, H, D)
    dP = np.einsum("bihd,bjhd->bhij", DOh, Vh).reshape(n, T, T)
    e_dP = gamma(D) * np.einsum("bihd,bjhd->bhij", np.abs(DOh), np.abs(Vh)).reshape(n, T, T)
    g = got.astype(np.float64).reshape(n, T, T)
    for grp in range(n):
        exact, bound, mask = softmax_backward_bound(Y[grp], dP[grp], scale, e_dP[grp])
        assert np.all(g[grp][~mask] == 0) and np.all(np.abs(g[grp] - exact) <= bound), grp


def v7_kernel_calls(seed):
    """第 7 版每个新 kernel 经第 3 层的一次调用(每项只发那一个 kernel),返回 [(名字, 调用函数)]:调用函数返回输出 buffer 的列表。"""
    r = np.random.default_rng(seed)
    B, H, T, D = 2, 3, 70, 5
    n, C, rows = B * H, H * D, B * T
    x16 = rt.to_device(half_specials((300, 33), seed, 4.0))
    x16s = [rt.to_device(half_specials((200, 33), seed + i, 4.0)) for i in range(3)]
    x16b = [rt.to_device(half_specials((300, 33), seed + 10 + i, 4.0)) for i in range(3)]
    g = rt.to_device(r.standard_normal(300 * 33).astype(np.float32))
    y16 = rt.to_device(tiny_half((300, 33), seed + 3))
    M, N, K = 130, 70, 33
    a, bt = rt.to_device((r.standard_normal(M * K) * 0.5).astype(np.float16)), rt.to_device((r.standard_normal(N * K) * 0.5).astype(np.float16))
    ym = rt.to_device(tiny_half((M, N), seed + 4))
    w, bias = rt.to_device((r.standard_normal(K * N) * 0.5).astype(np.float16)), rt.to_device(r.standard_normal(N).astype(np.float32))
    p16 = rt.to_device(half_specials((n, T, T), seed + 7))
    hv, hd = (rt.to_device(half_specials((rows, C), int(s))) for s in r.integers(0, 2 ** 31, 2))
    xf = rt.to_device(float_specials((n * T, T), seed + 8, 4.0))
    return [("column_sum_h16", lambda: [lh.column_sum_half(x16s[0], 200, 33, 0.5)]),
            ("column_sum_h16_once", lambda: [lh.column_sum_half(x16, 300, 33, 0.5, once=True)]),
            ("column_sum_h16_x4", lambda: lh.column_sum_half_x4(x16s, 200, 33, [0.5, 1.0, 2.0])),
            ("column_sum_h16_once_x4", lambda: lh.column_sum_half_x4(x16b, 300, 33, [0.5, 1.0, 2.0], once=True)),
            ("linear_grad_relu16", lambda: [b for b in lh.linear_grad(g, 200, 33, y=y16, y_half=True, scale=0.5) if b is not None]),
            ("linear_grad_relu16_once", lambda: [b for b in lh.linear_grad(g, 300, 33, y=y16, y_half=True, scale=0.5, once=True)
                                                 if b is not None]),
            ("matmul_half_nt_relu16_h16only", lambda: [lh.matmul(a, bt, 1, M, N, K, trans_b=True, half_out=True, relu_y16=ym)]),
            ("linear_half_bias_relu_h16only", lambda: [lh.linear(a, w, M, N, K, bias=bias, relu=True, float_out=False)[1]]),
            ("attention_tn_h16only", lambda: [lh.attention_mix(p16, hv, B, H, T, D, trans_a=True, half_out=True)]),
            ("causal_softmax_backward_y16", lambda: [lh.causal_softmax_backward(p16, xf, n * T, T, 0.3, y_half=True)]),
            ("attention_softmax_backward_y16", lambda: [lh.attention_softmax_backward(hd, hv, p16, B, H, T, D, 0.3, y_half=True)])]


def test_v7_kernels_cover_every_new_kernel(launches):
    """v7_kernel_calls 每一项真的只发了那一个 kernel(下面几个测试靠它覆盖到第 7 版的每个新 kernel)。"""
    for name, call in v7_kernel_calls(1):
        launches.clear()
        call()
        assert [k for k, _ in launches] == [name]


def test_v7_kernels_repeated_without_sync():
    """每个新 kernel 连发 100 次、各写各的输出、中间不同步:每次结果逐位相同。"""
    for name, call in v7_kernel_calls(2):
        outs = [call() for _ in range(100)]
        first = [rt.to_host(b, np.uint8, b.nbytes) for b in outs[0]]
        for o in outs[1:]:
            for got, want in zip(o, first):
                np.testing.assert_array_equal(rt.to_host(got, np.uint8, got.nbytes), want, err_msg=name)


def test_v7_kernels_write_every_output_byte(monkeypatch):
    """输出拿缓存里带旧数据的 buffer(从缓存拿到的先整块填 0xFF:float、half 都是 NaN)和拿全新的(全 0)结果逐位相同。"""
    for name, call in v7_kernel_calls(3):
        want = [rt.to_host(b, np.uint8, b.nbytes) for b in call()]
        real_malloc, poisoned = rt.malloc, []

        def malloc(nbytes):
            before = rt._cached_bytes
            buf = real_malloc(nbytes)
            if rt._cached_bytes < before:
                rt.synchronize()
                buf._host(np.uint8, nbytes)[:] = 0xFF
                poisoned.append(nbytes)
            return buf
        rt.synchronize()
        monkeypatch.setattr(rt, "malloc", malloc)
        got = call()
        monkeypatch.undo()
        assert sum(b.nbytes for b in got) <= sum(poisoned), name
        for gb, wb in zip(got, want):
            np.testing.assert_array_equal(rt.to_host(gb, np.uint8, gb.nbytes), wb, err_msg=name)


def test_v7_kernels_launch_exactly_128_threads(monkeypatch):
    """用到 matmul2d 的四个新 kernel 都按 128 个线程发(少发不报错,静默算错)。"""
    seen = []
    real_launch = rt.Kernel.launch

    def spy(kernel, grid, block, *args):
        seen.append((kernel.name, rt._dim3(block, "block")))
        return real_launch(kernel, grid, block, *args)
    monkeypatch.setattr(rt.Kernel, "launch", spy)
    calls = dict(v7_kernel_calls(4))
    for name in ("matmul_half_nt_relu16_h16only", "linear_half_bias_relu_h16only", "attention_tn_h16only",
                 "attention_softmax_backward_y16"):
        seen.clear()
        calls[name]()
        assert seen == [(name, (128, 1, 1))]


# ---------------------------------------------------------------- 第 3 层
@pytest.mark.parametrize("rows,cols", [(17, 33), (300, 33), (4096, 128), (4111, 81), (8192, 5), (16384, 3), (65536, 2), (70001, 2)])
@pytest.mark.parametrize("limit", [16, 256])
def test_layer3_column_sum_half(rows, cols, limit, launches, monkeypatch):
    """layer3_half.column_sum_half:和「x16 转回 float、再 column_sum(…, scale)」逐位相同(once 开不开都是);段数在 2 到
    ONCE_SEGMENT_LIMIT 之间且 once 时只发 column_sum_h16_once,否则第一轮 column_sum_h16、后面几轮 column_sum_scale(70001 行三轮)。
    column_sum_half_x4 每份和单独调逐位相同,每一轮只发一次;linear_grad(…, y_half=True) 和 y 转回 float 时逐位相同。"""
    monkeypatch.setattr(lh, "ONCE_SEGMENT_LIMIT", limit)
    segs = blocks_for(rows, 256)
    rounds = 1 if rows <= 256 else 2 if rows <= 65536 else 3
    used = 2 <= segs <= min(limit, 256)
    X16 = half_specials((rows, cols), rows + cols, 4.0)
    x16, xf = rt.to_device(X16), as_float_on_device(X16)
    s = 2.0 ** -14
    want = blas.download(lh.column_sum(xf, rows, cols, s), np.float32, cols)
    for once in (False, True):
        launches.clear()
        got = blas.download(lh.column_sum_half(x16, rows, cols, s, once=once), np.float32, cols)
        assert_bitwise(got, want)
        names = [n for n, _ in launches]
        assert names == (["column_sum_h16_once"] if once and used else ["column_sum_h16"] + ["column_sum_scale"] * (rounds - 1))
        xs = [x16, rt.to_device(half_specials((rows, cols), 7, 1.0)), x16]
        launches.clear()
        outs = lh.column_sum_half_x4(xs, rows, cols, [s, 1.0, 0.5], once=once)
        names = [n for n, _ in launches]
        assert names == (["column_sum_h16_once_x4"] if once and used else ["column_sum_h16_x4"] + ["column_sum_scale_x4"] * (rounds - 1))
        for x, sc, o in zip(xs, [s, 1.0, 0.5], outs):
            assert_bitwise(blas.download(o, np.float32, cols), blas.download(lh.column_sum_half(x, rows, cols, sc), np.float32, cols))
    if rows <= 65536:
        g = blas.upload(np.random.default_rng(rows).standard_normal((rows, cols)).astype(np.float32))
        Y16 = tiny_half((rows, cols), cols)
        for once in (False, True):
            launches.clear()
            a = lh.linear_grad(g, rows, cols, y=rt.to_device(Y16), y_half=True, scale=s, once=once)
            names = [n for n, _ in launches]
            assert names[0] == ("linear_grad_relu16_once" if once and used else "linear_grad_relu16")
            b = lh.linear_grad(g, rows, cols, y=as_float_on_device(Y16), scale=s, once=once)
            assert_bitwise(blas.download(a[0], np.float16, rows * cols), blas.download(b[0], np.float16, rows * cols))
            assert_bitwise(blas.download(a[2], np.float32, cols), blas.download(b[2], np.float32, cols))


def test_layer3_half_input_scale_lands_on_the_last_round():
    """只存 half 的输入按列求和时 1/S 也只乘在最后:第 0 行 60000、第 256 行 -60000(两段,half 能存),scale = 2¹¹³。加完再乘是 0;
    乘在部分和上会各自溢出成 ±inf(60000·2¹¹³ > float 的上限),加起来是 NaN。两轮、一次做完、几份一起三种都查。"""
    rows, cols = 300, 2
    X = np.zeros((rows, cols), np.float16)
    X[0, 0], X[256, 0] = 60000.0, -60000.0
    X[:, 1] = 1.0
    x = rt.to_device(X)
    want = [0.0, 300.0 * 2.0 ** 113]
    for once in (False, True):
        np.testing.assert_array_equal(blas.download(lh.column_sum_half(x, rows, cols, 2.0 ** 113, once=once), np.float32, cols), want)
        for got in lh.column_sum_half_x4([x, x], rows, cols, [2.0 ** 113, 2.0 ** 113], once=once):
            np.testing.assert_array_equal(blas.download(got, np.float32, cols), want)


def test_layer3_v7_argument_checks():
    big = rt.to_device(np.zeros(1000, np.float16))
    f32buf = rt.to_device(np.zeros(1000, np.float32))
    with pytest.raises(ValueError, match="relu_y16 只和 half_out"):
        lh.matmul(big, big, 1, 4, 5, 6, trans_b=True, relu_y16=big)
    with pytest.raises(ValueError, match="relu_y16 应该有"):
        lh.matmul(big, big, 1, 40, 50, 6, trans_b=True, half_out=True, relu_y16=rt.to_device(np.zeros(10, np.float16)))
    with pytest.raises(ValueError, match="y_half 只做了"):
        lh.linear_grad(f32buf, 10, 5, y_half=True)
    with pytest.raises(ValueError, match="y_half 只做了"):
        lh.linear_grad(f32buf, 10, 5, y=big, write_gz=True, y_half=True)
    with pytest.raises(ValueError, match="x16 应该有"):
        lh.column_sum_half(rt.to_device(np.zeros(10, np.float16)), 4, 5)
    with pytest.raises(ValueError, match="scale"):
        lh.column_sum_half_x4([big, big], 4, 5, [1.0])
    with pytest.raises(ValueError, match="1 到 4 份"):
        lh.column_sum_half_x4([big] * 5, 4, 5, [1.0] * 5)


# ---------------------------------------------------------------- 第 4 层:四个开关真的起作用、只改了该改的那几个数
V7_GPT = dict(vocab=67, context=70, width=30, heads=3, layers=2)   # 每头 D = 10,T = 70 跨过 64,batch 4 → 280 行(两段)


@pytest.fixture
def v7(monkeypatch):
    """set(on) 把第 7 版的四个开关设成「on 里的开、其余关」(别的开关保持默认的全开);测试结束自动换回。"""
    def set_on(on):
        for name in V7_SWITCHES:
            monkeypatch.setattr(half, name, name in on)
    return set_on


def gpt_param_names(model):
    """和 model.parameters() 同样顺序的名字,比如 "b1.query.bias"(第 1 块的 q 的 bias)、"head.weight"。"""
    names = ["token_table", "position_table"]
    for i, _ in enumerate(model.blocks):
        for mod in ("ln1", "query", "key", "value", "proj", "ln2", "fc", "out"):
            names += [f"b{i}.{mod}.{p}" for p in (("gamma", "beta") if mod.startswith("ln") else ("weight", "bias"))]
    return names + ["ln_f.gamma", "ln_f.beta", "head.weight", "head.bias"]


def v7_gpt_once(on, set_on, launches, seed=0):
    """V7_GPT 前向、反向一次(half,带缩放),返回 (前向发的 kernel 名, 反向发的, {参数名: 梯度}, loss)。"""
    set_on(on)
    model = GPT(**V7_GPT, seed=seed)
    randomize(model, seed=seed + 1)
    r = np.random.default_rng(seed)
    idx = r.integers(0, V7_GPT["vocab"], (4, V7_GPT["context"]))
    labels = Tensor.from_numpy(r.integers(0, V7_GPT["vocab"], 4 * V7_GPT["context"]).astype(np.uint32))
    launches.clear()
    loss = cross_entropy(model(idx), labels)
    forward = [name for name, _ in launches]
    launches.clear()
    loss.backward()
    grads = dict(zip(gpt_param_names(model), (p.grad.numpy() for p in model.parameters())))
    return forward, [name for name, _ in launches], grads, loss.numpy()


@pytest.mark.parametrize("switch", V7_SWITCHES)
def test_each_v7_switch_changes_only_what_it_should(switch, half_mode, v7, launches):
    """每个开关:只开它(HALF_DC 连同 FUSE_MLP)、和对照(全关;HALF_DC 的对照是只开 FUSE_MLP)比:
    * 发的 kernel 按这个开关该有的样子变了;
    * loss 逐位相同(四个开关都只改反向,前向的数一个没变);
    * 梯度只在该变的参数上变(其余逐位相同):HALF_P 是最后一块的 q、k 两路(Wq、bq、Wk、bk、ln1)以及更上游的一切,最后一块的
      v、proj、MLP、ln2 和 ln_f、head 不变;FUSE_MLP 什么都不变(掩码 half(y) > 0 和 y > 0 只在 0 < y ≤ 2⁻²⁵ 时不同,这里没有);
      HALF_DC 只有每块 fc 的 bias;HALF_DQKV 只有每块 q、k、v 的 bias(bias 的梯度不往别处传)。"""
    layers = V7_GPT["layers"]
    base = {"FUSE_MLP"} if switch == "HALF_DC" else set()
    f_on, b_on, g_on, l_on = v7_gpt_once(base | {switch}, v7, launches)
    f_off, b_off, g_off, l_off = v7_gpt_once(base, v7, launches)
    assert_bitwise(l_on, l_off)
    changed = {name for name in g_on if not np.array_equal(bits(g_on[name]), bits(g_off[name]))}
    last = f"b{layers - 1}."
    if switch == "HALF_P":
        assert f_on.count("attention_softmax_h16only") == layers and "attention_softmax" not in f_on
        assert b_on.count("attention_softmax_backward_y16") == layers and "attention_softmax_backward" not in b_on
        keep = {last + m for m in ("value.weight", "value.bias", "proj.weight", "proj.bias", "ln2.gamma", "ln2.beta",
                                   "fc.weight", "fc.bias", "out.weight", "out.bias")} | {"ln_f.gamma", "ln_f.beta", "head.weight", "head.bias"}
        assert changed == set(g_on) - keep
    elif switch == "FUSE_MLP":
        assert f_on.count("linear_half_bias_relu_h16only") == layers and "linear_half_bias_relu_h16" not in f_on
        assert sum(b_on.count(k) for k in ("linear_grad_relu16", "linear_grad_relu16_once")) == layers
        assert not {"linear_grad_relu", "linear_grad_relu_once"} & set(b_on)
        assert f_on.count("float_to_half") == f_off.count("float_to_half")   # 节点用 ln2 写好的 half 副本,不多转
        assert changed == set()
    elif switch == "HALF_DC":
        assert b_on.count("matmul_half_nt_relu16_h16only") == layers
        assert not {"linear_grad_relu16", "linear_grad_relu16_once"} & set(b_on)
        assert sum(b_on.count(k) for k in ("column_sum_h16", "column_sum_h16_once")) == layers
        assert changed == {f"b{i}.fc.bias" for i in range(layers)}
    else:
        assert b_on.count("attention_tn_h16only") == 2 * layers and b_on.count("attention_nn_h16only") == layers
        assert "attention_tn" not in b_on and "attention_nn" not in b_on
        assert sum(b_on.count(k) for k in ("column_sum_h16_x4", "column_sum_h16_once_x4")) == layers
        assert not {"linear_grad_x4", "linear_grad_once_x4"} & set(b_on)
        assert changed == {f"b{i}.{m}.bias" for i in range(layers) for m in ("query", "key", "value")}


def test_all_v7_switches_off_is_the_old_path(half_mode, v7, launches):
    """四个开关全关时一个第 7 版的新 kernel 都不发(就是第 6 版的做法;和改动前的代码逐位相同,开发时在 S、M、L 上训练比过)。"""
    new = {"column_sum_h16", "column_sum_h16_once", "column_sum_h16_x4", "column_sum_h16_once_x4", "linear_grad_relu16",
           "linear_grad_relu16_once", "matmul_half_nt_relu16_h16only", "linear_half_bias_relu_h16only", "attention_tn_h16only",
           "causal_softmax_backward_y16", "attention_softmax_backward_y16"}
    forward, backward, _, _ = v7_gpt_once(set(), v7, launches)
    assert not new & set(forward + backward)
    forward, backward, _, _ = v7_gpt_once(set(V7_SWITCHES), v7, launches)
    assert {"linear_half_bias_relu_h16only", "attention_softmax_backward_y16", "matmul_half_nt_relu16_h16only",
            "attention_tn_h16only"} <= set(forward + backward)


# ---------------------------------------------------------------- MLP 合成一个节点(FUSE_MLP、HALF_DC)和不合并的比
MLP_CASES = ["plain", "no_residual", "h_is_residual", "h_leaf", "res_no_grad", "res_leaf", "param_no_grad", "h_no_grad",
             "h_used_elsewhere", "param_used_elsewhere", "res_pending", "res_pending_alias", "fc_only", "out_only", "res_only",
             "b1_only", "fc_is_out", "h_is_weight", "shared_input"]


def mlp_case(case, fuse, rows=34, naive_backward=False):
    """MLP 的两种做法(合成一个节点 fused_mlp / 不合并:fc 带 relu、写 half 副本,out 带残差)算同一个小例子的前向、反向,
    返回 (输出, 各叶子的梯度, loss, 叶子, 不合并时 fc 的输出(合成时 None))。case 决定怎么接(见 MLP_CASES):默认 h = Linear(x)、
    residual = x;fc_is_out 是 fc、out 用同一个 Linear(参数当两个角色,这时 H = C);h_is_weight 是 h 同时是 fc 的权重
    (x 是 C × C 的叶子)。rows = 32 时每个 dW 拆 K,34 时不拆。naive_backward 时在 half 下建图、换成 naive 再 backward(不缩放)。"""
    from opencuda.layer4_transformer import add, fused_mlp
    C = 15
    H = C if case in ("fc_is_out", "h_is_weight") else 4 * C
    if case == "h_is_weight":
        rows = C
    r = np.random.default_rng(8)
    fc, out_l = Linear(C, H, r), Linear(H, C, r)
    for layer, width in ((fc, H), (out_l, C)):   # bias 也随机,别让 0 盖住广播方向的错
        layer.bias = Tensor.from_numpy(r.uniform(-0.5, 0.5, width).astype(np.float32), requires_grad=True)
    if case == "fc_is_out":
        out_l = fc
    extra = Linear(C, C, np.random.default_rng(10))
    X, R = r.standard_normal((rows, C)).astype(np.float32), r.standard_normal((rows, C)).astype(np.float32)
    frozen_x = ("h_no_grad", "fc_only", "out_only", "res_only", "b1_only")
    x = Tensor.from_numpy(X, requires_grad=case not in frozen_x)
    if case == "param_no_grad":
        fc.weight.requires_grad = False
        out_l.bias.requires_grad = False
    trainable = {"fc_only": ("W1", "b1"), "out_only": ("W2", "b2"), "res_only": (), "b1_only": ("b1",)}.get(case)
    if trainable is not None:
        for name, p in (("W1", fc.weight), ("b1", fc.bias), ("W2", out_l.weight), ("b2", out_l.bias)):
            p.requires_grad = name in trainable
    h, residual = linear(Linear(C, C, np.random.default_rng(9)), x), x
    if case in ("h_is_residual", "h_no_grad", "res_pending_alias", "fc_only", "out_only", "b1_only", "h_is_weight"):
        h = x
        if case == "h_is_weight":
            fc.weight = x
    elif case == "res_only":
        h, residual = Tensor.from_numpy(X), Tensor.from_numpy(R, requires_grad=True)
    elif case == "h_leaf":
        h, residual = x, Tensor.from_numpy(R, requires_grad=True)
    elif case in ("res_no_grad", "res_leaf"):
        residual = Tensor.from_numpy(R, requires_grad=case == "res_leaf")
    elif case == "no_residual":
        residual = None
    elif case == "shared_input":   # 同 attention_case:residual、h 是两个读 x 的运算,x 还有一条先处理的路,三份梯度的先后看 parents 的顺序
        residual = linear(Linear(C, C, np.random.default_rng(11)), x)
    a = None
    if fuse:
        out = fused_mlp(h, (fc, out_l), residual=residual)
    else:
        a = linear(fc, h, relu=True, half_copy=True)
        out = linear(out_l, a, residual=residual)
    if case in ("res_pending", "res_pending_alias"):   # residual 另有用处、先处理
        out = add(add(out, residual), linear(extra, residual))
    if case == "h_used_elsewhere":
        out = add(add(out, h), linear(extra, h))
    if case == "param_used_elsewhere":                 # fc、out 在节点外又用了一次(先处理)
        out = add(out, linear(out_l, linear(fc, out, relu=True)))
    if case == "shared_input":
        out = add(out, linear(Linear(C, C, np.random.default_rng(12)), x))
    extra_leaf = residual is not None and residual._backward is None   # 不是叶子的 residual 没有 .grad
    loss = cross_entropy(out, Tensor.from_numpy(np.arange(rows, dtype=np.uint32) % C))
    if naive_backward:
        half.set_matmul("naive")
    try:
        loss.backward()
    finally:
        half.set_matmul("half")
    leaves = []
    for t in [x, fc.weight, fc.bias, out_l.weight, out_l.bias] + ([residual] if extra_leaf else []):
        if all(t is not u for u in leaves):
            leaves.append(t)
    assert all(t.requires_grad == (t.grad is not None) for t in leaves)
    return out.numpy(), [None if t.grad is None else t.grad.numpy() for t in leaves], loss.numpy(), leaves, \
        (None if a is None else a.numpy()), fc


def capture_inside(monkeypatch, node_name, targets):
    """在节点(half.<node_name>)的反向闭包执行期间,记下 targets(layer3_half 的函数名)每次被调的参数;返回记录的列表,
    每项 (函数名, args, kwargs, 节点收到的 grad buffer)。只改这个测试里的模块对象(monkeypatch 会换回去)。"""
    calls, inside = [], [None]
    real_node = getattr(half, node_name)

    def node(*args, **kwargs):
        out, backward = real_node(*args, **kwargs)
        if backward is None:
            return out, None

        def wrapped(grad, unscale_for=None, pending=None):
            inside[0] = grad
            try:
                return backward(grad, unscale_for, pending)
            finally:
                inside[0] = None
        return out, half.with_hints(wrapped, always=True)
    monkeypatch.setattr(half, node_name, node)
    for fname in targets:
        real = getattr(lh, fname)

        def spy(*args, real=real, fname=fname, **kwargs):
            if inside[0] is not None:
                calls.append((fname, args, kwargs, inside[0]))
            return real(*args, **kwargs)
        monkeypatch.setattr(lh, fname, spy)
    return calls


def half_sum_bound(ds, rows):
    """bias 梯度由「舍入成 half 的梯度」求和、和由 float 的梯度求和,两者之差的界(每列,还在缩放后的单位里):
    Σ_r |half(d) - d|(每项的舍入,主机上精确算)+ γ_rows·Σ|d|(旧的和的累加误差)+ γ_rows·Σ|half(d)|(新的和的累加误差),
    几份梯度加给同一个 bias 时逐份相加。"""
    total = 0.0
    for d in ds:
        d64 = d.astype(np.float64)
        h16 = d.astype(np.float16).astype(np.float64)   # numpy 的 astype 和 GPU 的 float_to_half 逐位相同
        total = total + np.sum(np.abs(h16 - d64), axis=0) + gamma(rows) * (np.sum(np.abs(d64), axis=0) + np.sum(np.abs(h16), axis=0))
    return total


def check_bias_bound(new, old, ds, rows, adds, S=None):
    """new、old 是 bias 的最终梯度(除回了 1/S);ds 是这个 bias 在节点里收到的那几份 float 梯度(缩放后的,主机数组)。
    界 = half_sum_bound / S,另外每次相加(几份梯度先加、或者节点外还有一份)多一次 float 加法的舍入(2⁻²³·|和| 以内)。
    S 默认是 LOSS_SCALE;在 half 下建图、换 naive 再反向时不缩放,S = 1。"""
    delta = half_sum_bound(ds, rows) / (half.LOSS_SCALE if S is None else S)
    bound = delta + adds * 2.0 ** -23 * (np.abs(old) + delta)
    assert np.all(np.abs(new.astype(np.float64) - old) <= bound), np.max(np.abs(new - old) - bound)


@pytest.mark.parametrize("case", MLP_CASES)
@pytest.mark.parametrize("rows", [32, 34])
@pytest.mark.parametrize("v4_switches", ["all", "none"])
def test_fused_mlp_matches_unfused(case, rows, v4_switches, half_mode, monkeypatch):
    """MLP 合成一个节点(FUSE_MLP)和不合并的两个融合 Linear 比,各种接法(见 mlp_case):
    * HALF_DC 关着:输出、loss、每个叶子的梯度逐位相同(唯一可能的差别是掩码 half(y) > 0,只在 0 < y ≤ 2⁻²⁵ 时和 y > 0 不同,
      这里先确认没有这样的 y;有的时候差在哪见 test_fused_mlp_mask_from_half);
    * HALF_DC 开着:除了 fc 的 bias,输出、loss、每个叶子的梯度逐位相同;fc 的 bias 在按舍入推出来的界里(check_bias_bound,
      用的是 HALF_DC 关着时节点里那块 float 的 dc 套过掩码的值)。plain 时还和同样位置舍入的参照逐位比:那块梯度舍入成 half、
      转回 float、再 column_sum(…, 1/S)。
    第 4 版的六个开关全开、全关各比一次(全关时 ABSORB_ADD 不给 pending,节点仍然要拿到 pending 才能按原来的顺序加:with_hints 的 always)。"""
    if v4_switches == "none":
        for name in SWITCHES:
            monkeypatch.setattr(half, name, False)
    o0, g0, l0, leaves, a, fc = mlp_case(case, False, rows)
    assert not np.any((a > 0) & (a <= 2.0 ** -25))
    monkeypatch.setattr(half, "HALF_DC", False)
    calls = capture_inside(monkeypatch, "mlp", ["linear_grad"])
    o1, g1, l1, _, _, _ = mlp_case(case, True, rows)
    for got, want in [(o1, o0), (l1, l0)] + list(zip(g1, g0)):
        assert (got is None) == (want is None)
        if got is not None:
            assert_bitwise(got, want)
    fc_grads = [(args, kw) for name, args, kw, _ in calls if kw.get("y_half")]   # 节点里 fc 那一次(掩码读 half)
    monkeypatch.setattr(half, "HALF_DC", True)
    o2, g2, l2, leaves2, _, fc2 = mlp_case(case, True, rows)
    assert_bitwise(o2, o0)
    assert_bitwise(l2, l0)
    b1_index = [i for i, t in enumerate(leaves2) if t is fc2.bias]
    for i, (got, want) in enumerate(zip(g2, g0)):
        assert (got is None) == (want is None)
        if got is None:
            continue
        if i not in b1_index:
            assert_bitwise(got, want)
            continue
        ds = []
        for args, kw in fc_grads:
            dc, M, Hd = args[0], args[1], args[2]
            y16 = rt.to_host(kw["y"], np.float16, (M, Hd)).astype(np.float32)
            ds.append(np.where(y16 > 0, rt.to_host(dc, np.float32, (M, Hd)), 0.0).astype(np.float32))
        adds = (case == "fc_is_out") + (case == "param_used_elsewhere")   # b1 另外还收到 out 那一路 / 节点外的那一份
        check_bias_bound(got, want, ds, M, adds)
        if case == "plain":
            (args, kw), = fc_grads
            same = lh.column_sum(as_float_on_device(ds[0].astype(np.float16)), args[1], args[2], kw["scale"])
            if kw["scale"] == 1.0:   # FOLD_UNSCALE 关着:1/S 没并进求和,backward() 之后单独乘一次(和它一样用 scale)
                same = lh.scale(same, args[2], 1.0 / half.LOSS_SCALE)
            assert_bitwise(got, blas.download(same, np.float32, got.shape))


def test_fused_mlp_mask_from_half(half_mode, monkeypatch):
    """掩码读的是 half 的 fc 输出:fc 的预激活 y 落在 (0, 2⁻²⁵] 时 half(y) = 0,节点把梯度挡住,不合并的(y > 0)放行。构造:h 有
    几行全是 0,fc 的 bias 有几列是 2⁻²⁶,这几格 y = 2⁻²⁶。差别只该出现在这几格牵连到的数上:fc 的 bias 的那几列(少加了这几格)、
    h 的那几行(dh = gz·W1ᵀ);dW1 = hᵀ·gz 里这几行 h 是 0,不受影响;其余全部逐位相同。(HALF_DC 关着,只看掩码。)"""
    from opencuda.layer4_transformer import fused_mlp
    monkeypatch.setattr(half, "HALF_DC", False)
    C, H, rows = 15, 60, 34
    zero_rows, tiny_cols = [3, 17, 20], [5, 40]
    results = []
    for fuse in (False, True):
        r = np.random.default_rng(12)
        fc, out_l = Linear(C, H, r), Linear(H, C, r)
        bias = r.uniform(-0.5, 0.5, H).astype(np.float32)
        bias[tiny_cols] = 2.0 ** -26
        fc.bias = Tensor.from_numpy(bias, requires_grad=True)
        X = r.standard_normal((rows, C)).astype(np.float32)
        X[zero_rows] = 0.0
        h = Tensor.from_numpy(X, requires_grad=True)
        if fuse:
            out = fused_mlp(h, (fc, out_l))
        else:
            a = linear(fc, h, relu=True, half_copy=True)
            out = linear(out_l, a)
            A = a.numpy()
            tiny = (A > 0) & (A <= 2.0 ** -25)
            assert np.array_equal(np.argwhere(tiny), [[i, j] for i in zero_rows for j in tiny_cols])
        cross_entropy(out, Tensor.from_numpy(np.arange(rows, dtype=np.uint32) % C)).backward()
        results.append({"out": out.numpy(), "dh": h.grad.numpy(), "dW1": fc.weight.grad.numpy(), "db1": fc.bias.grad.numpy(),
                        "dW2": out_l.weight.grad.numpy(), "db2": out_l.bias.grad.numpy()})
    old, new = results
    for key in ("out", "dW1", "dW2", "db2"):
        assert_bitwise(new[key], old[key])
    other_cols = [j for j in range(H) if j not in tiny_cols]
    assert_bitwise(new["db1"][other_cols], old["db1"][other_cols])
    assert np.all(new["db1"][tiny_cols] != old["db1"][tiny_cols])
    other_rows = [i for i in range(rows) if i not in zero_rows]
    assert_bitwise(new["dh"][other_rows], old["dh"][other_rows])
    assert np.any(new["dh"][zero_rows] != old["dh"][zero_rows])


def test_fused_mlp_is_one_node_and_no_grad(half_mode, launches, monkeypatch):
    """合成之后 MLP 是计算图里的一个运算,输入是 (residual,) h、W1、b1、W2、b2 去掉重复的,反向闭包认 always 的提示;形状不对报错。
    no_grad() 里:和不合并的输出逐位相同,fc 只写 half(linear_half_bias_relu_h16only,不合并时 fc 写 float、out 再转一次 half),
    结果上不挂 half 副本、不进计算图。在 half 下建图、换成 naive 再 backward(不缩放):HALF_DC 关着时和不合并的同样这么做逐位相同。"""
    from opencuda.layer4_transformer import fused_mlp
    r = np.random.default_rng(3)
    fc, out_l = Linear(15, 60, r), Linear(60, 15, r)
    h = Tensor.from_numpy(rand(34, 15), requires_grad=True)
    out = fused_mlp(h, (fc, out_l), residual=h)
    assert out._parents == (h, fc.weight, fc.bias, out_l.weight, out_l.bias) and out._backward.hints == "always"
    with pytest.raises(ValueError, match="MLP 的两个 Linear"):
        fused_mlp(h, (out_l, fc))
    with pytest.raises(ValueError, match="residual"):
        fused_mlp(h, (fc, out_l), residual=Tensor.from_numpy(rand(34, 14)))
    X = rand(34, 15)
    outs = []
    for fuse in (False, True):
        with no_grad():
            launches.clear()
            x = Tensor.from_numpy(X)
            out = fused_mlp(x, (fc, out_l), residual=x) if fuse else linear(out_l, linear(fc, x, relu=True, half_copy=True), residual=x)
        names = [n for n, _ in launches]
        assert out._parents == () and out._half is None
        assert ("linear_half_bias_relu_h16only" in names) == fuse and ("linear_half_bias_relu" in names) == (not fuse)
        outs.append(out.numpy())
    assert_bitwise(outs[1], outs[0])
    monkeypatch.setattr(half, "HALF_DC", False)
    grads = []
    for fuse in (False, True):
        half.set_matmul("half")
        x = Tensor.from_numpy(X, requires_grad=True)
        out = fused_mlp(x, (fc, out_l), residual=x) if fuse else linear(out_l, linear(fc, x, relu=True, half_copy=True), residual=x)
        loss = cross_entropy(out, Tensor.from_numpy(np.arange(34, dtype=np.uint32) % 15))
        half.set_matmul("naive")
        loss.backward()
        grads.append([t.grad.numpy() for t in (x, fc.weight, fc.bias, out_l.weight, out_l.bias)])
    for a_, b_ in zip(*grads):
        assert_bitwise(a_, b_)


# ---------------------------------------------------------------- 注意力节点的 HALF_P、HALF_DQKV 和「关着」比
def rounded_y_reference(monkeypatch):
    """同样位置舍入的参照(HALF_P):不合并的做法里,causal_softmax 的反向拿到的 y 先在主机上舍入成 half 再转回 float。"""
    from opencuda import layer3_transformer as lt
    real = lt.causal_softmax_backward

    def rounded(y, dy, rows, cols, scale):
        Y = rt.to_host(y, np.float32, rows * cols).astype(np.float16).astype(np.float32)
        return real(rt.to_device(Y), dy, rows, cols, scale)
    monkeypatch.setattr(lt, "causal_softmax_backward", rounded)


@pytest.mark.parametrize("case", ATTN_CASES)
@pytest.mark.parametrize("scores", [True, False], ids=["fuse_scores", "split_scores"])
def test_half_p_matches_the_rounded_y_reference(case, scores, half_mode, monkeypatch):
    """HALF_P(前向不写 float 的 P,softmax 的反向拿 P16 当 y):注意力节点和「不合并、softmax 反向的 y 先舍入成 half」的参照比,
    输出、loss、每个叶子的梯度逐位相同(各种接法,FUSE_SCORES 开、关两条路:attention_softmax_backward_y16 /
    causal_softmax_backward_y16)。另外和普通的不合并比:只经过 v、proj 两路和残差的梯度(Wv、bv、Wo、bo、单独的 residual)
    逐位相同(y 的舍入只影响 q、k 两路)。"""
    v7_off(monkeypatch)
    monkeypatch.setattr(half, "FUSE_SCORES", scores)
    plain = attention_case(case, False, monkeypatch)
    rounded_y_reference(monkeypatch)
    reference = attention_case(case, False, monkeypatch)
    monkeypatch.undo()
    v7_off(monkeypatch)
    monkeypatch.setattr(half, "FUSE_SCORES", scores)
    monkeypatch.setattr(half, "HALF_P", True)
    fused = attention_case(case, True, monkeypatch)
    for got, want in [(fused[0], reference[0]), (fused[2], reference[2])] + list(zip(fused[1], reference[1])):
        assert (got is None) == (want is None)
        if got is not None:
            assert_bitwise(got, want)
    if case not in ("q_is_k", "all_same", "h_is_weight"):   # 参数各当一个角色时,v、proj 的参数在叶子表里的位置:x 之后的第 5 到 8 个
        for got, want in zip(fused[1][5:9], plain[1][5:9]):
            if got is not None:
                assert_bitwise(got, want)
    assert_bitwise(fused[0], plain[0])


@pytest.mark.parametrize("case", ATTN_CASES)
@pytest.mark.parametrize("T", [16, 17])
@pytest.mark.parametrize("batched", [True, False])
def test_half_dqkv_changes_only_the_qkv_biases(case, T, batched, half_mode, monkeypatch):
    """HALF_DQKV(dV、dQ、dK 只写 half,q、k、v 的 bias 梯度由这几份 half 按列求和):和关着比(关着时和不合并的逐位相同),
    输出、loss、除 q、k、v 的 bias 以外每个叶子的梯度逐位相同;q、k、v 的 bias 在按舍入推出来的界里(check_bias_bound,用的是
    关着时节点里那几块 float 的 dV、dK、dQ)。BATCH_NODE_GRADS 开、关(三个 bias 一次 / 逐个按列求和),T = 16 时拆 K。
    plain 时还和同样位置舍入的参照逐位比(那几块梯度舍入成 half、转回 float、再 column_sum(…, 1/S))。"""
    v7_off(monkeypatch)
    monkeypatch.setattr(half, "BATCH_NODE_GRADS", batched)
    calls = capture_inside(monkeypatch, "attention", ["linear_grad", "linear_grad_x4"])
    o0, g0, l0 = attention_case(case, True, monkeypatch, T=T)
    captured = []   # 节点里 v、k、q 三个 Linear 收到的 float 梯度,按 v、k、q 的先后:(主机数组, scale)
    for name, args, kw, node_grad in calls:
        if name == "linear_grad_x4":
            captured += [(rt.to_host(d, np.float32, (args[1], args[2])), s) for d, s in zip(args[0], args[3])]
        elif args[0] is not node_grad:   # 输出投影的那一次(拿的是节点收到的 grad)不算
            captured.append((rt.to_host(args[0], np.float32, (args[1], args[2])), kw["scale"]))
    monkeypatch.setattr(half, "HALF_DQKV", True)
    o1, g1, l1 = attention_case(case, True, monkeypatch, T=T)
    assert_bitwise(o1, o0)
    assert_bitwise(l1, l0)
    # 叶子表:[x] + 去重后的参数(按 q、k、v、proj 的 weight、bias)+ (另一个 residual);找出 q、k、v 的 bias 在哪
    share = {"q_is_k": [(1, 0)], "all_same": [(1, 0), (2, 0), (3, 0)]}.get(case)
    attn = _Attn(15, 5, share)
    roles = [("q", attn.layers[0]), ("k", attn.layers[1]), ("v", attn.layers[2]), ("proj", attn.layers[3])]
    params = attn.params()
    position = {id(p): 1 + i for i, p in enumerate(params)}
    bias_of = {name: position[id(layer.bias)] for name, layer in roles}
    qkv_slots = {bias_of[n] for n in ("q", "k", "v")}
    for i, (got, want) in enumerate(zip(g1, g0)):
        assert (got is None) == (want is None)
        if got is not None and i not in qkv_slots:
            assert_bitwise(got, want)
    # 每个 q/k/v 的 bias 收到哪几份(按 v、k、q 的先后,只算要梯度的)
    needs = {"v": g0[bias_of["v"]] is not None, "k": g0[bias_of["k"]] is not None, "q": g0[bias_of["q"]] is not None}
    order = [n for n in ("v", "k", "q") if needs[n]]
    assert len(captured) == len(order), (case, len(captured), order)
    per_slot = {}
    for n, (d, s) in zip(order, captured):
        per_slot.setdefault(bias_of[n], []).append(d)
    for slot, ds in per_slot.items():
        shared_with_proj = slot == bias_of["proj"]
        adds = len(ds) - 1 + shared_with_proj + (case == "param_used_elsewhere" and slot == bias_of["v"])   # 节点外又用了一次 value 那个 Linear
        check_bias_bound(g1[slot], g0[slot], ds, ds[0].shape[0], adds)
    if case == "plain":
        for n, (d, s) in zip(order, captured):
            same = lh.column_sum(as_float_on_device(d.astype(np.float16)), d.shape[0], d.shape[1], s)
            assert_bitwise(g1[bias_of[n]], blas.download(same, np.float32, d.shape[1]))


def test_half_p_decision_is_taken_when_the_graph_is_built(half_mode, monkeypatch):
    """HALF_P 在建图时读:开着建图(前向不写 float 的 P)、关掉再反向,和一直开着逐位相同;关着建图、打开再反向,和一直关着逐位
    相同(反向跟着建图时的决定走,不会去读一块没写的 P)。"""
    v7_off(monkeypatch)
    results = {}
    for build, run in ((True, True), (True, False), (False, False), (False, True)):
        model = GPT(**V7_GPT, seed=4)
        randomize(model, seed=5)
        r = np.random.default_rng(4)
        idx = r.integers(0, V7_GPT["vocab"], (4, V7_GPT["context"]))
        labels = Tensor.from_numpy(r.integers(0, V7_GPT["vocab"], 4 * V7_GPT["context"]).astype(np.uint32))
        monkeypatch.setattr(half, "HALF_P", build)
        loss = cross_entropy(model(idx), labels)
        monkeypatch.setattr(half, "HALF_P", run)
        loss.backward()
        results[build, run] = [p.grad.numpy() for p in model.parameters()]
    for build in (True, False):
        for a_, b_ in zip(results[build, True], results[build, False]):
            assert_bitwise(a_, b_)
    assert any(not np.array_equal(a_, b_) for a_, b_ in zip(results[True, True], results[False, False]))


# ---------------------------------------------------------------- 开关开着时:在 half 下建图、换 naive 再反向;no_grad()
NAIVE_CASES = ["plain", "h_is_residual", "res_pending", "shared_input"]


@pytest.mark.parametrize("case", NAIVE_CASES)
def test_v7_nodes_with_naive_backward(case, half_mode, monkeypatch):
    """第 7 版的开关开着,在 half 下建图、换成 naive 再 backward(不缩放,S = 1):
    * HALF_P:注意力节点和「不合并、softmax 反向的 y 先舍入成 half」的参照(同样换 naive 再反向)逐位相同;
    * HALF_DQKV:和关着比,除了 q、k、v 的 bias 逐位相同,bias 在界里(check_bias_bound 的 S = 1);
    * HALF_DC:MLP 节点和关着比,除了 fc 的 bias 逐位相同,bias 在界里(S = 1)。"""
    v7_off(monkeypatch)
    rounded_y_reference(monkeypatch)
    reference = attention_case(case, False, monkeypatch, naive_backward=True)
    monkeypatch.undo()
    v7_off(monkeypatch)
    monkeypatch.setattr(half, "HALF_P", True)
    fused = attention_case(case, True, monkeypatch, naive_backward=True)
    for got, want in [(fused[0], reference[0]), (fused[2], reference[2])] + list(zip(fused[1], reference[1])):
        assert (got is None) == (want is None)
        if got is not None:
            assert_bitwise(got, want)
    # HALF_DQKV
    monkeypatch.setattr(half, "HALF_P", False)
    calls = capture_inside(monkeypatch, "attention", ["linear_grad", "linear_grad_x4"])
    o0, g0, l0 = attention_case(case, True, monkeypatch, naive_backward=True)
    captured = []
    for name, args, kw, node_grad in calls:
        if name == "linear_grad_x4":
            captured += [rt.to_host(d, np.float32, (args[1], args[2])) for d in args[0]]
        elif args[0] is not node_grad:
            captured.append(rt.to_host(args[0], np.float32, (args[1], args[2])))
    monkeypatch.setattr(half, "HALF_DQKV", True)
    o1, g1, l1 = attention_case(case, True, monkeypatch, naive_backward=True)
    assert_bitwise(o1, o0)
    assert_bitwise(l1, l0)
    attn = _Attn(15, 5)
    position = {id(p): 1 + i for i, p in enumerate(attn.params())}
    slots = [position[id(attn.layers[i].bias)] for i in (2, 1, 0)]   # v、k、q 的先后
    for i, (got, want) in enumerate(zip(g1, g0)):
        if i not in slots:
            assert_bitwise(got, want)
    assert len(captured) == 3
    for slot, d in zip(slots, captured):
        check_bias_bound(g1[slot], g0[slot], [d], d.shape[0], 0, S=1.0)
    assert any(not np.array_equal(g1[slot], g0[slot]) for slot in slots)
    # HALF_DC(MLP 节点)
    monkeypatch.setattr(half, "FUSE_MLP", True)
    mcalls = capture_inside(monkeypatch, "mlp", ["linear_grad"])
    m0 = mlp_case(case if case in MLP_CASES else "plain", True, naive_backward=True)
    fc_grads = [(args, kw) for name, args, kw, _ in mcalls if kw.get("y_half")]
    monkeypatch.setattr(half, "HALF_DC", True)
    m1 = mlp_case(case if case in MLP_CASES else "plain", True, naive_backward=True)
    assert_bitwise(m1[0], m0[0])
    b1_slots = [i for i, t in enumerate(m1[3]) if t is m1[5].bias]
    for i, (got, want) in enumerate(zip(m1[1], m0[1])):
        if i not in b1_slots:
            assert (got is None) == (want is None)
            if got is not None:
                assert_bitwise(got, want)
    (args, kw), = fc_grads
    dc, M, Hd = args[0], args[1], args[2]
    y16 = rt.to_host(kw["y"], np.float16, (M, Hd)).astype(np.float32)
    d = np.where(y16 > 0, rt.to_host(dc, np.float32, (M, Hd)), 0.0).astype(np.float32)
    for i in b1_slots:
        check_bias_bound(m1[1][i], m0[1][i], [d], M, 0, S=1.0)


def test_v7_no_grad_forward_unchanged(half_mode, launches, monkeypatch):
    """第 7 版的开关只改反向:no_grad() 里注意力节点、MLP 节点的输出和不合并的逐位相同(开关全开,也就是默认)。"""
    from opencuda.layer4_transformer import Block, fused_mlp
    attn = _Attn(15, 2)
    block = Block.__new__(Block)
    block.heads = 3
    block.query, block.key, block.value, block.proj = attn.layers
    r = np.random.default_rng(4)
    fc, out_l = Linear(15, 60, r), Linear(60, 15, r)
    X = rand(34, 15)
    outs = []
    for fuse in (False, True):
        monkeypatch.setattr(half, "FUSE_ATTENTION", fuse)
        with no_grad():
            x = Tensor.from_numpy(X)
            a = block.attention(x, 2, residual=x)
            m = fused_mlp(a, (fc, out_l), residual=a) if fuse else linear(out_l, linear(fc, a, relu=True, half_copy=True), residual=a)
        outs.append((a.numpy(), m.numpy()))
    assert all(getattr(half, n) for n in V7_SWITCHES)
    for got, want in zip(outs[1], outs[0]):
        assert_bitwise(got, want)
