"""第 3 阶段:矩阵乘阶梯的每个后端都和 numpy(float64)对拍。

直接调 MATMUL_BACKENDS 里的函数,输出 buffer 由测试准备,后面带哨兵尾巴:分块 kernel 最容易错在
边上那一块越界写,前 M·N 个结果照样对,不看尾巴发现不了。前 M·N 个也先填成哨兵值,所以漏写的位置、
或者把 A·B 加到旧值上的(matmul2d 的 multiply_accumulate 模式)也会被发现。后端表里新加的后端会自动被测到。

half 输入的后端(mpp_half)误差另算。它先把 A、B 各舍入一次成 half;两个 half 的乘积在 float 里是精确的;
之后按 float 累加。所以和 full 精度的 A·B 比,逐元素的误差界是 [(1+2⁻¹¹)²(1+γ_K) - 1]·(|A|·|B|),
γ_K = K·u/(1-K·u)、u = 2⁻²⁴ 是 K 项 float 累加的误差界系数,不管按什么顺序加都成立。但这个相对误差的
写法只对落在 half 正常范围里的输入成立:绝对值小于 2⁻¹⁴ 的数舍入成 half 的非规格化数,相对误差会更大。
所以拆成两步:输入的舍入让参照也做一遍(numpy 的 astype(np.float16),和 GPU 上的 float_to_half 逐位相同,
见 test_float_to_half),剩下的只有累加误差,|C - Ah·Bh| ≤ γ_K·(|Ah|·|Bh|)。
"""
import os
import sys

import numpy as np
import pytest

from opencuda import layer2_runtime as rt
from opencuda import layer3_blas as blas
from test_kernels import assert_tail_untouched, out_with_tail

rng = np.random.default_rng(2)
BACKENDS = list(blas.MATMUL_BACKENDS)
HALF_INPUT = {"mpp_half"}   # 输入先舍入成 half 的后端
MAX_TILE = 128   # 假设每个 threadgroup 管的 C 块不超过 128×128,哨兵尾巴按这个留

SHAPES = [(1, 1, 1), (1, 77, 300), (300, 1, 77), (130, 131, 1),       # M = 1、N = 1、K = 1
          (64, 64, 64), (512, 512, 512),                                # 方阵,整除各级的块
          (65, 63, 33), (100, 37, 129), (129, 257, 17), (300, 517, 129),  # 不整除块的、非方阵
          (17, 33, 5000),                                               # K 很长:matmul2d 在库里自己沿 K 循环
          (64, 128, 784), (784, 128, 64), (64, 10, 128)]                # MNIST 训练里出现的形状


def rand(*shape):
    return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


def reference(A, B):
    with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
        return A.astype(np.float64) @ B.astype(np.float64)


def check(name, got, A, B):
    """float 输入的后端用原来的容差;half 输入的按文件开头的两步推导给界。"""
    K = A.shape[1]
    if name not in HALF_INPUT:
        np.testing.assert_allclose(got, reference(A, B), rtol=1e-5, atol=1e-5 * np.sqrt(K), err_msg=name)
        return
    Ah, Bh = A.astype(np.float16), B.astype(np.float16)
    err = np.abs(got - reference(Ah, Bh))
    bound = K * 2.0 ** -24 / (1 - K * 2.0 ** -24) * reference(np.abs(Ah), np.abs(Bh))   # γ_K·(|Ah|·|Bh|)
    assert np.all(err <= bound), f"{name}:误差超出 γ_K 界,最多超出 {np.max(err - bound):.3e}"


def run(name, A, B, tail=0):
    """用后端 name 算 A·B,输出写进一块后面带 tail 个哨兵的新 buffer。返回 (C 的 buffer, Launch 列表, A, B 的 buffer)。"""
    (M, K), N = A.shape, B.shape[1]
    a, b, c = rt.to_device(A), rt.to_device(B), out_with_tail(M * N, tail)
    return c, blas.MATMUL_BACKENDS[name](a, b, c, M, N, K), a, b


def host(buf, M, N):
    return rt.to_host(buf, np.float32, (M, N))


@pytest.mark.parametrize("M,N,K", SHAPES)
@pytest.mark.parametrize("name", BACKENDS)
def test_backend_matches_numpy(name, M, N, K):
    A, B = rand(M, K), rand(K, N)
    tail = MAX_TILE * N + MAX_TILE   # 行号多出一块、列号多出一块时最远写到这里
    c, launches, a, b = run(name, A, B, tail)
    assert isinstance(launches, list) and launches   # bench 取这些 Launch 的 GPU 时间区间的并集
    assert all(launch.elapsed_ms() >= 0 for launch in launches)
    assert_tail_untouched(c, M * N, tail)
    check(name, host(c, M, N), A, B)
    # matmul2d 的 A、B 参数不能写 const(见 matmul_mpp.metal),顺带确认输入没被改
    np.testing.assert_array_equal(host(a, M, K), A)
    np.testing.assert_array_equal(host(b, K, N), B)


@pytest.mark.parametrize("name", BACKENDS)
def test_a_and_b_same_buffer(name):
    """A·A,两个参数绑同一块 buffer。matmul2d 的 A、B 参数没有 const,mpp_half 的两次转换读的也是同一块。"""
    A = rand(65, 65)
    a, c = rt.to_device(A), out_with_tail(65 * 65, MAX_TILE * 65 + MAX_TILE)
    blas.MATMUL_BACKENDS[name](a, a, c, 65, 65, 65)
    assert_tail_untouched(c, 65 * 65, MAX_TILE * 65 + MAX_TILE)
    check(name, host(c, 65, 65), A, A)
    np.testing.assert_array_equal(host(a, 65, 65), A)


def test_backends_agree():
    """各后端的结果彼此在 float32 舍入误差的量级内一致。
    本机实测 float 输入的各级(包括 simdgroup 和 mpp)其实都和 naive 逐位相同:每个输出仍是按 k 从小到大
    一个个乘加上去的。但 simdgroup_matrix 和 matmul2d 的加法顺序规范没有保证,所以按容差比,不要求逐位相等。
    mpp_half 要和喂了同一份输入的 naive 比:A、B 先舍入成 half,再交给 naive。"""
    M, N, K = 200, 300, 1000
    A, B = rand(M, K), rand(K, N)
    Ah, Bh = A.astype(np.float16).astype(np.float32), B.astype(np.float16).astype(np.float32)
    naive = {False: host(run("naive", A, B)[0], M, N), True: host(run("naive", Ah, Bh)[0], M, N)}
    for name in BACKENDS:
        np.testing.assert_allclose(host(run(name, A, B)[0], M, N), naive[name in HALF_INPUT],
                                   rtol=2e-5, atol=2e-5 * np.sqrt(K), err_msg=name)


@pytest.mark.parametrize("name", BACKENDS)
def test_through_matmul(name):
    """经第 3 层的公开接口 matmul(..., backend=name):形状检查、分配输出都照常。"""
    A, B = rand(70, 90), rand(90, 50)
    c = blas.matmul(blas.upload(A), blas.upload(B), 70, 50, 90, backend=name)
    check(name, blas.download(c, np.float32, (70, 50)), A, B)


def test_simdgroup_levels_launch_exactly_128_threads(monkeypatch):
    """simdgroup、mpp、mpp_half 的矩阵乘 kernel 按 4 个 SIMD-group 写死。线程少了不报错,只会静默算错
    (MPP 头文件说 SIMD-group 个数不符是未定义行为),launch() 也只查上限,所以由第 3 层保证,这里钉住。"""
    seen = []
    real_launch = rt.Kernel.launch

    def spy(kernel, grid, block, *args):
        seen.append((kernel.name, rt._dim3(block, "block")))
        return real_launch(kernel, grid, block, *args)
    monkeypatch.setattr(rt.Kernel, "launch", spy)
    A, B = rand(70, 90), rand(90, 50)
    for name in ("simdgroup", "mpp", "mpp_half"):
        run(name, A, B)
    assert {name: block for name, block in seen if name.startswith("matmul_")} == {
        "matmul_simdgroup": (128, 1, 1), "matmul_mpp": (128, 1, 1), "matmul_mpp_half": (128, 1, 1)}
    assert [name for name, _ in seen].count("float_to_half") == 2   # mpp_half 先转 A、B 两次


def test_mpp_half_back_to_back():
    """mpp_half 的两块 half buffer 跨调用复用。连着调三次、中间不同步:第三次的转换要写的 buffer 正被第二次的
    乘法读着,得靠 hazard tracking 等它读完。第二次的乘法大一些,让第三次的转换提交时它多半还在跑;
    第三次的形状更小,用的是第二次留下的、偏大的 buffer。第二次比第一次大,要在第一次还在排队时换新 buffer。
    上面的测试每次调用之间都同步过,测不到这一条。复核时把这两块 buffer 改成 untracked,这个测试每次都失败。"""
    blas._half_workspace[:] = [None, None]   # 从空的开始,第一次调用先分配小的
    shapes = [(65, 63, 33), (2048, 2048, 2048), (100, 37, 129)]
    inputs = [(rand(M, K), rand(K, N)) for M, N, K in shapes]
    bufs = [(rt.to_device(A), rt.to_device(B), rt.malloc(4 * M * N)) for (A, B), (M, N, K) in zip(inputs, shapes)]
    for (a, b, c), (M, N, K) in zip(bufs, shapes):   # to_device 会同步,所以先全部传好,再连着调
        blas.MATMUL_BACKENDS["mpp_half"](a, b, c, M, N, K)
    for (A, B), (_, _, c), (M, N, K) in zip(inputs, bufs, shapes):
        check("mpp_half", host(c, M, N), A, B)


def test_bench_union_counts_overlap_once():
    """bench 的主指标:一次矩阵乘的 GPU 时间取它各个 launch 时间区间的并集。mpp_half 的两次转换在 GPU 上同时跑,
    直接相加会把重叠的部分算两遍(见 bench/matmul_ladder.py 开头)。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
    from matmul_ladder import union_ms
    assert union_ms([(0.0, 2e-3), (1e-3, 3e-3), (5e-3, 6e-3)]) == pytest.approx(4.0)   # 0~3 ms 和 5~6 ms
    assert union_ms([(1e-3, 2e-3), (0.0, 4e-3)]) == pytest.approx(4.0)                # 一个包住另一个
    assert union_ms([(0.0, 1e-3), (1e-3, 2e-3)]) == pytest.approx(2.0)                # 首尾相接


@pytest.mark.parametrize("n", [1, 1000, 4099])
@pytest.mark.parametrize("block", [96, 256])
def test_float_to_half(n, block):
    """mpp_half 的输入由这个 kernel 转成 half。和 numpy 的 astype(np.float16) 逐位比,覆盖舍入时一样近取偶、
    溢出成 inf、非规格化数和 0 这几种情况;输出后面带哨兵尾巴。"""
    x = rand(n) * (10.0 ** rng.integers(-9, 6, n)).astype(np.float32)   # 从 1e-9 到 1e5 量级
    special = np.array([1 + 2 ** -11, 1 + 3 * 2 ** -11, -0.0, 6e-8, 2.9e-8, 65504, 65519.99, 65520, -np.inf],
                       np.float32)
    x[:len(special)] = special[:n]
    with np.errstate(over="ignore"):   # 溢出成 inf 正是要测的
        want = x.astype(np.float16)
    sentinel = np.float16(-7.25)
    y = rt.to_device(np.full(n + block, sentinel, np.float16))
    to_half = rt.load_module("matmul_mpp.metal", rt.LANGUAGE_VERSION_4_0).kernel("float_to_half")
    to_half.launch((n + block - 1) // block, block, np.uint32(n), rt.to_device(x), y)
    got = rt.to_host(y, np.float16, n + block)
    np.testing.assert_array_equal(got[:n].view(np.uint16), want.view(np.uint16))
    np.testing.assert_array_equal(got[n:], sentinel)
