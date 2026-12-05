"""第 2 层运行时:错误路径、异步语义、攒着再交、内存、按值传的结构体参数。"""
import gc
import os
import subprocess
import sys

import numpy as np
import pytest

from opencuda import layer2_runtime as rt

SAXPY = rt.load_module("saxpy.metal").kernel("saxpy")
FILL = rt.load_module("elementwise.metal").kernel("fill")
STATUS_NOT_ENQUEUED = 0   # MTLCommandBufferStatusNotEnqueued:还没 commit


@pytest.fixture
def batch16():
    """攒批的测试固定用 16 次一个 command buffer,不受 OPENCUDA_LAUNCH_BATCH 影响(整套测试会在 n = 1 下再跑一遍)。"""
    previous = rt.set_launch_batch(16)
    yield
    rt.set_launch_batch(previous)


@pytest.fixture
def one_launch_per_command_buffer():
    """要量单次 launch、或者要数在途 command buffer 的测试:每次 launch 一个 command buffer,录完立刻 commit。"""
    previous = rt.set_launch_batch(1)
    yield
    rt.set_launch_batch(previous)


def _pending(launch):
    """这次 launch 还攒在开着的 command buffer 里,没有 commit。"""
    return launch._command_buffer is rt._open and launch._command_buffer.status() == STATUS_NOT_ENQUEUED


def test_device_name():
    assert "Apple" in rt.device_name()


# ------------------------------------------------------------------ 编译

def test_compile_error_carries_compiler_text():
    with pytest.raises(rt.CompileError) as info:
        rt.compile("kernel void broken(device float* x [[buffer(0)]]) { x[0] = undefined_name; }", "broken.metal")
    message = str(info.value)
    assert "broken.metal" in message
    assert "undefined_name" in message and "error" in message   # Metal 编译器的原文


def test_kernel_name_missing():
    with pytest.raises(LookupError) as info:
        rt.load_module("elementwise.metal").kernel("sub")
    assert "'sub'" in str(info.value)
    assert "add" in str(info.value) and "relu" in str(info.value)   # 告诉你有哪些


def test_kernel_cache():
    module = rt.load_module("elementwise.metal")
    assert module is rt.load_module("elementwise.metal")
    assert module.kernel("add") is module.kernel("add")


def test_language_version():
    """不设语言版本时用 Metal 的默认版本(本机 2.3),Metal 4 的 MPP 头文件不存在,matmul_mpp.metal 编不过;
    传 LANGUAGE_VERSION_4_0 才行。同一个文件按不同版本编出来的结果分开缓存。"""
    with pytest.raises(rt.CompileError, match="'mpp'"):
        rt.load_module("matmul_mpp.metal")
    v4 = rt.load_module("matmul_mpp.metal", rt.LANGUAGE_VERSION_4_0)
    assert v4 is rt.load_module("matmul_mpp.metal", rt.LANGUAGE_VERSION_4_0)
    assert rt.load_module("saxpy.metal") is not rt.load_module("saxpy.metal", rt.LANGUAGE_VERSION_4_0)
    version = {}
    for language in (None, rt.LANGUAGE_VERSION_4_0):   # kernel 把编译器看到的 __METAL_VERSION__ 写出来
        out = rt.malloc(4)
        rt.compile("kernel void v(device uint* out [[buffer(0)]]) { out[0] = __METAL_VERSION__; }",
                   "v.metal", language).kernel("v").launch(1, 1, out)
        version[language] = int(rt.to_host(out, np.uint32, 1)[0])
    assert version[rt.LANGUAGE_VERSION_4_0] == 400 and version[None] < 400


def test_buffer_indices_must_be_contiguous():
    module = rt.compile("kernel void gap(device float* a [[buffer(0)]], device float* b [[buffer(2)]]) {}")
    with pytest.raises(rt.CompileError, match="连续编号"):
        module.kernel("gap")


def test_non_buffer_params_rejected():
    """[[threadgroup(0)]] 参数 launch 不会给它分配内存,不拒绝的话 kernel 一跑就越界。只编译,不 launch。"""
    module = rt.compile("kernel void tg(device float* y [[buffer(0)]], threadgroup float* t [[threadgroup(0)]],"
                        " uint i [[thread_position_in_grid]]) { t[i] = 1.0f; y[i] = t[0]; }")
    with pytest.raises(rt.CompileError, match="函数体里声明"):
        module.kernel("tg")


# ------------------------------------------------------------------ launch 参数检查

def _saxpy_args(n=4):
    return rt.to_device(np.ones(n, np.float32)), rt.to_device(np.zeros(n, np.float32))


@pytest.mark.parametrize("bad_a, needle", [
    (np.float64(2.0), "fp64"),
    (2.0, "fp64"),
    (2, "Python int"),
    (np.int32(2), "float"),          # 类型和 kernel 声明对不上
    (np.ones(4, np.float32), "to_device"),
])
def test_launch_rejects_bad_scalar(bad_a, needle):
    dx, dy = _saxpy_args()
    with pytest.raises(TypeError, match=needle):
        SAXPY.launch(1, 4, np.uint32(4), bad_a, dx, dy)


def test_launch_rejects_python_int_for_n():
    dx, dy = _saxpy_args()
    with pytest.raises(TypeError, match="np.uint32"):
        SAXPY.launch(1, 4, 4, np.float32(1.0), dx, dy)


def test_launch_wrong_arg_count():
    dx, dy = _saxpy_args()
    with pytest.raises(TypeError, match="4 个参数"):
        SAXPY.launch(1, 4, np.uint32(4), dx, dy)


def test_scalar_rejected_where_kernel_writes():
    """y 是 kernel 要写的 device 指针。传标量的话 GPU 会往 setBytes 的 4 字节临时拷贝里写出界。
    参数在录命令之前就查完了,所以这里不会真的 launch。"""
    dx, _ = _saxpy_args()
    with pytest.raises(TypeError, match="只能传 DeviceBuffer"):
        SAXPY.launch(1, 4, np.uint32(4), np.float32(1.0), dx, np.float32(0.0))


@pytest.mark.parametrize("block", [2048, (64, 32), (16, 16, 8)])
def test_block_too_large(block):
    dx, dy = _saxpy_args()
    with pytest.raises(ValueError, match="maxTotalThreadsPerThreadgroup"):
        SAXPY.launch(1, block, np.uint32(4), np.float32(1.0), dx, dy)


@pytest.mark.parametrize("grid", [0, (1, 2, 3, 4), (2, -1), 2**32, "4",
                                  1000 / 256,      # 把 // 写成 / 得到 float,不能悄悄截成 3
                                  (1000 / 256,),
                                  (0, 1), (1, 2**32), (2, 0, 1), (1, 1, 2**32), (2.0, 1)])   # 两三个 int 的 tuple 走快路,不合法的照旧报错
def test_bad_grid(grid):
    dx, dy = _saxpy_args()
    with pytest.raises(ValueError, match="整数"):
        SAXPY.launch(grid, 32, np.uint32(4), np.float32(1.0), dx, dy)


class _InjectedError(Exception):
    pass


def _dispatch_that_fails(grid, block):
    """顶替 encoder 的 dispatch 那一步,抛异常(模拟录命令中途出错)。launch 用的是 _begin 时取好的 encoder 方法
    (rt._encode,第 6 版起),所以换的是那里面的 dispatch。"""
    raise _InjectedError()


def test_error_while_encoding_does_not_kill_process(batch16):
    """录命令中途(参数都查过了,pipeline、buffer 已经绑上,dispatch 那一步)抛异常:异常照常传出来,这次没有 dispatch
    录进去,也不记账;encoder 还开着,后面的 launch 接着往里录,最后照常 endEncoding、commit。没 endEncoding 的
    encoder 一被释放,Metal 直接 abort 整个进程,所以测试结束前一定把真的 encoder 换回去。"""
    dx, dy = _saxpy_args(256)
    out = rt.malloc(4 * 256)
    first = FILL.launch(1, 256, np.uint32(256), np.float32(5.0), out)   # 先开一个 command buffer
    assert _pending(first)
    real = rt._encode
    rt._encode = real[:3] + (_dispatch_that_fails,)
    try:
        with pytest.raises(_InjectedError):
            SAXPY.launch(1, 256, np.uint32(256), np.float32(1.0), dx, dy)
    finally:
        rt._encode = real
    assert rt._names == ["fill"] and _pending(first)
    gc.collect()
    SAXPY.launch(1, 256, np.uint32(256), np.float32(1.0), dx, dy)   # 运行时还能用
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, 256), 1.0)   # 抛异常的那次没有执行
    np.testing.assert_array_equal(rt.to_host(out, np.float32, 256), 5.0)


def test_malloc_needs_int():
    with pytest.raises(TypeError):
        rt.malloc(1.5)


def test_float64_rejected_by_memcpy():
    with pytest.raises(TypeError, match="float64"):
        rt.to_device(np.ones(4))
    buf = rt.malloc(64)
    with pytest.raises(TypeError, match="float64"):
        rt.memcpy_htod(buf, np.ones(4))
    with pytest.raises(TypeError, match="float64"):
        rt.memcpy_dtoh(np.empty(4), buf)


@pytest.mark.parametrize("array, needle", [
    (np.arange(4), "int64"),                  # np.arange 默认 int64,当 float 读就是垃圾
    (np.ones(4, np.complex128), "fp64"),
    (np.ones(4, bool), "bool"),
])
def test_only_project_dtypes_accepted(array, needle):
    with pytest.raises(TypeError, match=needle):
        rt.to_device(array)


def test_uint8_round_trip():
    raw = np.arange(10, dtype=np.uint8)   # MNIST 原始文件就是 uint8
    np.testing.assert_array_equal(rt.to_host(rt.to_device(raw), np.uint8, 10), raw)


def test_float16_round_trip():
    """float16 给 half 输入的矩阵乘(mpp_half)装临时数据用。每个元素 2 字节。"""
    x = np.array([0.5, -2.0, 65504.0, 6e-8, -0.0], np.float16)   # 6e-8 是 half 最小的非规格化数
    buf = rt.to_device(x)
    assert buf.nbytes == 10
    np.testing.assert_array_equal(rt.to_host(buf, np.float16, 5).view(np.uint16), x.view(np.uint16))
    np.testing.assert_array_equal(buf.view(np.float16, 5).view(np.uint16), x.view(np.uint16))


def test_copy_too_large():
    buf = rt.malloc(8)
    with pytest.raises(ValueError):
        rt.memcpy_htod(buf, np.ones(4, np.float32))


# ------------------------------------------------------------------ 异步语义

def test_dependent_launches_run_in_order():
    """连续 launch 100 次互相依赖的 SAXPY,中间不同步。

    交替做 y += x 和 x += (-1)·y。这两个线性变换不可交换:如果 GPU 不按提交顺序执行,
    或者相邻两次互相踩了数据,结果都会不一样。数值始终是小整数,float32 精确表示,
    所以可以要求逐位相等。
    """
    n = 10007
    x0 = (np.arange(n) % 13 - 6).astype(np.float32)
    y0 = (np.arange(n) % 7 - 3).astype(np.float32)
    dx, dy = rt.to_device(x0), rt.to_device(y0)
    x, y = x0.copy(), y0.copy()
    N = np.uint32(n)
    for step in range(100):
        if step % 2 == 0:
            SAXPY.launch((n + 255) // 256, 256, N, np.float32(1.0), dx, dy)    # y = 1·x + y
            y = x + y
        else:
            SAXPY.launch((n + 255) // 256, 256, N, np.float32(-1.0), dy, dx)   # x = -1·y + x
            x = x - y
    rt.synchronize()
    np.testing.assert_array_equal(dx.view(np.float32, n), x)
    np.testing.assert_array_equal(dy.view(np.float32, n), y)


def test_htod_waits_for_earlier_kernel():
    """cudaMemcpy 的语义:H2D 拷贝排在之前的 kernel 后面。kernel 必须读到旧数据。"""
    n = 1 << 20
    dx = rt.to_device(np.ones(n, np.float32))
    dy = rt.to_device(np.zeros(n, np.float32))
    SAXPY.launch(n // 256, 256, np.uint32(n), np.float32(1.0), dx, dy)
    rt.memcpy_htod(dx, np.full(n, 100.0, np.float32))   # 紧接着改 x
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, n), 1.0)


def test_write_waits_for_earlier_read():
    """SGD 原地更新参数靠这一条:前一个 kernel 还在读的 buffer,后一个 kernel 要写,写得等读完
    (MTLHazardTrackingMode.tracked 文档:"Delay write operations until all previous read operations finish")。

    先 launch 一个读 B 的大矩阵乘(要跑一阵),紧接着 launch 一个把 B 整体加 1000 的 saxpy。
    saxpy 要是没等矩阵乘读完,C 里就会混进新的 B。数值都是小整数,float32 精确表示,所以逐位比较。
    saxpy 的输入 ones 要在矩阵乘之前上传:to_device 会 synchronize(),放在两次 launch 中间的话矩阵乘已经跑完,测的就不是这件事了。
    """
    n = 1024
    A = (np.arange(n * n) % 5 - 2).astype(np.float32).reshape(n, n)
    B = (np.arange(n * n) % 3 - 1).astype(np.float32).reshape(n, n)
    dA, dB, C = rt.to_device(A), rt.to_device(B), rt.malloc(4 * n * n)
    ones = rt.to_device(np.ones(n * n, np.float32))
    matmul = rt.load_module("matmul_naive.metal").kernel("matmul_naive")
    matmul.launch((n // 16, n // 16), (16, 16), np.uint32(n), np.uint32(n), np.uint32(n), dA, dB, C)
    SAXPY.launch(n * n // 256, 256, np.uint32(n * n), np.float32(1000.0), ones, dB)
    with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
        want = A.astype(np.float64) @ B.astype(np.float64)
    np.testing.assert_array_equal(rt.to_host(C, np.float32, (n, n)), want)
    np.testing.assert_array_equal(rt.to_host(dB, np.float32, (n, n)), B + 1000)


def test_command_buffer_keeps_its_buffers_alive():
    """kernel 还没跑完就把输入的引用全丢掉(第 4 层天天这么干)。Metal 文档:commandBuffer() 建的
    command buffer 对用到的资源持有强引用(retainedReferences = YES),在 GPU 上跑完才放。"""
    n = 1 << 22
    dx, dy = rt.to_device(np.ones(n, np.float32)), rt.to_device(np.zeros(n, np.float32))
    launch = SAXPY.launch(n // 256, 256, np.uint32(n), np.float32(1.0), dx, dy)
    assert launch._command_buffer.retainedReferences()
    rt.free(dx)
    del dx, launch
    gc.collect()
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, n), 1.0)


def test_launch_blocks_at_64_in_flight(one_launch_per_command_buffer):
    """一个 queue 最多 64 个未完成的 command buffer(MTLDevice.newCommandQueue 文档),到了上限
    commandBuffer() 阻塞,等 GPU 做完一个再返回。顶到之后只是阻塞,不会死锁:hazard tracking
    只让后面的等前面的,最早提交的那个总能跑完。

    要让在途数涨上去,每次 launch 得让 GPU 跑得比 CPU 录命令慢,但不必占很多内存:16×16 的矩阵乘,
    K = 4096,只有一个 block,每个线程串行循环 4096 次(本机约 0.8 ms;CPU 录一个只要几十微秒)。
    矩阵乘和 saxpy 交替:matmul 写 C,saxpy 把 C 加进 total,下一个 matmul 要等 saxpy 读完 C 才能写。
    全是 1,所以 C 的每个元素正好是 K,total 正好是 100·K,float32 精确表示,逐位比较。
    在途数能不能顶到 64 取决于时序,不断言;只断言没卡死、结果对、没超过 64。
    每次 launch 一个 command buffer(攒着交时 200 次 launch 只有十几个 command buffer,顶不到上限)。
    """
    K, steps = 4096, 100
    A, B = rt.to_device(np.ones(16 * K, np.float32)), rt.to_device(np.ones(K * 16, np.float32))
    C, total = rt.malloc(4 * 256), rt.to_device(np.zeros(256, np.float32))
    matmul = rt.load_module("matmul_naive.metal").kernel("matmul_naive")
    peak = 0
    for _ in range(steps):
        matmul.launch(1, (16, 16), np.uint32(16), np.uint32(16), np.uint32(K), A, B, C)
        peak = max(peak, len(rt._in_flight))
        SAXPY.launch(1, 256, np.uint32(256), np.float32(1.0), C, total)
        peak = max(peak, len(rt._in_flight))
    np.testing.assert_array_equal(rt.to_host(total, np.float32, 256), steps * K)
    assert 1 <= peak <= 64


def test_in_flight_list_stays_bounded(one_launch_per_command_buffer):
    """每次 launch 一个 command buffer,300 个:已结束的要从在途表里摘掉。"""
    dx, dy = _saxpy_args(256)
    for _ in range(300):
        SAXPY.launch(1, 256, np.uint32(256), np.float32(0.0), dx, dy)
    assert len(rt._in_flight) < 100   # 已结束的都被摘掉了,远小于 300
    rt.synchronize()
    assert rt._in_flight == []


class _FailedCommandBuffer:
    """假的、以 error 结束的 command buffer。真让 GPU 出错(野指针、死循环)有把机器搞挂的风险,
    所以这里只验证运行时的记账:出错的会被记下,到 synchronize() 时报出来,报完清掉。"""

    def waitUntilCompleted(self):
        pass

    def status(self):
        return 5   # MTLCommandBufferStatusError

    def error(self):
        return None

    def label(self):
        return None


def test_kernel_error_reported_at_next_sync():
    dx, dy = _saxpy_args()
    rt._in_flight.append(_FailedCommandBuffer())
    SAXPY.launch(1, 4, np.uint32(4), np.float32(1.0), dx, dy)   # launch 本身不报,照常排队
    with pytest.raises(rt.KernelError):
        rt.synchronize()
    rt.synchronize()   # 报过一次就清掉了
    # memcpy 也会先同步,所以也会报出之前的异步错误,和 cudaMemcpy 一样
    rt._in_flight.append(_FailedCommandBuffer())
    with pytest.raises(rt.KernelError):
        rt.to_host(dy, np.float32, 4)
    rt.synchronize()


def test_elapsed_ms_reports_error_once():
    failed = _FailedCommandBuffer()
    rt._in_flight.append(failed)
    with pytest.raises(rt.KernelError):
        rt.Launch(failed).elapsed_ms()
    rt.synchronize()   # elapsed_ms 已经报过,这里不再报
    with pytest.raises(rt.KernelError):
        rt.Launch(failed).elapsed_ms()   # 再问一次还是报错,不会返回一个假的耗时


def test_elapsed_ms(one_launch_per_command_buffer):
    """每次 launch 一个 command buffer 时,量到的就是这一次 launch。"""
    n = 1 << 20
    dx, dy = rt.to_device(np.ones(n, np.float32)), rt.to_device(np.zeros(n, np.float32))
    launch = SAXPY.launch(n // 256, 256, np.uint32(n), np.float32(1.0), dx, dy)
    ms = launch.elapsed_ms()
    start, end = launch.gpu_times()   # bench 用绝对时刻算几次 launch 的并集
    assert 0.0 < ms < 1000.0 and ms == pytest.approx((end - start) * 1e3)


# ------------------------------------------------------------------ 攒着再交(一个 command buffer 装多次 launch)

def test_batch_defaults(monkeypatch):
    """默认攒 16 次、一次 launch 绑定合计 16 MB 起录完立刻提交。环境变量 OPENCUDA_LAUNCH_BATCH 改的是前者
    (整套测试会在 OPENCUDA_LAUNCH_BATCH=1 下再跑一遍),只收正整数。"""
    assert rt.FLUSH_BYTES == 16 << 20
    assert rt.LAUNCH_BATCH == int(os.environ.get("OPENCUDA_LAUNCH_BATCH", "16"))
    monkeypatch.delenv("OPENCUDA_LAUNCH_BATCH", raising=False)
    assert rt._launch_batch_from_env() == 16
    monkeypatch.setenv("OPENCUDA_LAUNCH_BATCH", "5")
    assert rt._launch_batch_from_env() == 5
    for bad in ("0", "-3", "abc", "1.5", ""):
        monkeypatch.setenv("OPENCUDA_LAUNCH_BATCH", bad)
        with pytest.raises(ValueError, match="OPENCUDA_LAUNCH_BATCH"):
            rt._launch_batch_from_env()


def _read_view(buf, n):
    return buf.view(np.float32, n).copy()


def _read_memcpy_dtoh(buf, n):
    out = np.empty(n, np.float32)
    rt.memcpy_dtoh(out, buf)
    return out


def _read_to_host(buf, n):
    return rt.to_host(buf, np.float32, n)


@pytest.mark.parametrize("read", [_read_view, _read_memcpy_dtoh, _read_to_host], ids=["view", "memcpy_dtoh", "to_host"])
def test_pending_launch_is_seen_by_reads(batch16, read):
    """还攒在没提交的 command buffer 里的 launch,结果要能被 view()、memcpy_dtoh、to_host 读到:
    它们都先 synchronize(),而 synchronize() 先把攒着的交出去,再等。"""
    n = 1000
    buf = rt.to_device(np.zeros(n, np.float32))
    launch = FILL.launch((n + 255) // 256, 256, np.uint32(n), np.float32(3.0), buf)
    assert _pending(launch)
    np.testing.assert_array_equal(read(buf, n), 3.0)
    assert rt._open is None and launch._command_buffer.status() == rt._metal.STATUS_COMPLETED


def test_htod_is_ordered_after_pending_launch(batch16):
    """memcpy_htod 要写的 buffer 正被一个还没提交的 launch 读着:写要排在它后面,kernel 读到的是旧数据。"""
    n = 1 << 16
    dx, dy = rt.to_device(np.ones(n, np.float32)), rt.to_device(np.zeros(n, np.float32))
    launch = SAXPY.launch(n // 256, 256, np.uint32(n), np.float32(1.0), dx, dy)
    assert _pending(launch)
    rt.memcpy_htod(dx, np.full(n, 100.0, np.float32))
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, n), 1.0)
    np.testing.assert_array_equal(rt.to_host(dx, np.float32, n), 100.0)


def test_command_buffer_is_committed_at_the_16th_launch(batch16):
    """第 1 到 15 次 launch 攒在同一个开着的 command buffer 里;第 16 次录完就提交;第 17 次开一个新的。
    提交时 label 按顺序写上这一批的 kernel。"""
    n = 256
    dx, dy = _saxpy_args(n)
    args = (1, n, np.uint32(n), np.float32(1.0), dx, dy)
    launches = [SAXPY.launch(*args) for _ in range(15)]
    first = launches[0]._command_buffer
    assert all(_pending(launch) and launch._command_buffer is first for launch in launches)
    sixteenth = SAXPY.launch(*args)
    assert sixteenth._command_buffer is first and rt._open is None and first.status() != STATUS_NOT_ENQUEUED
    assert first.label() == ", ".join(["saxpy"] * 16)
    seventeenth = SAXPY.launch(*args)
    assert seventeenth._command_buffer is not first and _pending(seventeenth) and rt._names == ["saxpy"]
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, n), 17.0)


def test_flush_and_label(batch16):
    """flush() 把开着的 command buffer 交出去;label 按录入顺序列出 kernel;没有开着的时候 flush() 什么都不做。"""
    out = rt.malloc(4 * 256)
    dx, dy = _saxpy_args(256)
    launch = FILL.launch(1, 256, np.uint32(256), np.float32(2.0), out)
    SAXPY.launch(1, 256, np.uint32(256), np.float32(1.0), dx, dy)
    FILL.launch(1, 256, np.uint32(256), np.float32(4.0), out)
    assert _pending(launch)
    rt.flush()
    assert rt._open is None and rt._encoder is None and rt._names == []
    assert launch._command_buffer.status() != STATUS_NOT_ENQUEUED
    assert launch._command_buffer.label() == "fill, saxpy, fill"
    rt.flush()
    np.testing.assert_array_equal(rt.to_host(out, np.float32, 256), 4.0)
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, 256), 1.0)


def test_large_launch_is_committed_at_once(batch16, monkeypatch):
    """这次 launch 绑的 DeviceBuffer 合计不少于 FLUSH_BYTES:录完立刻提交,连同之前攒着的(默认 ISOLATE_LARGE 是 False)。
    标量不算在内。saxpy 绑 x、y 两块,各 4096 字节,合计 8192(加上两个标量是 8200)。"""
    assert rt.ISOLATE_LARGE is False
    n = 1024
    dx, dy = _saxpy_args(n)
    args = (n // 256, 256, np.uint32(n), np.float32(1.0), dx, dy)
    monkeypatch.setattr(rt, "FLUSH_BYTES", 8193)
    small = SAXPY.launch(*args)
    assert _pending(small)
    monkeypatch.setattr(rt, "FLUSH_BYTES", 8192)
    big = SAXPY.launch(*args)
    assert big._command_buffer is small._command_buffer and rt._open is None
    assert big._command_buffer.status() != STATUS_NOT_ENQUEUED
    assert str(big._command_buffer.label()) == f"{SAXPY.name}, {SAXPY.name}"
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, n), 2.0)


def test_isolate_large_gives_a_large_launch_its_own_command_buffer(batch16, monkeypatch):
    """set_isolate_large(True):大 launch 之前先把攒着的提交,它自己单独录进一个 command buffer、录完立刻提交。
    set_isolate_large 自己先 flush(),返回之前的值。"""
    n = 1024
    dx, dy = _saxpy_args(n)
    args = (n // 256, 256, np.uint32(n), np.float32(1.0), dx, dy)
    monkeypatch.setattr(rt, "FLUSH_BYTES", 8193)
    pending = SAXPY.launch(*args)
    assert _pending(pending)
    assert rt.set_isolate_large(True) is False and rt._open is None and rt.ISOLATE_LARGE is True
    try:
        small = [SAXPY.launch(*args), SAXPY.launch(*args)]
        assert _pending(small[1]) and small[1]._command_buffer is small[0]._command_buffer
        monkeypatch.setattr(rt, "FLUSH_BYTES", 8192)
        big = SAXPY.launch(*args)
        assert rt._open is None                                       # 录完立刻提交
        assert big._command_buffer is not small[0]._command_buffer    # 不和攒着的同在一个 command buffer
        assert small[0]._command_buffer.status() != STATUS_NOT_ENQUEUED
        assert big._command_buffer.status() != STATUS_NOT_ENQUEUED
        assert str(small[0]._command_buffer.label()) == f"{SAXPY.name}, {SAXPY.name}"
        assert str(big._command_buffer.label()) == SAXPY.name
        again = SAXPY.launch(*args)                                   # 前面没有攒着的:照样单独一个、立刻提交
        assert rt._open is None and again._command_buffer is not big._command_buffer
        assert str(again._command_buffer.label()) == SAXPY.name
    finally:
        assert rt.set_isolate_large(False) is True
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, n), 5.0)


def test_gpu_times_of_a_pending_launch(batch16):
    """Launch.gpu_times() / elapsed_ms() 碰到还没提交的 launch:先 flush() 再等(不然会一直等一个永远不提交的
    command buffer)。量到的是它所在的整个 command buffer,同一批的 launch 读到同样的时间。"""
    n = 1 << 16
    dx, dy = _saxpy_args(n)
    first = SAXPY.launch(n // 256, 256, np.uint32(n), np.float32(1.0), dx, dy)
    second = SAXPY.launch(n // 256, 256, np.uint32(n), np.float32(1.0), dx, dy)
    assert _pending(first) and second._command_buffer is first._command_buffer
    start, end = second.gpu_times()
    assert 0.0 < start <= end and rt._open is None
    assert first.elapsed_ms() == pytest.approx((end - start) * 1e3)
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, n), 2.0)


def test_launch_batch_1_commits_every_launch(batch16):
    """set_launch_batch(1):先把攒着的交出去,返回原来的值;之后每次 launch 一个 command buffer,录完立刻 commit。"""
    dx, dy = _saxpy_args(256)
    args = (1, 256, np.uint32(256), np.float32(1.0), dx, dy)
    pending = SAXPY.launch(*args)
    assert _pending(pending)
    assert rt.set_launch_batch(1) == 16
    assert rt._open is None and pending._command_buffer.status() != STATUS_NOT_ENQUEUED
    launches = [SAXPY.launch(*args) for _ in range(5)]
    buffers = [launch._command_buffer for launch in launches] + [pending._command_buffer]
    assert len({id(cb) for cb in buffers}) == 6
    for launch in launches:
        assert launch._command_buffer.status() != STATUS_NOT_ENQUEUED and launch._command_buffer.label() == "saxpy"
    assert rt._open is None and rt._names == []
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, 256), 6.0)
    assert rt.set_launch_batch(16) == 1


@pytest.mark.parametrize("bad", [0, -1, 1.5, "16", None])
def test_launch_batch_must_be_a_positive_int(bad):
    with pytest.raises((ValueError, TypeError)):
        rt.set_launch_batch(bad)


def test_failed_launch_records_nothing(batch16):
    """参数不对的 launch 照常报错(报什么见上面「launch 参数检查」),这一次一条命令都不录,前后的 launch 都不受影响。
    有几种失败发生在 a 这个标量写进 saxpy 的暂存区之后(参数按顺序查,出错的在它后面),所以这里同时钉住:
    setBytes 当场把字节抄走了,攒着的第一次 launch 仍按 a = 1 算;失败的那几次没有被执行(执行了 y 就会多出 99·x)。"""
    n = 256
    dx, dy = _saxpy_args(n)
    out, freed = rt.malloc(4 * n), rt.malloc(4 * n)
    rt.free(freed)
    first = SAXPY.launch(1, n, np.uint32(n), np.float32(1.0), dx, dy)
    assert _pending(first)
    a = np.float32(99.0)
    bad = [((1, n, np.uint32(n), a, dx, np.float32(0.0)), TypeError, "只能传 DeviceBuffer"),   # kernel 会写的槽位传了标量
           ((1, n, np.uint32(n), a, dx, np.ones(n, np.float32)), TypeError, "to_device"),
           ((1, n, np.uint32(n), a, freed, dy), ValueError, "free"),
           ((1, n, np.uint32(n), a, dx), TypeError, "4 个参数"),
           ((1, n, np.uint32(n), a, dx, dy, dy), TypeError, "4 个参数"),
           ((1, n, n, a, dx, dy), TypeError, "np.uint32"),
           ((1, n, np.int32(n), a, dx, dy), TypeError, "类型必须对上"),
           ((1, n, np.uint32(n), 99.0, dx, dy), TypeError, "fp64"),
           ((1, 2048, np.uint32(n), a, dx, dy), ValueError, "maxTotalThreadsPerThreadgroup"),
           ((0, n, np.uint32(n), a, dx, dy), ValueError, "整数")]
    for args, error, needle in bad:
        with pytest.raises(error, match=needle):
            SAXPY.launch(*args)
        assert rt._names == ["saxpy"] and _pending(first)
    FILL.launch(1, n, np.uint32(n), np.float32(7.0), out)   # 换一个 kernel,再换回来
    last = SAXPY.launch(1, n, np.uint32(n), np.float32(2.0), dx, dy)
    assert last._command_buffer is first._command_buffer and rt._names == ["saxpy", "fill", "saxpy"]
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, n), 3.0)   # 1·x + 2·x
    np.testing.assert_array_equal(rt.to_host(out, np.float32, n), 7.0)


def test_pending_command_buffer_keeps_its_buffers_alive(batch16):
    """test_command_buffer_keeps_its_buffers_alive 的攒批版:launch 还攒在没提交的 command buffer 里时就把输入放掉
    (那个测试的两块 buffer 合计超过 FLUSH_BYTES,一 launch 就提交了)。encoder 绑定时就持有了 buffer。
    放掉之后马上新分配几块同样大小的 buffer(新分配的是全 0):x 的内存要是被提前还掉、又分给了它们,y 就会算出 0。"""
    n = 1 << 16
    dx, dy = rt.to_device(np.ones(n, np.float32)), rt.to_device(np.zeros(n, np.float32))
    launch = SAXPY.launch(n // 256, 256, np.uint32(n), np.float32(1.0), dx, dy)
    assert _pending(launch) and launch._command_buffer.retainedReferences()
    rt.free(dx)
    del dx, launch
    gc.collect()
    rt.empty_cache()
    fresh = [rt.malloc(4 * n) for _ in range(16)]
    np.testing.assert_array_equal(rt.to_host(dy, np.float32, n), 1.0)
    del fresh


class _ReportsError:
    """包住一个真的、已经提交的 command buffer,只把状态改报成「以 error 结束」;label 照原样转过去。"""

    def __init__(self, command_buffer):
        self._command_buffer = command_buffer

    def waitUntilCompleted(self):
        self._command_buffer.waitUntilCompleted()

    def status(self):
        return 5   # MTLCommandBufferStatusError

    def error(self):
        return None

    def label(self):
        return self._command_buffer.label()


def test_kernel_error_names_the_kernels_of_its_command_buffer(batch16):
    """GPU 上出错时,KernelError 的消息带出错的那个 command buffer 里有哪些 kernel(flush 时写进 label);
    synchronize() 报过一次就清账。不真的让 GPU 出错(见 _FailedCommandBuffer):用一次真 flush 得到的 command buffer,
    只把它的状态改报成出错。"""
    out = rt.malloc(4 * 256)
    dx, dy = _saxpy_args(256)
    launch = FILL.launch(1, 256, np.uint32(256), np.float32(1.0), out)
    SAXPY.launch(1, 256, np.uint32(256), np.float32(1.0), dx, dy)
    rt.flush()
    rt._in_flight.append(_ReportsError(launch._command_buffer))
    with pytest.raises(rt.KernelError, match="fill, saxpy"):
        rt.synchronize()
    rt.synchronize()   # 报过一次就清掉了
    assert rt._in_flight == [] and rt._errors == []


class _FakeCommandBuffer:
    """假的 command buffer:状态从 status 起;还在跑(3)的,waitUntilCompleted 之后变成已完成(4)。label 是给定的名字。"""

    def __init__(self, name, status):
        self.name, self._status, self._final = name, status, 4 if status == 3 else status

    def waitUntilCompleted(self):
        self._status = self._final

    def status(self):
        return self._status

    def error(self):
        return None

    def label(self):
        return self.name


def test_reap_only_pops_from_the_head():
    """_reap 从在途表的表头起摘已结束的,出错的记下,碰到第一个没结束的就停:它后面已结束的、出错的先留着。
    synchronize() 等完之后整张表查一遍再清空,出错的一个不漏。状态:3 是还在跑,4 是已完成,5 是出错。"""
    rt.synchronize()
    head_done, head_failed = _FakeCommandBuffer("kernel_a", 4), _FakeCommandBuffer("kernel_b", 5)
    running, done, failed = _FakeCommandBuffer("kernel_c", 3), _FakeCommandBuffer("kernel_d", 4), _FakeCommandBuffer("kernel_e", 5)
    rt._in_flight.extend([head_done, head_failed, running, done, failed])
    rt._reap()
    assert rt._in_flight == [running, done, failed]
    assert len(rt._errors) == 1 and "kernel_b" in rt._errors[0]
    with pytest.raises(rt.KernelError) as info:
        rt.synchronize()
    assert "kernel_b" in str(info.value) and "kernel_e" in str(info.value)
    assert rt._in_flight == [] and rt._errors == []


def test_exit_without_synchronize_does_not_abort():
    """launch 完不 synchronize 就退出:还开着的 encoder 由 atexit 收尾、提交,不然 Metal 释放它时 abort 整个进程。
    起一个子进程(只起这一个);OPENCUDA_LAUNCH_BATCH=7 顺带验证环境变量:3 次 launch 都攒着,退出时 encoder 还开着。"""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import numpy as np; "
            "from opencuda import layer2_runtime as rt; "
            "k = rt.load_module('saxpy.metal').kernel('saxpy'); "
            "x, y = rt.to_device(np.ones(256, np.float32)), rt.to_device(np.zeros(256, np.float32)); "
            "[k.launch(1, 256, np.uint32(256), np.float32(1.0), x, y) for _ in range(3)]; "
            "print(rt.LAUNCH_BATCH, rt._encoder is not None, len(rt._names), flush=True)")
    root = os.path.dirname(os.path.dirname(os.path.abspath(rt.__file__)))
    env = dict(os.environ, OPENCUDA_LAUNCH_BATCH="7")
    done = subprocess.run([sys.executable, "-c", code, root], env=env, capture_output=True, text=True, timeout=120)
    assert done.stdout.split() == ["7", "True", "3"], done.stderr
    assert done.returncode == 0, f"子进程退出码 {done.returncode}:{done.stderr}"


# ------------------------------------------------------------------ 内存

def test_malloc_free_does_not_leak():
    gc.collect()
    rt.synchronize()
    before = rt.memory_allocated()
    for _ in range(200):
        rt.free(rt.malloc(1 << 20))
    gc.collect()
    assert rt.memory_allocated() - before < (4 << 20)   # 漏一个就是 1 MB,两百个就是 200 MB


def test_view_is_zero_copy_and_outlives_free():
    gc.collect()
    rt.synchronize()
    rt.empty_cache()   # 否则 malloc 可能拿到缓存里现成的一块,显存一点不涨
    before = rt.memory_allocated()
    buf = rt.malloc(4 << 20)
    v = buf.view(np.float32, 8)
    v[:] = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(rt.to_host(buf, np.float32, 8), np.arange(8))   # 写视图就是写 buffer
    rt.free(buf)
    with pytest.raises(ValueError, match="free"):
        rt.to_host(buf, np.float32, 8)
    with pytest.raises(ValueError, match="free"):
        rt.free(buf)
    gc.collect()
    assert rt.memory_allocated() - before >= (4 << 20)   # 视图拿着底层内存,free 之后还没还
    assert v.sum() == 28.0
    del v
    gc.collect()
    assert rt.memory_allocated() - before < (1 << 20)    # 视图没了,内存才真正还回去


def test_view_bounds():
    buf = rt.malloc(16)
    with pytest.raises(ValueError):
        buf.view(np.float32, 5)
    with pytest.raises(TypeError, match="float64"):
        buf.view(np.float64, 2)


# ------------------------------------------------------------------ 缓存分配器

def test_dropped_buffer_is_reused():
    """最后一个引用消失时,底层 MTLBuffer 进缓存;下次 malloc 同样字节数时拿到的就是它,别的字节数拿不到。"""
    gc.collect()
    rt.empty_cache()
    a = rt.malloc(4096)
    mtl = a._mtl
    del a
    assert rt._cached_bytes == 4096 and rt._cache[4096] == [mtl]
    other = rt.malloc(4100)
    assert other._mtl is not mtl
    b = rt.malloc(4096)
    assert b._mtl is mtl and rt._cached_bytes == 0


def test_free_view_and_limit_skip_the_cache(monkeypatch):
    """不进缓存的三种:显式 free 过的(真的还掉,和 cudaFree 一样);给出过 view() 的(视图还拿着这块内存,
    再发出去就和别人的数据重叠);缓存放不下的(超过 CACHE_LIMIT 的那一块直接还掉,已经在里面的不动)。"""
    gc.collect()
    rt.empty_cache()
    a = rt.malloc(4096)
    rt.free(a)
    del a
    v = rt.malloc(4096)
    view = v.view(np.float32, 4)
    del v
    assert rt._cached_bytes == 0 and view.base.owner is not None
    monkeypatch.setattr(rt, "CACHE_LIMIT", 6000)
    x, y = rt.malloc(4096), rt.malloc(4096)
    del x
    del y   # 4096 + 4096 > 6000:第二块放不下
    assert rt._cached_bytes == 4096 and len(rt._cache[4096]) == 1
    monkeypatch.setattr(rt, "CACHE_BLOCK_LIMIT", 5000)
    small, big = rt.malloc(1024), rt.malloc(5004)
    del small
    del big   # 5004 > CACHE_BLOCK_LIMIT:单块太大,总量放得下也不进缓存;小的那块照常进
    assert rt._cached_bytes == 4096 + 1024 and 5004 not in rt._cache
    monkeypatch.setattr(rt, "CACHE_LIMIT", 0)
    rt.empty_cache()
    del view
    z = rt.malloc(4096)
    del z
    assert rt._cached_bytes == 0   # CACHE_LIMIT = 0:不缓存


def test_internal_copies_do_not_block_caching():
    """memcpy_htod / memcpy_dtoh / to_device / to_host 里拷完就丢的临时视图不算「给出过视图」:上传的输入照样能进缓存。"""
    gc.collect()
    rt.empty_cache()
    x = np.arange(1000, dtype=np.float32)
    buf = rt.to_device(x)
    rt.memcpy_htod(buf, x)
    np.testing.assert_array_equal(rt.to_host(buf, np.float32, 1000), x)
    rt.memcpy_dtoh(np.empty(1000, np.float32), buf)
    assert not buf._viewed
    del buf
    assert rt._cached_bytes == 4000


def test_empty_cache_gives_memory_back():
    """缓存里的 buffer 算在 memory_allocated() 里(相当于 PyTorch 的 memory_reserved);empty_cache() 之后才还回去。"""
    gc.collect()
    rt.synchronize()
    rt.empty_cache()
    before = rt.memory_allocated()
    bufs = [rt.malloc(16 << 20) for _ in range(4)]
    del bufs
    assert rt._cached_bytes == 64 << 20
    assert rt.memory_allocated() - before >= (64 << 20)
    rt.empty_cache()
    assert rt.memory_allocated() - before < (1 << 20)


def test_reused_buffer_waits_for_queued_work():
    """缓存里的 buffer 可能还被排队中的 kernel 读写着。
    读:先发一个要跑一阵的矩阵乘读 X,放掉 X,马上 malloc 同样字节数(拿到的就是 X),用 fill 往里写别的数。
    写:先发一个矩阵乘写 C,放掉 C,马上拿回来用 fill 写。中间都不同步。
    矩阵乘必须读到旧的 X;C 最后必须是 fill 写的值。靠的是 tracked 资源:后提交的写要等先提交的读、写做完。
    数值都是小整数,float32 精确表示,逐位比较。"""
    gc.collect()
    rt.empty_cache()
    n = 1024
    A = (np.arange(n * n) % 5 - 2).astype(np.float32).reshape(n, n)
    B = (np.arange(n * n) % 3 - 1).astype(np.float32).reshape(n, n)
    dA, dB, C = rt.to_device(A), rt.to_device(B), rt.malloc(4 * n * n)
    matmul = rt.load_module("matmul_naive.metal").kernel("matmul_naive")
    fill = rt.load_module("elementwise.metal").kernel("fill")
    args = (np.uint32(n), np.uint32(n), np.uint32(n))
    matmul.launch((n // 16, n // 16), (16, 16), *args, dA, dB, C)   # 读 B
    old_B = dB._mtl
    del dB
    reused = rt.malloc(4 * n * n)
    assert reused._mtl is old_B
    fill.launch(n * n // 256, 256, np.uint32(n * n), np.float32(1000.0), reused)
    D = rt.malloc(4 * n * n)
    matmul.launch((n // 16, n // 16), (16, 16), *args, dA, reused, D)   # 写 D
    old_D = D._mtl
    del D
    again = rt.malloc(4 * n * n)
    assert again._mtl is old_D
    fill.launch(n * n // 256, 256, np.uint32(n * n), np.float32(7.0), again)
    with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
        want = A.astype(np.float64) @ B.astype(np.float64)
    np.testing.assert_array_equal(rt.to_host(C, np.float32, (n, n)), want)
    np.testing.assert_array_equal(rt.to_host(reused, np.float32, n * n), 1000.0)
    np.testing.assert_array_equal(rt.to_host(again, np.float32, n * n), 7.0)


def test_view_of_reused_buffer_waits_for_queued_work():
    """malloc 从缓存拿到的 buffer,上一个用户排队中的矩阵乘可能还在读它。这时从主机往视图里写,不能改到那次矩阵乘
    读的数据:view() 先 synchronize()。少了这一步,下面的 C 会算错(复核时实测 max|err| = 3003)。"""
    gc.collect()
    rt.empty_cache()
    n = 1024
    A = (np.arange(n * n) % 5 - 2).astype(np.float32).reshape(n, n)
    B = (np.arange(n * n) % 3 - 1).astype(np.float32).reshape(n, n)
    dA, dB, C = rt.to_device(A), rt.to_device(B), rt.malloc(4 * n * n)
    rt.load_module("matmul_naive.metal").kernel("matmul_naive").launch(
        (n // 16, n // 16), (16, 16), np.uint32(n), np.uint32(n), np.uint32(n), dA, dB, C)   # 读 B
    old_B = dB._mtl
    del dB
    reused = rt.malloc(4 * n * n)
    assert reused._mtl is old_B
    reused.view(np.float32, n * n)[:] = 1000.0
    with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
        want = A.astype(np.float64) @ B.astype(np.float64)
    np.testing.assert_array_equal(rt.to_host(C, np.float32, (n, n)), want)


def _matmul_reading(n=1024):
    """发一个读 B 的矩阵乘(要跑一阵),不同步。返回 (C, 正确答案, B 的 buffer, 这次 launch)。数值都是小整数,float32 精确表示。"""
    A = (np.arange(n * n) % 5 - 2).astype(np.float32).reshape(n, n)
    B = (np.arange(n * n) % 3 - 1).astype(np.float32).reshape(n, n)
    dA, dB, C = rt.to_device(A), rt.to_device(B), rt.malloc(4 * n * n)
    launch = rt.load_module("matmul_naive.metal").kernel("matmul_naive").launch(
        (n // 16, n // 16), (16, 16), np.uint32(n), np.uint32(n), np.uint32(n), dA, dB, C)
    with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
        want = A.astype(np.float64) @ B.astype(np.float64)
    return C, want, dB, launch


def test_reused_buffer_waits_for_pending_work(batch16):
    """test_reused_buffer_waits_for_queued_work 的攒批版:读 B 的矩阵乘还攒在没提交的 command buffer 里,B 被放回缓存、
    又被 malloc 发出去,fill 往里写 1000,这次 fill 也录进同一个 command buffer。串行 encoder 按录入顺序执行,
    矩阵乘读到的仍是旧的 B。写也一样:矩阵乘写 D(还没提交),D 放回缓存再拿出来,fill 写 7,最后必须是 7。"""
    gc.collect()
    rt.empty_cache()
    n = 1024
    C, want, dB, launch = _matmul_reading(n)
    assert _pending(launch)   # A、B、C 合计 12 MB,不到 FLUSH_BYTES
    old_B = dB._mtl
    del dB
    reused = rt.malloc(4 * n * n)
    assert reused._mtl is old_B
    fill = FILL.launch(n * n // 256, 256, np.uint32(n * n), np.float32(1000.0), reused)
    assert fill._command_buffer is launch._command_buffer
    D = rt.malloc(4 * n * n)
    write = rt.load_module("matmul_naive.metal").kernel("matmul_naive").launch(
        (n // 16, n // 16), (16, 16), np.uint32(n), np.uint32(n), np.uint32(n), C, C, D)   # 读 C(矩阵乘写完之后)写 D
    old_D = D._mtl
    del D
    again = rt.malloc(4 * n * n)
    assert again._mtl is old_D
    last = FILL.launch(n * n // 256, 256, np.uint32(n * n), np.float32(7.0), again)
    assert _pending(write) and last._command_buffer is launch._command_buffer
    np.testing.assert_array_equal(rt.to_host(C, np.float32, (n, n)), want)
    np.testing.assert_array_equal(rt.to_host(reused, np.float32, n * n), 1000.0)
    np.testing.assert_array_equal(rt.to_host(again, np.float32, n * n), 7.0)


@pytest.mark.parametrize("how", ["view", "memcpy_htod"])
def test_host_write_to_reused_buffer_waits_for_pending_work(batch16, how):
    """主机一侧:缓存发回来的 buffer 还被一个没提交的矩阵乘读着,这时用 view() 或 memcpy_htod 往里写,
    都要先把攒着的交出去、等它跑完,矩阵乘读到的仍是旧的 B。"""
    gc.collect()
    rt.empty_cache()
    n = 1024
    C, want, dB, launch = _matmul_reading(n)
    assert _pending(launch)
    old_B = dB._mtl
    del dB
    reused = rt.malloc(4 * n * n)
    assert reused._mtl is old_B
    if how == "view":
        reused.view(np.float32, n * n)[:] = 1000.0
    else:
        rt.memcpy_htod(reused, np.full(n * n, 1000.0, np.float32))
    np.testing.assert_array_equal(rt.to_host(C, np.float32, (n, n)), want)
    np.testing.assert_array_equal(rt.to_host(reused, np.float32, n * n), 1000.0)


def test_dim3_fast_path_matches_general_path():
    """两个、三个 Python int 的 tuple 走快路(第 6 版):结果和通用的那条一样;numpy 整数、bool、list 走通用的那条。"""
    for value, want in [((2, 3), (2, 3, 1)), ((2, 3, 4), (2, 3, 4)), ((2**32 - 1, 1), (2**32 - 1, 1, 1)),
                        ((np.int64(2), 3), (2, 3, 1)), ((True, 2), (1, 2, 1)), ([2, 3], (2, 3, 1)), ((5,), (5, 1, 1))]:
        got = rt._dim3(value, "grid")
        assert got == want and all(type(d) is int for d in got), value


_STRUCT_SOURCE = """#include <metal_stdlib>
using namespace metal;
struct S { uint n[2]; float a; float b[3]; };
kernel void take(constant S& s [[buffer(0)]], device float* y [[buffer(1)]], constant uint& k [[buffer(2)]],
                 uint i [[thread_position_in_grid]])
{
    if (i < s.n[0]) y[i] = s.a * float(i) + s.b[i % 3] + float(s.n[1]) + float(k);
}
struct Big { float x[1024]; };
kernel void take_big(constant Big& s [[buffer(0)]], device float* y [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    if (i < 1) y[i] = s.x[1023];
}
"""


def _struct_bytes(n, a, b, extra):
    raw = np.zeros(6, np.uint32)
    raw[:2] = n, extra
    raw.view(np.float32)[2:6] = a, *b
    return raw


def test_struct_argument_by_value(batch16):
    """按值传的结构体(constant S& s,第 6 版,AdamW 几个参数一次 launch 用它):launch 收一个字节数正好的 numpy 数组,用 setBytes
    当场抄进 command buffer:录完以后再改这个数组,已经录下的 launch 不受影响(攒着还没提交也一样)。"""
    module = rt.compile(_STRUCT_SOURCE, "struct")
    take = module.kernel("take")
    assert take._structs == {0: 24}
    y = rt.to_device(np.full(8, -1.0, np.float32))
    raw = _struct_bytes(5, 2.0, (0.5, 0.25, 0.125), 10)
    first = take.launch(1, 8, raw, y, np.uint32(100))
    raw.view(np.float32)[2] = 1000.0   # 录完再改:不影响上面那次
    assert _pending(first)
    got = rt.to_host(y, np.float32, 8)
    want = [2.0 * i + (0.5, 0.25, 0.125)[i % 3] + 110.0 for i in range(5)] + [-1.0] * 3
    np.testing.assert_array_equal(got, np.array(want, np.float32))
    take.launch(1, 8, raw, y, np.uint32(0))   # 改过的数组,下一次 launch 才看到
    assert rt.to_host(y, np.float32, 8)[1] == np.float32(1000.0 + 0.25 + 10.0)


@pytest.mark.parametrize("bad, error, needle", [
    (np.zeros(5, np.uint32), ValueError, "24 字节的结构体,收到的数组有 20 字节"),
    (np.zeros(3, np.float64), TypeError, "float64"),
    (np.zeros(12, np.uint32)[::2], TypeError, "不连续"),
    ([0] * 6, TypeError, "要一个 numpy 数组"),
    (np.float32(1.0), TypeError, "要一个 numpy 数组"),
])
def test_struct_argument_rejects(bad, error, needle, batch16):
    """结构体参数收错了东西:报清楚的错,这次什么都没录(攒着的不受影响)。"""
    take = rt.compile(_STRUCT_SOURCE, "struct").kernel("take")
    y = rt.to_device(np.zeros(8, np.float32))
    before = list(rt._names)
    with pytest.raises(error, match=needle):
        take.launch(1, 8, bad, y, np.uint32(0))
    assert rt._names == before
    with pytest.raises(TypeError, match="数组要先用 to_device"):   # 不是结构体的槽位照旧不收数组
        take.launch(1, 8, _struct_bytes(1, 0.0, (0, 0, 0), 0), np.zeros(8, np.float32), np.uint32(0))


def test_struct_argument_limited_to_4kb():
    """setBytes 只收不到 4 KB 的数据(Metal 文档),4096 字节的结构体报错,让调用方改用 DeviceBuffer。"""
    take_big = rt.compile(_STRUCT_SOURCE, "struct").kernel("take_big")
    with pytest.raises(ValueError, match="不到 4 KB"):
        take_big.launch(1, 1, np.zeros(1024, np.float32), rt.to_device(np.zeros(1, np.float32)))


def test_poisoned_workloads_reach_the_v6_and_v7_kernels(monkeypatch):
    """毒化测试的负载里真的走到了第 6 版的新 kernel(按列求和一次做完、几份一起、AdamW 几个参数一次)和第 7 版的新 kernel
    (只存 half 的中间量:GPT 里默认走到的,加上直接调第 3 层的那几个)。"""
    seen = set()
    real = rt.Kernel.launch

    def spy(kernel, grid, block, *args):
        seen.add(kernel.name)
        return real(kernel, grid, block, *args)
    monkeypatch.setattr(rt.Kernel, "launch", spy)
    _workloads()
    want = {"column_sum_once", "linear_grad_once", "linear_grad_relu_once", "linear_grad_relu_gz_once",
            "layernorm_param_grads_once", "column_sum_scale_x4", "linear_grad_x4", "linear_grad_once_x4", "adamw_multi"}
    want |= {"column_sum_h16", "column_sum_h16_once", "column_sum_h16_x4", "column_sum_h16_once_x4", "linear_grad_relu16",
             "linear_grad_relu16_once", "matmul_half_nt_relu16_h16only", "linear_half_bias_relu_h16only", "attention_tn_h16only",
             "causal_softmax_backward_y16", "attention_softmax_backward_y16"}
    assert want <= seen, want - seen


def _workloads():
    """毒化测试用的几样训练:MNIST 那样的 MLP 走 3 步 SGD;小 GPT 走 3 步 AdamW(naive 和 half 各一次,half 另有一次
    batch 20,320 行:反向的按列求和要两轮,linear_grad 等的部分和、第二轮也拿到带旧数据的 buffer;第 7 版的四个开关默认开着,
    batch 4、20 再关着各跑一次,走第 6 版的那几个 kernel),之后在 no_grad() 里再前向一次(half 时是注意力节点、MLP 节点只写 half 的
    路径);GPT 里走不到的两种按列求和一次做完(第 6 版)和第 7 版的几个 kernel 直接调第 3 层各一次;强化学习 2 次更新。
    返回每一步的 loss 和最后的全部参数。数据是随机的,不读 data/。"""
    from opencuda import layer4_half as half
    from opencuda.layer4_autograd import Tensor, cross_entropy, no_grad
    from opencuda.layer4_nn import MLP, SGD
    from opencuda.layer4_rl import reinforce_loss, rollout
    from opencuda.layer4_transformer import GPT, AdamW
    r = np.random.default_rng(0)
    out = []
    mlp = MLP([784, 128, 10], seed=0)
    opt = SGD(mlp.parameters(), lr=0.1)
    x, y = Tensor.from_numpy(r.random((64, 784), dtype=np.float32)), Tensor.from_numpy(r.integers(0, 10, 64).astype(np.uint32))
    for _ in range(3):
        loss = cross_entropy(mlp(x), y)
        loss.backward()
        opt.step()
        out.append(loss.numpy())
    out += [p.numpy() for p in mlp.parameters()]
    v7 = ("HALF_P", "FUSE_MLP", "HALF_DC", "HALF_DQKV")
    for mode, batch, v7_on in (("naive", 4, True), ("half", 4, True), ("half", 20, True), ("half", 4, False), ("half", 20, False)):
        previous = half.set_matmul(mode)
        saved = {name: getattr(half, name) for name in v7}
        for name in v7:
            setattr(half, name, v7_on)
        try:
            gpt = GPT(11, 16, width=32, heads=4, layers=2, seed=1)
            opt = AdamW(gpt.parameters(), lr=1e-2)
            idx, t = r.integers(0, 11, (batch, 16)), Tensor.from_numpy(r.integers(0, 11, 16 * batch).astype(np.uint32))
            for _ in range(3):
                loss = cross_entropy(gpt(idx), t)
                loss.backward()
                opt.step()
                out.append(loss.numpy())
            with no_grad():   # 评估(示例里验证集的做法):half 时走只写 half 的那几个 kernel(注意力节点的 no_grad 路径)
                out.append(cross_entropy(gpt(idx), t).numpy())
            out += [p.numpy() for p in gpt.parameters()]
        finally:
            half.set_matmul(previous)
            for name, value in saved.items():
                setattr(half, name, value)
    # 第 6 版:GPT 里走不到的两种按列求和一次做完(column_sum_once、带 gz 的 linear_grad),直接调第 3 层
    from opencuda import layer3_half as lh
    g = Tensor.from_numpy(r.standard_normal((300, 33)).astype(np.float32))
    yv = Tensor.from_numpy(r.standard_normal((300, 33)).astype(np.float32))
    out.append(rt.to_host(lh.column_sum(g.buf, 300, 33, 0.5, once=True), np.float32, 33))
    g16, gz, db = lh.linear_grad(g.buf, 300, 33, y=yv.buf, write_gz=True, scale=0.5, once=True)
    out += [rt.to_host(g16, np.float16, 300 * 33), rt.to_host(gz, np.float32, 300 * 33), rt.to_host(db, np.float32, 33)]
    # 第 7 版:GPT 里(默认开关下)走不到的几种,直接调第 3 层:两轮的 column_sum_half(_x4)、掩码读 half 的 linear_grad(两轮、
    # 一次做完)、y 只存 half 的 causal_softmax_backward(FUSE_SCORES 关着时那条路)
    x16 = [rt.to_device(r.standard_normal((300, 33)).astype(np.float16)) for _ in range(3)]
    y16 = rt.to_device(r.standard_normal((300, 33)).astype(np.float16))
    out.append(rt.to_host(lh.column_sum_half(x16[0], 300, 33, 0.5), np.float32, 33))
    out += [rt.to_host(o, np.float32, 33) for o in lh.column_sum_half_x4(x16, 300, 33, [0.5, 1.0, 2.0])]
    for once in (False, True):
        g16, _, db = lh.linear_grad(g.buf, 300, 33, y=y16, y_half=True, scale=0.5, once=once)
        out += [rt.to_host(g16, np.float16, 300 * 33), rt.to_host(db, np.float32, 33)]
    out.append(rt.to_host(lh.causal_softmax_backward(y16, yv.buf, 300, 33, 0.5, y_half=True), np.float16, 300 * 33))
    policy = MLP([4, 16, 2], seed=0)
    opt = AdamW(policy.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(2):
        ep = rollout(policy, r.uniform(-0.05, 0.05, (32, 4)).astype(np.float32), 30, r.random((32, 30), dtype=np.float32))
        loss = reinforce_loss(policy, ep)
        loss.backward()
        opt.step()
        out += [loss.numpy(), ep.rewards.numpy(), ep.actions.numpy()]
    return out + [p.numpy() for p in policy.parameters()]


def test_poisoned_cache_changes_nothing(monkeypatch):
    """缓存发出去的 buffer 里是旧数据,新分配的是全 0。哪个 kernel 要是没把输出整块写满、靠「新 buffer 是 0」才算对,
    换成缓存就会悄悄算错。这里把从缓存拿出来的 buffer 先整块填成 0xFF 再交出去(float32、half 都是 NaN,uint32 是
    2³² - 1),跑 MNIST、小 GPT(naive、half)、强化学习几步,结果要和关掉缓存(每次新分配、全 0)时逐位相同。"""
    monkeypatch.setattr(rt, "CACHE_LIMIT", 0)
    rt.empty_cache()
    clean = _workloads()
    monkeypatch.undo()
    real_malloc, poisoned = rt.malloc, []

    def malloc(nbytes):
        before = rt._cached_bytes
        buf = real_malloc(nbytes)
        if rt._cached_bytes < before:   # 从缓存里拿的
            rt.synchronize()            # 可能还有排队的 kernel 在用它,先等它们做完再改(只为测试)
            buf._host(np.uint8, nbytes)[:] = 0xFF
            poisoned.append(nbytes)
        return buf
    monkeypatch.setattr(rt, "malloc", malloc)
    dirty = _workloads()
    assert len(poisoned) > 1000   # 真的复用了不少
    assert len(clean) == len(dirty)
    for a, b in zip(clean, dirty):
        np.testing.assert_array_equal(a, b)
