"""第 1 层的每个 kernel 都和 numpy 对拍。

这里故意不手动调 synchronize():to_host 走 memcpy_dtoh,它自己会先等 GPU,
这些测试也顺带验证了这一点。
"""
import numpy as np
import pytest

from opencuda import layer2_runtime as rt

rng = np.random.default_rng(0)


def blocks_for(n, block):
    return (n + block - 1) // block


def rand(*shape):
    return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


SENTINEL = np.float32(-7.25)


def out_with_tail(count, tail):
    """输出 buffer 后面多放 tail 个哨兵值,tail 取「漏了越界检查的 kernel 最远会写到哪」。
    buffer 按页分配,写出界 GPU 不报错,前 count 个结果照样对,不看哨兵就发现不了。"""
    return rt.to_device(np.full(count + tail, SENTINEL, np.float32))


def assert_tail_untouched(buf, count, tail):
    np.testing.assert_array_equal(rt.to_host(buf, np.float32, count + tail)[count:], SENTINEL)


# ------------------------------------------------------------------ saxpy

@pytest.mark.parametrize("n", [1, 255, 1000, 1 << 20, (1 << 20) + 3])
@pytest.mark.parametrize("block", [96, 256])
def test_saxpy(n, block):
    x, y = rand(n), rand(n)
    a = np.float32(1.75)
    dx, dy = rt.to_device(x), rt.to_device(y)
    k = rt.load_module("saxpy.metal").kernel("saxpy")
    k.launch(blocks_for(n, block), block, np.uint32(n), a, dx, dy)
    got = rt.to_host(dy, np.float32, n)
    np.testing.assert_allclose(got, a * x + y, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(rt.to_host(dx, np.float32, n), x)   # x 没被动过


def test_saxpy_grid_much_larger_than_n():
    """grid × block 远大于 n:越界保护必须挡住多出来的线程,不能写到 n 之后。"""
    n = 5
    y = np.zeros(64, dtype=np.float32)
    dy = rt.to_device(y)
    dx = rt.to_device(np.ones(64, dtype=np.float32))
    k = rt.load_module("saxpy.metal").kernel("saxpy")
    k.launch(4, 32, np.uint32(n), np.float32(2.0), dx, dy)
    got = rt.to_host(dy, np.float32, 64)
    np.testing.assert_array_equal(got[:n], 2.0)
    np.testing.assert_array_equal(got[n:], 0.0)


# ------------------------------------------------------------------ elementwise

@pytest.mark.parametrize("n", [1, 7, 777, 4097, 300001])
@pytest.mark.parametrize("op", ["add", "mul"])
@pytest.mark.parametrize("block", [96, 128])
def test_binary(op, n, block):
    a, b = rand(n), rand(n)
    out = out_with_tail(n, block)
    k = rt.load_module("elementwise.metal").kernel(op)
    k.launch(blocks_for(n, block), block, np.uint32(n), rt.to_device(a), rt.to_device(b), out)
    want = a + b if op == "add" else a * b
    np.testing.assert_array_equal(rt.to_host(out, np.float32, n), want)
    assert_tail_untouched(out, n, block)


@pytest.mark.parametrize("n", [1, 7, 777, 300001])
@pytest.mark.parametrize("block", [64, 96])
def test_relu(n, block):
    x = rand(n)
    out = out_with_tail(n, block)
    k = rt.load_module("elementwise.metal").kernel("relu")
    k.launch(blocks_for(n, block), block, np.uint32(n), rt.to_device(x), out)
    np.testing.assert_array_equal(rt.to_host(out, np.float32, n), np.maximum(x, 0.0))
    assert_tail_untouched(out, n, block)


@pytest.mark.parametrize("n", [1, 7, 777, 300001])
@pytest.mark.parametrize("block", [96, 256])
def test_relu_backward(n, block):
    x, dy = rand(n), rand(n)
    x[::5] = 0.0     # x = 0 处斜率取 0
    x[1::7] = np.nan  # NaN > 0 为假,梯度也是 0
    dx = out_with_tail(n, block)
    k = rt.load_module("elementwise.metal").kernel("relu_backward")
    k.launch(blocks_for(n, block), block, np.uint32(n), rt.to_device(x), rt.to_device(dy), dx)
    with np.errstate(invalid="ignore"):
        want = np.where(x > 0, dy, np.float32(0.0))
    np.testing.assert_array_equal(rt.to_host(dx, np.float32, n), want)
    assert_tail_untouched(dx, n, block)


@pytest.mark.parametrize("n", [1, 777, 300001])
@pytest.mark.parametrize("block", [96, 256])
def test_fill(n, block):
    out = rt.to_device(np.zeros(n + 5, np.float32))   # 多出来的 5 个不能被写
    k = rt.load_module("elementwise.metal").kernel("fill")
    k.launch(blocks_for(n, block), block, np.uint32(n), np.float32(1.5), out)
    got = rt.to_host(out, np.float32, n + 5)
    np.testing.assert_array_equal(got[:n], 1.5)
    np.testing.assert_array_equal(got[n:], 0.0)


# ------------------------------------------------------------------ transpose、bias

SHAPES = [(1, 1), (3, 5), (37, 10), (64, 128), (100, 129), (784, 64), (1, 5000), (5000, 1)]   # 含很宽、很窄的


@pytest.mark.parametrize("rows,cols", SHAPES)
@pytest.mark.parametrize("block", [(16, 16), (12, 5)])
def test_transpose(rows, cols, block):
    x = rand(rows, cols)
    tail = block[0] * rows + block[1]   # 列号多出 block[0]、行号多出 block[1] 时最远写到这里
    out = out_with_tail(rows * cols, tail)
    k = rt.load_module("transpose.metal").kernel("transpose")
    k.launch((blocks_for(cols, block[0]), blocks_for(rows, block[1])), block,
             np.uint32(rows), np.uint32(cols), rt.to_device(x), out)
    np.testing.assert_array_equal(rt.to_host(out, np.float32, (cols, rows)), x.T)
    assert_tail_untouched(out, rows * cols, tail)


@pytest.mark.parametrize("rows,cols", SHAPES)
@pytest.mark.parametrize("block", [96, 256])
def test_add_bias(rows, cols, block):
    x, b = rand(rows, cols), rand(cols)
    out = out_with_tail(rows * cols, block)
    k = rt.load_module("bias.metal").kernel("add_bias")
    k.launch(blocks_for(rows * cols, block), block, np.uint32(rows), np.uint32(cols),
             rt.to_device(x), rt.to_device(b), out)
    np.testing.assert_array_equal(rt.to_host(out, np.float32, (rows, cols)), x + b)
    assert_tail_untouched(out, rows * cols, block)


@pytest.mark.parametrize("rows,cols", SHAPES + [(1000, 3), (256, 7), (257, 7), (70000, 5)])
@pytest.mark.parametrize("block", [96, 256])
def test_column_sum(rows, cols, block):
    """一轮:每列 256 行一段,第 g 段第 c 列的和写在 out[g·cols + c]。和 numpy 逐段比;rows ≤ 256 时只有一段,
    就是整列的和。段数不整除 block,尾巴按多出来的线程最远会写到哪里留。"""
    x = rand(rows, cols)
    segments = blocks_for(rows, 256)
    out = out_with_tail(segments * cols, block)
    k = rt.load_module("bias.metal").kernel("column_sum")
    k.launch(blocks_for(segments * cols, block), block, np.uint32(rows), np.uint32(cols), rt.to_device(x), out)
    want = np.add.reduceat(x.astype(np.float64), np.arange(0, rows, 256), axis=0)   # [segments × cols]
    got = rt.to_host(out, np.float32, (segments, cols))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5 * np.sqrt(min(rows, 256)))
    assert_tail_untouched(out, segments * cols, block)
    if rows <= 256:   # 一个线程从第 0 行顺着加到最后一行:和改成分段之前的写法逐位相同
        serial = np.zeros(cols, np.float32)
        for r in range(rows):
            serial += x[r]
        np.testing.assert_array_equal(got[0], serial)


# ------------------------------------------------------------------ softmax_xent

def xent_reference(x, labels, scale):
    """float64 的参照:每行 loss 和 (softmax - onehot),都乘 scale。"""
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    e = np.exp(x - m)
    s = e.sum(axis=1, keepdims=True)
    rows = np.arange(len(x))
    loss = np.log(s[:, 0]) - (x[rows, labels] - m[:, 0])
    grad = e / s
    grad[rows, labels] -= 1.0
    return scale * loss, scale * grad


def xent_inputs(rows, classes, spread):
    x = rand(rows, classes) * np.float32(spread)
    labels = rng.integers(0, classes, rows).astype(np.uint32)
    labels[0] = 0                  # 第一类和最后一类都要覆盖到
    labels[-1] = classes - 1
    return x, labels


XENT_CASES = [(1, 1, 1.0), (37, 10, 3.0), (64, 10, 1000.0), (100, 129, 5.0), (300, 7, 50.0)]


@pytest.mark.parametrize("rows,classes,spread", XENT_CASES)
@pytest.mark.parametrize("block", [96, 256])
@pytest.mark.parametrize("scale_is_mean", [False, True])
def test_softmax_xent_forward(rows, classes, spread, block, scale_is_mean):
    """spread = 1000 时 logits 在 ±1000 之间,不减最大值的话 exp 早就溢出成 inf 了。"""
    x, labels = xent_inputs(rows, classes, spread)
    scale = np.float32(1.0 / rows if scale_is_mean else 1.0)
    loss = out_with_tail(rows, block)
    k = rt.load_module("softmax_xent.metal").kernel("softmax_xent_forward")
    k.launch(blocks_for(rows, block), block, np.uint32(rows), np.uint32(classes), scale,
             rt.to_device(x), rt.to_device(labels), loss)
    want, _ = xent_reference(x, labels, float(scale))
    got = rt.to_host(loss, np.float32, rows)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6 * spread * float(scale))
    assert_tail_untouched(loss, rows, block)


@pytest.mark.parametrize("rows,classes,spread", XENT_CASES)
@pytest.mark.parametrize("block", [96, 256])
def test_softmax_xent_backward(rows, classes, spread, block):
    x, labels = xent_inputs(rows, classes, spread)
    scale, upstream = np.float32(1.0 / rows), np.float32(0.75)   # upstream:loss 自己收到的梯度
    dlogits = out_with_tail(rows * classes, block * classes)   # 多出来的线程每个写一整行
    k = rt.load_module("softmax_xent.metal").kernel("softmax_xent_backward")
    k.launch(blocks_for(rows, block), block, np.uint32(rows), np.uint32(classes), scale,
             rt.to_device(x), rt.to_device(labels), rt.to_device(np.array([upstream])), dlogits)
    _, want = xent_reference(x, labels, float(scale) * float(upstream))
    np.testing.assert_allclose(rt.to_host(dlogits, np.float32, (rows, classes)), want,
                               rtol=1e-5, atol=1e-7)
    assert_tail_untouched(dlogits, rows * classes, block * classes)


def test_softmax_xent_bad_label_gives_nan():
    """label 越界时不读 x[label](那是越界访存),loss 写 NaN,训练脚本的有限性检查能看到。
    反向那几行也必须是 NaN:要是给出有限的梯度,参数会按一个不存在的类别悄悄更新。"""
    x = rand(3, 4)
    labels = np.array([1, 4, 2**32 - 1], np.uint32)
    dx, dl = rt.to_device(x), rt.to_device(labels)
    loss, dlogits = rt.malloc(4 * 3), rt.malloc(4 * 12)
    module = rt.load_module("softmax_xent.metal")
    module.kernel("softmax_xent_forward").launch(1, 32, np.uint32(3), np.uint32(4), np.float32(1.0), dx, dl, loss)
    module.kernel("softmax_xent_backward").launch(1, 32, np.uint32(3), np.uint32(4), np.float32(1.0), dx, dl,
                                                  rt.to_device(np.ones(1, np.float32)), dlogits)
    got = rt.to_host(loss, np.float32, 3)
    assert np.isfinite(got[0]) and np.isnan(got[1]) and np.isnan(got[2])
    grad = rt.to_host(dlogits, np.float32, (3, 4))
    _, want = xent_reference(x[:1], labels[:1], 1.0)
    np.testing.assert_allclose(grad[0], want[0], rtol=1e-5, atol=1e-7)
    assert np.all(np.isnan(grad[1:]))


def test_softmax_xent_extreme_and_nonfinite_logits():
    """极端值和非有限值的表现要可预期,和 float64 下的数学结果一致:±3e38 不会因为 exp 溢出变 NaN
    (减最大值的作用);全相等时 loss = log(classes);-inf 当作概率 0,正好落在正确类别上时 loss 是 inf;
    一行里有 NaN 或 +inf、或者整行都是 -inf,这一行的 loss 和梯度都是 NaN。"""
    inf, nan = np.inf, np.nan
    x = np.array([[3e38, -3e38, 0], [3e38, -3e38, 0], [5, 5, 5], [nan, 1, 2], [1, 2, inf],
                  [-inf, -inf, -inf], [-inf, 0, 1], [-inf, 0, 1]], np.float32)
    labels = np.array([0, 1, 2, 1, 0, 0, 2, 0], np.uint32)
    rows = len(x)
    dx, dl = rt.to_device(x), rt.to_device(labels)
    loss, dlogits = rt.malloc(4 * rows), rt.malloc(4 * rows * 3)
    module = rt.load_module("softmax_xent.metal")
    module.kernel("softmax_xent_forward").launch(1, 96, np.uint32(rows), np.uint32(3), np.float32(1.0), dx, dl, loss)
    module.kernel("softmax_xent_backward").launch(1, 96, np.uint32(rows), np.uint32(3), np.float32(1.0), dx, dl,
                                                  rt.to_device(np.ones(1, np.float32)), dlogits)
    p = 1 / (1 + np.e)   # [-inf, 0, 1] 的 softmax 是 [0, p, 1 - p]
    want_loss = [0, inf, np.log(3), nan, nan, nan, -np.log(1 - p), inf]
    want_grad = [[0, 0, 0], [1, -1, 0], [1 / 3, 1 / 3, -2 / 3], [nan] * 3, [nan] * 3, [nan] * 3,
                 [0, p, -p], [-1, p, 1 - p]]
    np.testing.assert_allclose(rt.to_host(loss, np.float32, rows), want_loss, rtol=1e-6)
    np.testing.assert_allclose(rt.to_host(dlogits, np.float32, (rows, 3)), want_grad, rtol=1e-6, atol=1e-7)


# ------------------------------------------------------------------ matmul_naive

@pytest.mark.parametrize("M,N,K", [(1, 1, 1), (3, 5, 7), (64, 32, 48), (100, 37, 129),
                                   (17, 256, 3), (512, 512, 512)])
@pytest.mark.parametrize("block", [(16, 16), (8, 4), (12, 5)])
def test_matmul_naive(M, N, K, block):
    A, B = rand(M, K), rand(K, N)
    tail = block[1] * N + block[0]   # 行号多出 block[1]、列号多出 block[0] 时最远写到这里
    C = out_with_tail(M * N, tail)
    k = rt.load_module("matmul_naive.metal").kernel("matmul_naive")
    grid = (blocks_for(N, block[0]), blocks_for(M, block[1]))   # (x, y) = (列, 行)
    k.launch(grid, block, np.uint32(M), np.uint32(N), np.uint32(K), rt.to_device(A), rt.to_device(B), C)
    assert_tail_untouched(C, M * N, tail)
    # 本机 numpy 2.0 用 Accelerate 做 matmul,会冒出假的浮点异常警告(不 import opencuda 也一样),
    # 结果本身是对的。真有 NaN/Inf 的话,下面的 assert_allclose 会失败。
    with np.errstate(all="ignore"):
        want = A.astype(np.float64) @ B.astype(np.float64)
    np.testing.assert_allclose(rt.to_host(C, np.float32, (M, N)), want, rtol=1e-5, atol=1e-5 * np.sqrt(K))


# ------------------------------------------------------------------ reduce_sum

def gpu_sum(buf, n, block):
    """主机端的循环:一轮把 n 个数归约成 ceil(n / block) 个部分和,直到只剩一个。

    中间结果用完马上 free:command buffer 自己 retain 着它用到的 buffer,所以就算
    kernel 还在排队,free 也是安全的。最后一个数用 to_host 取回,主机端不做任何加法。
    """
    k = rt.load_module("reduce_sum.metal").kernel("reduce_sum")
    src, owned = buf, False
    while n > 1:
        groups = blocks_for(n, block)
        dst = rt.malloc(4 * groups)
        k.launch(groups, block, np.uint32(n), src, dst)
        if owned:
            rt.free(src)
        src, n, owned = dst, groups, True
    return rt.to_host(src, np.float32, 1)[0]


@pytest.mark.parametrize("n", [1, 2, 255, 256, 257, 1000, 65537, 3999997])
@pytest.mark.parametrize("block", [32, 96, 256, 1000, 1024])
def test_reduce_sum(n, block):
    x = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    got = gpu_sum(rt.to_device(x), n, block)
    want = x.astype(np.float64).sum()
    assert got == pytest.approx(want, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("block", [1, 3, 96, 100, 256, 768, 1000, 1024])
def test_reduce_sum_one_round_any_block(block):
    """只跑一轮,逐个检查每个 block 的部分和。输入全是 1,部分和就是这个 block 管几个元素,
    整数在 float32 里精确,所以逐位相等。教科书写法遇到 96、1000 这种非 2 的幂会悄悄少加。"""
    n = 3 * block + 5
    groups = blocks_for(n, block)
    out = rt.malloc(4 * groups)
    rt.load_module("reduce_sum.metal").kernel("reduce_sum").launch(
        groups, block, np.uint32(n), rt.to_device(np.ones(n, np.float32)), out)
    want = [min(block, n - g * block) for g in range(groups)]
    np.testing.assert_array_equal(rt.to_host(out, np.float32, groups), want)


def test_reduce_sum_padding_is_zero():
    """最后一个不满的组:越界线程的槽位必须是 0。

    在输入后面紧挨着放一串很大的数(buffer 分配得比 n 大),如果 kernel 读了越界的位置,
    或者越界槽位没清零,结果会差得很远。
    """
    n = 300
    data = np.full(1024, 1e6, dtype=np.float32)
    data[:n] = 1.0
    assert gpu_sum(rt.to_device(data), n, 256) == n
