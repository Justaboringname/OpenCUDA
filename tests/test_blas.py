"""第 3 层:每个函数和 numpy 对拍。这里只看接口(形状、新 buffer、原地与否、出错检查),
kernel 本身在 test_kernels.py 里用各种 block 大小测过。"""
import numpy as np
import pytest

from opencuda import layer3_blas as blas

rng = np.random.default_rng(1)


def rand(*shape):
    return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


def host(buf, *shape):
    return blas.download(buf, np.float32, shape)


def test_upload_download_round_trip():
    x = rand(5, 7)
    np.testing.assert_array_equal(blas.download(blas.upload(x), np.float32, (5, 7)), x)
    labels = np.arange(9, dtype=np.uint32)
    np.testing.assert_array_equal(blas.download(blas.upload(labels), np.uint32, 9), labels)


@pytest.mark.parametrize("M,N,K", [(1, 1, 1), (64, 128, 784), (37, 10, 128), (100, 129, 3)])
def test_matmul(M, N, K):
    A, B = rand(M, K), rand(K, N)
    with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
        want = A.astype(np.float64) @ B.astype(np.float64)
    got = host(blas.matmul(blas.upload(A), blas.upload(B), M, N, K), M, N)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5 * np.sqrt(K))


def test_matmul_backend_table():
    assert "naive" in blas.MATMUL_BACKENDS
    a = blas.upload(rand(2, 2))
    with pytest.raises(ValueError, match="naive"):   # 报错时列出有哪些后端
        blas.matmul(a, a, 2, 2, 2, backend="tiled")


def test_shape_checked_against_buffer_size():
    """形状传大了,kernel 会读写越界而 GPU 不报错,所以第 3 层先查字节数。"""
    a = blas.upload(rand(4, 4))
    with pytest.raises(ValueError, match="A 应该有 20 个元素"):
        blas.matmul(a, a, 5, 4, 4)
    with pytest.raises(ValueError, match="b 应该有 4 个元素"):
        blas.add_bias(a, blas.upload(rand(3)), 4, 4)


@pytest.mark.parametrize("rows,cols", [(1, 1), (64, 784), (128, 10)])
def test_transpose(rows, cols):
    x = rand(rows, cols)
    np.testing.assert_array_equal(host(blas.transpose(blas.upload(x), rows, cols), cols, rows), x.T)


def test_add():
    a, b = rand(1001), rand(1001)
    np.testing.assert_array_equal(host(blas.add(blas.upload(a), blas.upload(b), 1001), 1001), a + b)


def test_saxpy_in_place():
    x, y = rand(1001), rand(1001)
    dy = blas.upload(y)
    assert blas.saxpy(-0.1, blas.upload(x), dy, 1001) is None
    np.testing.assert_allclose(host(dy, 1001), np.float32(-0.1) * x + y, rtol=1e-6, atol=1e-6)
    # 本层只有 saxpy 原地写,x 和 y 可能是同一块 buffer:每个线程只读写自己那个元素,所以也对
    blas.saxpy(0.5, dy, dy, 1001)
    np.testing.assert_allclose(host(dy, 1001), np.float32(1.5) * (np.float32(-0.1) * x + y), rtol=1e-6, atol=1e-6)


def test_full():
    np.testing.assert_array_equal(host(blas.full(777, 1.0), 777), 1.0)


def test_relu_and_backward():
    x, dy = rand(1001), rand(1001)
    dx = blas.upload(x)
    np.testing.assert_array_equal(host(blas.relu(dx, 1001), 1001), np.maximum(x, 0))
    got = host(blas.relu_backward(blas.upload(dy), dx, 1001), 1001)
    np.testing.assert_array_equal(got, np.where(x > 0, dy, np.float32(0)))


def test_add_bias_and_column_sum():
    x, b = rand(64, 128), rand(128)
    np.testing.assert_array_equal(host(blas.add_bias(blas.upload(x), blas.upload(b), 64, 128), 64, 128), x + b)
    np.testing.assert_allclose(host(blas.column_sum(blas.upload(x), 64, 128), 128),
                               x.astype(np.float64).sum(axis=0), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("rows,cols", [(257, 3), (512, 1), (4096, 384), (65536, 2), (65537, 2), (70000, 5)])
def test_column_sum_many_rows(rows, cols):
    """rows > 256 时一轮轮分段求和,直到只剩一段。65536 行两轮;65537 行第二轮剩 257 段,还得第三轮(70000 也是)。
    输入只取 -2 到 2 的整数:部分和的绝对值不超过 2·70000 < 2²⁴,float32 算起来没有舍入,结果必须逐位等于整数和。
    (用舍入误差的上界 γ_rows·Σ|x| 当容差的话,界比真实误差大约 10⁷ 倍,漏掉整段的行都测不出来。)"""
    x = rng.integers(-2, 3, (rows, cols)).astype(np.float32)
    got = host(blas.column_sum(blas.upload(x), rows, cols), cols)
    np.testing.assert_array_equal(got, x.astype(np.int64).sum(axis=0).astype(np.float32))
    with pytest.raises(ValueError, match="x 应该有"):
        blas.column_sum(blas.upload(x), rows + 1, cols)


@pytest.mark.parametrize("n", [1, 64, 256, 257, 70000])   # 70000 要 3 轮
def test_sum_all(n):
    x = rand(n)
    got = host(blas.sum_all(blas.upload(x), n), 1)[0]
    assert got == pytest.approx(x.astype(np.float64).sum(), rel=1e-5, abs=1e-4)


@pytest.mark.parametrize("rows,classes", [(64, 10), (5, 3)])
def test_softmax_cross_entropy_and_backward(rows, classes):
    x = rand(rows, classes) * np.float32(4)
    labels = rng.integers(0, classes, rows).astype(np.uint32)
    xd = x.astype(np.float64)
    p = np.exp(xd - xd.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    per_row = -np.log(p[np.arange(rows), labels])
    dx, dl = blas.upload(x), blas.upload(labels)
    # scale = 1:每行各自的 loss;scale = 1/rows 再 sum_all:平均 loss
    np.testing.assert_allclose(host(blas.softmax_cross_entropy(dx, dl, rows, classes, 1.0), rows),
                               per_row, rtol=1e-5)
    mean = blas.sum_all(blas.softmax_cross_entropy(dx, dl, rows, classes, 1.0 / rows), rows)
    assert host(mean, 1)[0] == pytest.approx(per_row.mean(), rel=1e-5)
    onehot = np.eye(classes)[labels]
    got = host(blas.softmax_cross_entropy_backward(dx, dl, blas.full(1, 2.0), rows, classes, 1.0 / rows),
               rows, classes)
    np.testing.assert_allclose(got, 2.0 * (p - onehot) / rows, rtol=1e-5, atol=1e-7)
