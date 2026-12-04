"""第 4 层:autograd 的梯度对拍、计算图的生命周期、训练冒烟测试、内存测试。

梯度的参照有两份:numpy 手写同一个网络的闭式前向 / 反向(float64),以及 MLX 的 mx.grad
(MLX 只许出现在 tests/ 里;import 不到就 skip)。
"""
import gc
import sys
import weakref

import numpy as np
import pytest

from opencuda import layer2_runtime as rt
from opencuda.layer4_autograd import Tensor, add_bias, cross_entropy, matmul, no_grad, relu
from opencuda.layer4_nn import MLP, SGD

rng = np.random.default_rng(2)


def rand(*shape):
    return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


def labels_for(rows, classes):
    return rng.integers(0, classes, rows).astype(np.uint32)


def mlp_reference(x, labels, W1, b1, W2, b2):
    """numpy 手写的闭式前向和反向,float64。返回 loss 和 [dW1, db1, dW2, db2]。"""
    x, W1, b1, W2, b2 = (a.astype(np.float64) for a in (x, W1, b1, W2, b2))
    rows = len(x)
    with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
        pre = x @ W1 + b1
        h = np.maximum(pre, 0.0)
        logits = h @ W2 + b2
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        loss = -np.log(p[np.arange(rows), labels]).mean()
        dlogits = (p - np.eye(W2.shape[1])[labels]) / rows   # 平均 loss 的梯度:(softmax - onehot) / batch
        dh = dlogits @ W2.T
        dpre = dh * (pre > 0)
        return loss, [x.T @ dpre, dpre.sum(axis=0), h.T @ dlogits, dlogits.sum(axis=0)]


@pytest.mark.parametrize("rows,sizes", [(64, [784, 128, 10]), (37, [13, 29, 7]), (1, [5, 3, 2])])
def test_mlp_gradients_match_numpy(rows, sizes):
    model = MLP(sizes, seed=1)
    x, labels = rand(rows, sizes[0]), labels_for(rows, sizes[-1])
    loss = cross_entropy(model(Tensor.from_numpy(x)), Tensor.from_numpy(labels))
    loss.backward()
    params = model.parameters()
    want_loss, want_grads = mlp_reference(x, labels, *(p.numpy() for p in params))
    assert loss.shape == () and loss.item() == pytest.approx(want_loss, rel=1e-5)
    for p, want in zip(params, want_grads):
        assert p.grad.shape == p.shape
        np.testing.assert_allclose(p.grad.numpy(), want, rtol=1e-4, atol=1e-6)
    # SGD 一步:p ← p - lr·grad
    before = [p.numpy() for p in params]
    SGD(params, lr=0.5).step()
    for p, old, want in zip(params, before, want_grads):
        np.testing.assert_allclose(p.numpy(), old - 0.5 * want, rtol=1e-5, atol=1e-6)


def test_mlp_gradients_match_mlx():
    mx = pytest.importorskip("mlx.core")
    model = MLP([784, 128, 10], seed=2)
    x, labels = rand(64, 784), labels_for(64, 10)
    loss = cross_entropy(model(Tensor.from_numpy(x)), Tensor.from_numpy(labels))
    loss.backward()

    def mlx_loss(params, x, y):
        W1, b1, W2, b2 = params
        logits = mx.maximum(x @ W1 + b1, 0.0) @ W2 + b2
        picked = mx.take_along_axis(logits, y[:, None], axis=1)[:, 0]
        return mx.mean(mx.logsumexp(logits, axis=1) - picked)

    params = model.parameters()
    want_loss, want_grads = mx.value_and_grad(mlx_loss)(
        [mx.array(p.numpy()) for p in params], mx.array(x), mx.array(labels.astype(np.int32)))
    assert loss.item() == pytest.approx(want_loss.item(), rel=1e-4)
    for p, want in zip(params, want_grads):
        np.testing.assert_allclose(p.grad.numpy(), np.array(want), rtol=1e-4, atol=1e-6)


def test_gradient_accumulates_when_tensor_used_twice():
    """W 在图里出现两次:loss = xent((relu(x·W))·W + b)。两条路传回的梯度要加起来。"""
    rows, d = 9, 6
    x, W, b, labels = rand(rows, d), rand(d, d), rand(d), labels_for(rows, d)
    tW, tb = Tensor.from_numpy(W, requires_grad=True), Tensor.from_numpy(b, requires_grad=True)
    h = relu(Tensor.from_numpy(x) @ tW)
    loss = cross_entropy(add_bias(h @ tW, tb), Tensor.from_numpy(labels))
    loss.backward()
    x64, W64 = x.astype(np.float64), W.astype(np.float64)
    pre = x64 @ W64
    h64 = np.maximum(pre, 0)
    logits = h64 @ W64 + b
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    dlogits = (p - np.eye(d)[labels]) / rows
    dW = h64.T @ dlogits + x64.T @ ((dlogits @ W64.T) * (pre > 0))   # 两条路之和
    np.testing.assert_allclose(tW.grad.numpy(), dW, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(tb.grad.numpy(), dlogits.sum(axis=0), rtol=1e-4, atol=1e-6)


def _one_step_loss(model, x, y):
    return cross_entropy(model(x), y)


def test_backward_makes_new_grads_and_frees_graph():
    model = MLP([8, 4, 3], seed=0)
    x, y = Tensor.from_numpy(rand(5, 8)), Tensor.from_numpy(labels_for(5, 3))
    loss = _one_step_loss(model, x, y)
    loss.backward()
    first = [p.grad for p in model.parameters()]
    with pytest.raises(RuntimeError, match="retain_graph"):   # 图已经拆了
        loss.backward()
    _one_step_loss(model, x, y).backward()   # 参数没变,再来一遍:梯度一样,不是翻倍
    for p, g in zip(model.parameters(), first):
        assert p.grad is not g
        np.testing.assert_array_equal(p.grad.numpy(), g.numpy())


def test_no_grad_records_nothing():
    model = MLP([8, 4, 3], seed=0)
    with no_grad():
        out = model(Tensor.from_numpy(rand(5, 8)))
        loss = cross_entropy(out, Tensor.from_numpy(labels_for(5, 3)))
    assert not out.requires_grad and out._parents == () and out._backward is None
    with pytest.raises(RuntimeError, match="需要梯度的标量"):   # loss 是标量,报错只因为它不需要梯度
        loss.backward()


def test_no_grad_restored_after_exception():
    model = MLP([8, 4, 3], seed=0)
    with pytest.raises(KeyError):
        with no_grad():
            raise KeyError("评估中途出错")
    assert model(Tensor.from_numpy(rand(5, 8))).requires_grad   # 出了 no_grad 又开始记计算图


def test_deep_chain_does_not_hit_recursion_limit():
    """一条比 Python 递归上限还深的链:2000 次 relu。拓扑排序要是递归写的,这里就 RecursionError。
    输入全为正,relu 原样放行,所以 x 的梯度就是 softmax(x) - onehot。"""
    depth = 2 * sys.getrecursionlimit()
    x_host = rng.uniform(0.5, 1.0, (1, 3)).astype(np.float32)
    x = Tensor.from_numpy(x_host, requires_grad=True)
    h = x
    for _ in range(depth):
        h = h.relu()
    cross_entropy(h, Tensor.from_numpy(np.array([1], np.uint32))).backward()
    p = np.exp(x_host.astype(np.float64))
    p /= p.sum()
    np.testing.assert_allclose(x.grad.numpy(), p - np.eye(3)[[1]], rtol=1e-5, atol=1e-7)


def test_sgd_does_not_reuse_a_stale_grad():
    """第二步的 loss 只用到 A。B 不在这张图里,不能被第一步留下的旧梯度再推一次
    (PyTorch 每步 zero_grad(set_to_none=True) 之后,这种参数的 .grad 是 None,step 跳过它)。"""
    A = Tensor.from_numpy(rand(3, 2), requires_grad=True)
    B = Tensor.from_numpy(rand(3, 2), requires_grad=True)
    x, y = Tensor.from_numpy(rand(4, 3)), Tensor.from_numpy(labels_for(4, 2))
    opt = SGD([A, B], lr=0.5)
    cross_entropy(x @ B, y).backward()
    opt.step()
    b_after_first_step = B.numpy()
    cross_entropy(x @ A, y).backward()
    opt.step()
    np.testing.assert_array_equal(B.numpy(), b_after_first_step)


def test_diamond_graph_matches_finite_differences():
    """菱形图:z = x·W 同时走两条路(relu(z) 和 z 本身),在 matmul 汇合,z 的梯度要把两条路加起来。
    参照不用闭式公式,而是在主机上用 float64 对 loss 做中心差分,和 GPU 的解析梯度比。"""
    d, h = 5, 1e-5
    r = np.random.default_rng(60)
    x, W, b = (r.uniform(-1.0, 1.0, s).astype(np.float32) for s in [(d, d), (d, d), d])
    y = r.integers(0, d, d).astype(np.uint32)

    def loss64(x, W, b):
        with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
            z = x @ W
            logits = np.maximum(z, 0.0) @ z + b
        m = logits.max(axis=1, keepdims=True)
        return np.mean(np.log(np.exp(logits - m).sum(axis=1)) + m[:, 0] - logits[np.arange(d), y])

    arrays = [a.astype(np.float64) for a in (x, W, b)]
    with np.errstate(all="ignore"):
        assert np.abs(arrays[0] @ arrays[1]).min() > 1e-3   # 离 relu 的折点够远,差分才可信
    ts = [Tensor.from_numpy(a, requires_grad=True) for a in (x, W, b)]
    z = ts[0] @ ts[1]
    cross_entropy(add_bias(matmul(z.relu(), z), ts[2]), Tensor.from_numpy(y)).backward()
    for t, a in zip(ts, arrays):
        want = np.zeros_like(a)
        for i in np.ndindex(a.shape):
            old = a[i]
            a[i] = old + h
            up = loss64(*arrays)
            a[i] = old - h
            down = loss64(*arrays)
            a[i] = old
            want[i] = (up - down) / (2 * h)
        np.testing.assert_allclose(t.grad.numpy(), want, rtol=1e-4, atol=1e-6)


def test_intermediates_die_right_after_backward():
    """引用计数就能回收整张图(没有引用环):关掉循环 GC,中间结果在 backward() 返回后就没了。"""
    model = MLP([8, 4, 3], seed=0)
    x, y = Tensor.from_numpy(rand(5, 8)), Tensor.from_numpy(labels_for(5, 3))
    gc.collect()
    gc.disable()
    try:
        hidden = model.layers[0](x).relu()
        ref, buf_ref = weakref.ref(hidden), weakref.ref(hidden.buf)
        loss = cross_entropy(model.layers[1](hidden), y)
        del hidden
        assert ref() is not None   # backward 之前:计算图拿着它
        loss.backward()
        assert ref() is None and buf_ref() is None
        assert loss.item() > 0     # loss 自己那个数还在
    finally:
        gc.enable()


def test_training_loss_goes_down():
    """合成数据:10 个高斯团,20 维。几十步 SGD 之后 loss 应该明显下降。"""
    data_rng = np.random.default_rng(3)
    centers = data_rng.normal(0.0, 2.0, (10, 20))
    labels = data_rng.integers(0, 10, 640)
    x = (centers[labels] + data_rng.normal(0.0, 1.0, (640, 20))).astype(np.float32)
    labels = labels.astype(np.uint32)
    model = MLP([20, 32, 10], seed=0)
    opt = SGD(model.parameters(), lr=0.1)
    losses = []
    for step in range(60):
        i = (step % 10) * 64
        loss = _one_step_loss(model, Tensor.from_numpy(x[i:i + 64]), Tensor.from_numpy(labels[i:i + 64]))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.all(np.isfinite(losses))
    assert np.mean(losses[-10:]) < 0.5 * np.mean(losses[:10])


def test_training_does_not_leak_or_deadlock():
    """连续几百步训练,中间不同步,显存不持续增长。

    同一个 batch 只上传一次,也不调 item():这两个都会同步,这里要的是 launch 一个接一个。
    循环 GC 关掉,所以只要有引用环、或者哪里留住了中间结果,显存就会涨(故意每步留住一个
    64×128 的隐藏层,300 步实测涨 9.4 MB)。小 buffer 漏了显存看不太出来(每步留住 1 个数的 loss,
    300 步只涨 0.12 MB),所以再数一遍活着的 DeviceBuffer 对象,一个都不许多。
    每次 launch 一个 command buffer 时,这个规模下在途的实测最多二十几个,顶不到 64 的上限(攒着交时更少);顶到上限时只是阻塞,
    见 test_runtime 的 test_launch_blocks_at_64_in_flight。
    """
    model = MLP([784, 128, 10], seed=0)
    opt = SGD(model.parameters(), lr=0.01)
    x, y = Tensor.from_numpy(rand(64, 784)), Tensor.from_numpy(labels_for(64, 10))

    def step():
        _one_step_loss(model, x, y).backward()
        opt.step()

    def live_buffers():
        return sum(isinstance(o, rt.DeviceBuffer) for o in gc.get_objects())
    gc.collect()
    gc.disable()
    try:
        for _ in range(20):   # 预热:kernel 都编译好、pipeline 都建好
            step()
        rt.synchronize()
        rt.empty_cache()   # 缓存里没人用的 buffer 不算泄漏;量之前先清掉,量的就只是活着的
        before, buffers_before = rt.memory_allocated(), live_buffers()
        for _ in range(300):
            step()
        rt.synchronize()
        rt.empty_cache()
        after, buffers_after = rt.memory_allocated(), live_buffers()
    finally:
        gc.enable()
    assert after - before < (1 << 20), f"300 步之后多占了 {(after - before) / 2**20:.1f} MB"
    assert buffers_after == buffers_before, f"300 步之后多了 {buffers_after - buffers_before} 个 DeviceBuffer"
    assert np.all(np.isfinite(model.layers[0].weight.numpy()))


def test_ops_reject_non_float32_tensors():
    """uint32 的 Tensor 进运算要报错:它的位被 kernel 当成 float 读,会悄悄算出全 0。"""
    ints = Tensor.from_numpy(np.arange(6, dtype=np.uint32).reshape(2, 3))
    floats = Tensor.from_numpy(rand(3, 3))
    with pytest.raises(TypeError, match="float32"):
        matmul(ints, floats)
    with pytest.raises(TypeError, match="float32"):
        relu(ints)
    with pytest.raises(TypeError, match="float32"):
        add_bias(ints, Tensor.from_numpy(rand(3)))
    with pytest.raises(TypeError, match="float32"):
        cross_entropy(ints, Tensor.from_numpy(np.zeros(2, dtype=np.uint32)))
    with pytest.raises(TypeError, match="梯度"):
        Tensor.from_numpy(np.zeros(3, dtype=np.uint32), requires_grad=True)
