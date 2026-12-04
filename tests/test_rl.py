"""强化学习(CartPole 上的 REINFORCE)的测试,从下往上:

1. 第 1 层:cartpole.metal、reinforce.metal 的每个 kernel 和 numpy(float64)对拍。尺寸不整除 block,block 也试 96;
   输出 buffer 带哨兵尾巴,漏了越界检查就能抓到。环境逐步对拍:每一步把 GPU 上一步的状态喂给参照,只比这一步。
2. 第 3 层:每个函数用超过一个 block 的尺寸和 numpy 比(grid 算少了才抓得到);参数检查。
3. 第 4 层的带权交叉熵:反向闭包收到任意上游梯度,和 MLX(CPU、float64)的 vjp 对拍。
4. 整个一次更新:采样一批 → 算损失 → 反向,参数梯度和一份独立写的参照对拍。参照在主机上用同样的随机数、
   同样的物理自己走一遍(numpy float64),梯度交给 MLX 自动求导。这是最要紧的一条。
5. 能学会;逐位可复现;训练不漏显存;整批回报都一样时(全走满)梯度逐位是 0。
6. cartpole.metal 头部的 CUDA 写法(test_cuda_dialect 逐位比过)在出界、倒杆两条结束线上也和 MSL 逐位相同。

MLX 只许出现在 tests/ 里;import 不到就 skip。
"""
import gc
import math

import numpy as np
import pytest

from opencuda import layer2_runtime as rt
from opencuda import layer3_blas as blas
from opencuda import layer3_rl as rl
from opencuda.layer4_autograd import Tensor
from opencuda.layer4_nn import MLP
from opencuda.layer4_rl import Episodes, rollout, reinforce_loss, weighted_cross_entropy
from opencuda.layer4_transformer import AdamW
from test_cuda_dialect import cuda_module

rng = np.random.default_rng(6)
THETA_LIMIT = 12 * 2 * math.pi / 360


def rand(*shape):
    return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


def blocks_for(n, block):
    return (n + block - 1) // block


SENTINEL, USENTINEL = np.float32(-7.25), np.uint32(0xDEADBEEF)


def with_tail(array, tail):
    """前面是数据,后面是 tail 个哨兵。kernel 写出界就会改掉哨兵。uint32 的数组配 uint32 的哨兵。"""
    array = np.asarray(array).reshape(-1)
    fill = USENTINEL if array.dtype == np.uint32 else SENTINEL
    return rt.to_device(np.concatenate([array, np.full(tail, fill, array.dtype)]))


def host_and_tail(buf, count, tail, shape=None, dtype=np.float32):
    """拿回前 count 个数,同时断言尾巴没被碰过。"""
    got = rt.to_host(buf, dtype, count + tail)
    np.testing.assert_array_equal(got[count:], USENTINEL if dtype == np.uint32 else SENTINEL)
    return got[:count].reshape(shape if shape is not None else count)


# ================================================================== 参照(numpy,float64)

def cartpole_reference(state, action):
    """Gymnasium CartPole-v1 的 step(),float64,一次一批。返回新状态和「走完是否结束」。"""
    x, x_dot, theta, theta_dot = (state[:, j].astype(np.float64) for j in range(4))
    force = np.where(action == 1, 10.0, -10.0)
    cos, sin = np.cos(theta), np.sin(theta)
    temp = (force + 0.05 * theta_dot ** 2 * sin) / 1.1
    thetaacc = (9.8 * sin - cos * temp) / (0.5 * (4.0 / 3.0 - 0.1 * cos ** 2 / 1.1))
    xacc = temp - 0.05 * thetaacc * cos / 1.1
    new = np.stack([x + 0.02 * x_dot, x_dot + 0.02 * xacc, theta + 0.02 * theta_dot, theta_dot + 0.02 * thetaacc], 1)
    return new, (np.abs(new[:, 0]) > 2.4) | (np.abs(new[:, 2]) > THETA_LIMIT)


def threshold_margin(state):
    """离两条结束线最近的距离。比 float32 的误差还近时,float32 和 float64 可能一边结束一边没结束。"""
    return np.minimum(np.abs(np.abs(state[:, 0]) - 2.4), np.abs(np.abs(state[:, 2]) - THETA_LIMIT))


def softmax64(logits):
    z = logits.astype(np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def inverse_cdf(p, u):
    """第一个让 u < p_0 + … + p_j 的 j;都不满足时取最后一个。也返回 u 离最近的那条分界线多远。"""
    cdf = np.cumsum(p, axis=1)
    a = np.minimum((u[:, None] >= cdf).sum(axis=1), p.shape[1] - 1)
    return a, np.abs(u[:, None] - cdf[:, :-1]).min(axis=1, initial=np.inf)


def returns_reference(rewards, discount):
    g, out = np.zeros(len(rewards)), np.zeros(rewards.shape)
    for t in reversed(range(rewards.shape[1])):
        g = rewards[:, t] + discount * g
        out[:, t] = g
    return out


def xent_reference(logits, labels, weights, scale):
    """每行的 scale·w·(-log softmax[label]) 和 dlogits / dloss[0],float64。"""
    p = softmax64(logits)
    rows = np.arange(len(labels))
    loss = scale * weights * -np.log(p[rows, labels])
    onehot = np.zeros(p.shape)
    onehot[rows, labels] = 1.0
    return loss, scale * weights[:, None].astype(np.float64) * (p - onehot)


# ================================================================== 1. kernel 和 numpy 对拍

@pytest.mark.parametrize("block", [96, 256])
def test_cartpole_step_matches_reference_step_by_step(block):
    """1000 个环境随机推 120 步,每一步把 GPU 上一步的状态喂给 float64 参照,比这一步的输出。起点撒得很开:
    有的一开始就在界外(第一步就结束),有的离边界很近。动作里掺几个 7:不是 1 就往左推(Gymnasium 的 step() 会先断言
    动作是 0 或 1,碰不到 7)。

    容差的依据:一步是 20 来次 float32 运算加精确版的 sin、cos,每次运算的相对误差至多 2^-24 ≈ 6e-8,误差相对于
    参与运算的量(状态和 τ·加速度,都在 10 以内)。最坏情况逐次累加约 30 × 6e-8 × 10 ≈ 2e-5,实际远小于此;
    取 atol = rtol = 1e-5,实测最大 2.3e-7(2026-12-03,M5 Max)。结束判定:新状态离结束线比 1e-5 还近的格子,
    float32 和 float64 可能判得不同,跳过不比(实测 120 步里只有 1 个),其余逐个相同。
    已经结束的环境:状态逐位不动,奖励 0。"""
    n, steps = 1000, 120
    r = np.random.default_rng(11)
    init = np.stack([r.uniform(-2.6, 2.6, n), r.uniform(-2, 2, n), r.uniform(-0.25, 0.25, n),
                     r.uniform(-2, 2, n)], 1).astype(np.float32)
    actions = r.integers(0, 2, (n, steps)).astype(np.uint32)
    actions[::50, 3] = 7
    grid = blocks_for(n, block)
    state, done = with_tail(init, 4 * block), with_tail(np.zeros(n, np.float32), block)
    obs, rewards = with_tail(np.zeros(4 * n * steps, np.float32), 4 * block * steps), \
        with_tail(np.zeros(n * steps, np.float32), block * steps)
    kernel, acts = rt.load_module("cartpole.metal").kernel("cartpole_step"), rt.to_device(actions)
    prev_s, prev_d, history, skipped, alive_steps = init, np.zeros(n, np.float32), [], 0, 0
    for t in range(steps):
        kernel.launch(grid, block, np.uint32(n), np.uint32(steps), np.uint32(t), acts, state, done, obs, rewards)
        s, d = host_and_tail(state, 4 * n, 4 * block, (n, 4)), host_and_tail(done, n, block)
        want, ends = cartpole_reference(prev_s, actions[:, t])
        alive = prev_d == 0
        np.testing.assert_array_equal(s[~alive], prev_s[~alive])
        np.testing.assert_array_equal(d[~alive], 1.0)
        np.testing.assert_allclose(s[alive], want[alive], rtol=1e-5, atol=1e-5)
        clear = alive & (threshold_margin(want) > 1e-5)
        np.testing.assert_array_equal(d[clear], ends[clear].astype(np.float32))
        skipped += int((alive & ~clear).sum())
        alive_steps += int(alive.sum())
        history.append((prev_s, alive))
        prev_s, prev_d = s, d
    assert skipped <= 5 and alive_steps > 5 * n and (prev_d == 1).all()   # 实测活着走的共 10,593 步;最后全结束了
    got_obs = host_and_tail(obs, 4 * n * steps, 4 * block * steps, (n, steps, 4))
    got_rewards = host_and_tail(rewards, n * steps, block * steps, (n, steps))
    for t, (s, alive) in enumerate(history):
        np.testing.assert_array_equal(got_obs[:, t], s)   # 记的是走之前的状态,逐位相同
        np.testing.assert_array_equal(got_rewards[:, t], alive.astype(np.float32))


SAMPLE_CASES = [(1, 2, 1, 0), (37, 2, 10, 9), (1000, 3, 7, 4), (300, 7, 5, 1)]   # n, classes, steps, t


@pytest.mark.parametrize("n,classes,steps,t", SAMPLE_CASES)
@pytest.mark.parametrize("block", [96, 256])
def test_sample_actions_matches_inverse_cdf(n, classes, steps, t, block):
    """和 numpy 的逆 CDF(float64)比。u 离某条分界线比 1e-5 还近时,float32 和 float64 可能落在两边,跳过不比
    (概率约 classes·2e-5,这几组里实测一个都没有)。只写第 t 列,别的格子保持原样。"""
    logits, u = rand(n, classes) * np.float32(4), rng.random((n, steps), dtype=np.float32)
    start = np.full(n * steps, 12345, np.uint32)
    actions = with_tail(start, block * steps)
    rt.load_module("reinforce.metal").kernel("sample_actions").launch(
        blocks_for(n, block), block, *(np.uint32(v) for v in (n, classes, steps, t)), rt.to_device(logits),
        rt.to_device(u), actions)
    got = host_and_tail(actions, n * steps, block * steps, (n, steps), np.uint32)
    want, margin = inverse_cdf(softmax64(logits), u[:, t].astype(np.float64))
    clear = margin > 1e-5
    assert clear.mean() > 0.99
    np.testing.assert_array_equal(got[clear, t], want[clear])
    np.testing.assert_array_equal(np.delete(got, t, axis=1), 12345)


def test_sample_actions_frequencies_follow_softmax():
    """统计:四种 logits 各抽 10 万次,每个动作的频率和 softmax 概率差不过 5 个标准误(√(p(1-p)/m))。"""
    rows = [[0.0, 0.0], [1.0, -1.0, 0.5], [3.0, 0.0, 0.0, -2.0], [0.0, -6.0]]
    m = 100_000
    for row in rows:
        logits = np.tile(np.array(row, np.float32), (m, 1))
        actions = rt.to_device(np.zeros(m, np.uint32))
        rl.sample_actions(rt.to_device(logits), rt.to_device(rng.random((m, 1), dtype=np.float32)), actions,
                          m, len(row), 1, 0)
        freq = np.bincount(rt.to_host(actions, np.uint32, m), minlength=len(row)) / m
        p = softmax64(logits[:1])[0]
        assert np.all(np.abs(freq - p) < 5 * np.sqrt(p * (1 - p) / m) + 1e-12), (row, freq, p)


def test_sample_actions_edge_cases():
    """u = 0 取第一个概率不为 0 的动作;u 是比 1 小的最大 float32 时取最后一个概率不为 0 的动作(概率下溢成 0 的
    动作永远抽不到);概率 2e-9 的动作(小于随机数的精度 2^-24)只在 u = 0 时抽到;u = 1(不在 [0, 1) 里)取最后一个。"""
    below_one = np.nextafter(np.float32(1), np.float32(0))
    cases = [  # logits, u, 应该抽到的动作
        ([0.0, 0.0], 0.0, 0), ([-200.0, 0.0], 0.0, 1), ([0.0, -200.0, 0.0], 0.0, 0),
        ([0.0, 0.0], below_one, 1), ([0.0, -200.0], below_one, 0), ([0.0, 0.0, -200.0], below_one, 1),
        ([-20.0, 0.0], 0.0, 0), ([-20.0, 0.0], 2.0 ** -24, 1), ([0.0, -20.0], below_one, 0),
        ([0.0, 0.0, 0.0], 1.0, 2), ([5.0, 1.0, 2.0], 1.0, 2),
    ]
    for logits, u, want in cases:
        x = np.array([logits], np.float32)
        actions = rt.to_device(np.full(1, 99, np.uint32))
        rl.sample_actions(rt.to_device(x), rt.to_device(np.array([[u]], np.float32)), actions, 1, x.shape[1], 1, 0)
        assert rt.to_host(actions, np.uint32, 1)[0] == want, (logits, u)


@pytest.mark.parametrize("block", [96, 256])
def test_greedy_actions(block):
    """和 np.argmax 比;一样大时取编号小的(两种都是)。"""
    n, classes, steps, t = 1000, 3, 4, 2
    logits = rand(n, classes)
    logits[::7, 2] = logits[::7, 0] = 2.0   # 第 0、2 个一样大:取 0
    actions = with_tail(np.zeros(n * steps, np.uint32), block * steps)
    rt.load_module("reinforce.metal").kernel("greedy_actions").launch(
        blocks_for(n, block), block, *(np.uint32(v) for v in (n, classes, steps, t)), rt.to_device(logits), actions)
    got = host_and_tail(actions, n * steps, block * steps, (n, steps), np.uint32)
    np.testing.assert_array_equal(got[:, t], np.argmax(logits, axis=1))
    assert np.all(got[::7, t] == 0)


@pytest.mark.parametrize("n,steps", [(1, 1), (37, 10), (1000, 500)])
@pytest.mark.parametrize("discount", [1.0, 0.99, 0.9])
@pytest.mark.parametrize("block", [96, 256])
def test_discounted_returns(n, steps, discount, block):
    """奖励是 CartPole 的样子(前面一段 1,结束后全 0),再掺一半随机实数。容差的依据:每步两次 float32 运算,
    舍入误差至多 2^-24·|G|,往前传时每步乘 γ,所以累积误差 ≤ 2·2^-24·max|G|·min(steps, 1/(1-γ))。
    γ = 1 且奖励是整数时逐位精确(500 以内的整数 float32 都能精确表示)。"""
    r = np.random.default_rng(n + steps)
    lengths = r.integers(0, steps + 1, n)
    rewards = (np.arange(steps)[None, :] < lengths[:, None]).astype(np.float32)
    rewards[n // 2:] *= r.uniform(-2, 2, (n - n // 2, steps)).astype(np.float32)
    out = with_tail(np.zeros(n * steps, np.float32), block * steps)
    rt.load_module("reinforce.metal").kernel("discounted_returns").launch(
        blocks_for(n, block), block, np.uint32(n), np.uint32(steps), np.float32(discount), rt.to_device(rewards), out)
    got, want = host_and_tail(out, n * steps, block * steps, (n, steps)), returns_reference(rewards, discount)
    horizon = steps if discount == 1.0 else min(steps, 1.0 / (1.0 - discount))
    np.testing.assert_allclose(got, want, rtol=0, atol=2 * 2.0 ** -24 * np.abs(want).max() * horizon + 1e-30)
    if discount == 1.0:   # 前一半的奖励只有 0 和 1
        np.testing.assert_array_equal(got[:n // 2], want[:n // 2])


def center_reference(returns, mask):
    """float64:活着的格子减去这一列活着的格子的平均回报,别的格子 0。"""
    alive = mask > 0
    mean = np.where(alive, returns, 0.0).astype(np.float64).sum(axis=0) / np.maximum(alive.sum(axis=0), 1)
    return np.where(alive, returns - mean, 0.0)


@pytest.mark.parametrize("n,steps", [(1, 1), (37, 10), (300, 129)])
@pytest.mark.parametrize("block", [96, 256])
def test_center_returns_kernel(n, steps, block):
    """和 float64 比。mask 为 0 的格子回报随便填(kernel 不要求它是 0),优势写 0;第 0 列一个活着的都没有(写 0,
    不出 NaN);最后一列活着的格子回报都是 97.3,优势逐位是 0。一个线程管一列,越界的线程会写到最后一行后面的哨兵上。"""
    returns, mask = rand(n, steps), (rng.random((n, steps)) < 0.7).astype(np.float32)
    mask[:, 0] = 0.0
    returns[:, -1] = np.where(mask[:, -1] > 0, np.float32(97.3), returns[:, -1])
    adv = with_tail(np.zeros(n * steps, np.float32), block)
    rt.load_module("reinforce.metal").kernel("center_returns").launch(
        blocks_for(steps, block), block, np.uint32(n), np.uint32(steps), rt.to_device(returns), rt.to_device(mask), adv)
    got = host_and_tail(adv, n * steps, block, (n, steps))
    np.testing.assert_allclose(got, center_reference(returns, mask), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(got[:, -1], 0.0)
    np.testing.assert_array_equal(got[:, 0], 0.0)


@pytest.mark.parametrize("short", [None, 17])
def test_center_returns_when_almost_every_episode_is_full(short):
    """收尾 B 的病根:4096 局、500 步、γ = 0.99,回报在 GPU 上算(float32)。全都走满时,每一列的回报逐位相同,优势要逐位
    是 0;第 17 局在第 300 步结束时,其余局在前 300 步的优势是 (G_满 - G_17) / 4096,只有 1e-3 ~ 2e-2,要和 float64 对上
    (参照用同一份 float32 回报,只比减基线这一步)。旧写法把 4096 个约 100 的回报直接加起来再除,舍入误差 1e-3 量级:
    第一种剩下最大 5.3e-3 的噪声,第二种这些小优势的相对误差中位数 0.5、最大 4.6(2026-12-03 在 CPU 上按旧写法的
    累加顺序用 float32 模拟)。steps = 500 超过一个 block,也顺带查了第 3 层算的 grid。"""
    n, steps = 4096, 500
    rewards = np.ones((n, steps), np.float32)
    if short is not None:
        rewards[short, 300:] = 0.0
    r = blas.upload(rewards)
    g = rl.discounted_returns(r, n, steps, 0.99)
    got = blas.download(rl.center_returns(g, r, n, steps), np.float32, (n, steps))
    if short is None:
        np.testing.assert_array_equal(got, 0.0)
    else:
        np.testing.assert_allclose(got, center_reference(blas.download(g, np.float32, (n, steps)), rewards),
                                   rtol=1e-5, atol=0)


XENT_CASES = [(1, 2), (37, 2), (300, 7), (1000, 3)]


@pytest.mark.parametrize("rows,classes", XENT_CASES)
@pytest.mark.parametrize("block", [96, 256])
def test_weighted_xent_kernels(rows, classes, block):
    """前向、反向都和 float64 比。第 5、7 行的 label 越界:loss 和这一行的梯度全是 NaN,而且不去读 x[label]。"""
    logits, weights = rand(rows, classes) * np.float32(5), rand(rows)
    labels = rng.integers(0, classes, rows).astype(np.uint32)
    bad = [i for i in (5, 7) if i < rows]
    labels[bad] = [classes, 2 ** 32 - 1][:len(bad)]
    scale, dloss = np.float32(0.37), np.array([1.5], np.float32)
    module = rt.load_module("reinforce.metal")
    loss, dlogits = with_tail(np.zeros(rows, np.float32), block), with_tail(np.zeros(rows * classes, np.float32),
                                                                           block * classes)
    args = (rt.to_device(logits), rt.to_device(labels), rt.to_device(weights))
    module.kernel("weighted_xent_forward").launch(
        blocks_for(rows, block), block, np.uint32(rows), np.uint32(classes), scale, *args, loss)
    module.kernel("weighted_xent_backward").launch(
        blocks_for(rows, block), block, np.uint32(rows), np.uint32(classes), scale, *args, rt.to_device(dloss),
        dlogits)
    got_loss = host_and_tail(loss, rows, block)
    got_d = host_and_tail(dlogits, rows * classes, block * classes, (rows, classes))
    ok = np.setdiff1d(np.arange(rows), bad)
    want_loss, want_d = xent_reference(logits[ok], labels[ok], weights[ok], float(scale))
    np.testing.assert_allclose(got_loss[ok], want_loss, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_d[ok], 1.5 * want_d, rtol=1e-5, atol=1e-6)
    assert np.isnan(got_loss[bad]).all() and np.isnan(got_d[bad]).all()


# ================================================================== 2. 第 3 层

def test_layer3_grids_cover_every_row():
    """第 3 层自己算 grid。每个函数都用超过一个 block 的尺寸(300 个环境、300 行),和 numpy 比。"""
    n, steps, t = 300, 6, 2
    init = rng.uniform(-0.2, 0.2, (n, 4)).astype(np.float32)
    acts = rng.integers(0, 2, (n, steps)).astype(np.uint32)
    state, done = blas.upload(init), blas.full(n, 0.0)
    obs, rewards = blas.full(4 * n * steps, 0.0), blas.full(n * steps, 0.0)
    rl.cartpole_step(state, done, blas.upload(acts), obs, rewards, n, steps, t)
    want, _ = cartpole_reference(init, acts[:, t])
    np.testing.assert_allclose(blas.download(state, np.float32, (n, 4)), want, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(blas.download(obs, np.float32, (n, steps, 4))[:, t], init)
    np.testing.assert_array_equal(blas.download(rewards, np.float32, (n, steps))[:, t], 1.0)
    logits, u = rand(n, 3), rng.random((n, steps), dtype=np.float32)
    actions = blas.upload(np.zeros(n * steps, np.uint32))
    rl.sample_actions(blas.upload(logits), blas.upload(u), actions, n, 3, steps, t)
    rl.greedy_actions(blas.upload(logits), actions, n, 3, steps, t + 1)
    got = blas.download(actions, np.uint32, (n, steps))
    want, margin = inverse_cdf(softmax64(logits), u[:, t].astype(np.float64))
    np.testing.assert_array_equal(got[margin > 1e-5, t], want[margin > 1e-5])
    np.testing.assert_array_equal(got[:, t + 1], np.argmax(logits, axis=1))
    r = (rng.random((n, steps)) < 0.8).astype(np.float32)
    g = rl.discounted_returns(blas.upload(r), n, steps, 0.9)
    np.testing.assert_allclose(blas.download(g, np.float32, (n, steps)), returns_reference(r, 0.9), rtol=1e-6)
    G = returns_reference(r, 0.9) * r   # 掩码为 0 的格子回报也得是 0:这里先乘掉
    adv = blas.download(rl.center_returns(blas.upload(G.astype(np.float32)), blas.upload(r), n, steps),
                        np.float32, (n, steps))
    want = np.where(r > 0, G - G.sum(axis=0) / r.sum(axis=0), 0.0)
    np.testing.assert_allclose(adv, want, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((want * r).sum(axis=0), 0.0, atol=1e-9)   # 每一步活着的格子上优势之和是 0
    a, b = rand(1000), rand(1000)
    assert blas.download(rl.dot(blas.upload(a), blas.upload(b), 1000), np.float32, 1)[0] == \
        pytest.approx(float((a.astype(np.float64) * b).sum()), rel=1e-5)
    rows, classes = 300, 2
    x, w, labels = rand(rows, classes), rand(rows), rng.integers(0, classes, rows).astype(np.uint32)
    args = (blas.upload(x), blas.upload(labels), blas.upload(w))
    want_loss, want_d = xent_reference(x, labels, w, 0.5)
    np.testing.assert_allclose(blas.download(rl.weighted_cross_entropy(*args, rows, classes, 0.5), np.float32, rows),
                               want_loss, rtol=1e-5, atol=1e-6)
    d = rl.weighted_cross_entropy_backward(*args, blas.full(1, 2.0), rows, classes, 0.5)
    np.testing.assert_allclose(blas.download(d, np.float32, (rows, classes)), 2.0 * want_d, rtol=1e-5, atol=1e-6)


def test_layer3_checks_arguments():
    buf = blas.full(8, 0.0)
    with pytest.raises(ValueError, match="第 4 步"):
        rl.sample_actions(buf, buf, buf, 2, 2, 4, 4)
    with pytest.raises(ValueError, match="obs 应该有 32 个元素"):
        rl.cartpole_step(buf, buf, buf, buf, buf, 2, 4, 0)
    with pytest.raises(ValueError, match="weights"):
        rl.weighted_cross_entropy(blas.full(20, 0.0), blas.full(10, 0.0), blas.full(2, 0.0), 10, 2, 1.0)


# ================================================================== 3. 第 4 层的带权交叉熵

def test_weighted_cross_entropy_vjp_matches_mlx():
    """前向输出和 MLX 比;反向闭包收到上游梯度 1.7,给出的 dlogits 和 MLX 的 vjp 比。labels、weights 不要梯度。
    容差同 test_transformer 的 test_op_vjp_matches_mlx:max|差| / max|参照| < 1e-5。"""
    mx = pytest.importorskip("mlx.core")
    rows, classes, scale = 37, 3, 0.25
    x, w = rand(rows, classes) * np.float32(3), rand(rows)
    labels = rng.integers(0, classes, rows).astype(np.uint32)
    logits = Tensor.from_numpy(x, requires_grad=True)
    out = weighted_cross_entropy(logits, Tensor.from_numpy(labels), Tensor.from_numpy(w), scale)
    assert out.shape == () and out.requires_grad
    dlogits, dlabels, dweights = out._backward(blas.full(1, 1.7))
    assert dlabels is None and dweights is None
    with mx.stream(mx.cpu):
        def f(z):
            picked = mx.take_along_axis(z, mx.array(labels.astype(np.int64)).reshape(-1, 1), axis=1)[:, 0]
            return scale * mx.sum(mx.array(w, dtype=mx.float64) * (mx.logsumexp(z, axis=1) - picked))
        outs, vjps = mx.vjp(f, [mx.array(x, dtype=mx.float64)], [mx.array(1.7, dtype=mx.float64)])
    want_out, want_d = np.array(outs[0]), np.array(vjps[0])
    assert abs(out.item() - want_out) <= 1e-5 * abs(want_out)
    got_d = blas.download(dlogits, np.float32, (rows, classes))
    assert np.abs(got_d - want_d).max() <= 1e-5 * np.abs(want_d).max()
    with pytest.raises(ValueError, match="detach"):
        weighted_cross_entropy(logits, Tensor.from_numpy(labels), Tensor.from_numpy(w, requires_grad=True), scale)
    with pytest.raises(ValueError, match="uint32"):
        weighted_cross_entropy(logits, Tensor.from_numpy(w), Tensor.from_numpy(w), scale)


# ================================================================== 4. 整个一次更新和独立的参照对拍

def reference_update(params, init, uniforms, discount):
    """参照:主机上用 float64 把同一批 rollout 自己走一遍,再照 REINFORCE 的定义算优势和 scale。
    不调用 opencuda 的任何东西,写法也不照搬它(动作用累积概率比较、物理用 numpy、回报用 Python 循环)。"""
    W1, b1, W2, b2 = params
    n, steps = uniforms.shape
    s, done = init.astype(np.float64), np.zeros(n, bool)
    obs, acts, rew = np.zeros((n, steps, 4)), np.zeros((n, steps), np.int64), np.zeros((n, steps))
    action_margin, end_margin, relu_margin = np.inf, np.inf, np.inf
    for t in range(steps):
        hidden = s @ W1 + b1
        a, margin = inverse_cdf(softmax64(np.maximum(hidden, 0) @ W2 + b2), uniforms[:, t].astype(np.float64))
        new, ends = cartpole_reference(s, a)
        alive = ~done
        action_margin = min(action_margin, margin[alive].min(initial=np.inf))
        end_margin = min(end_margin, threshold_margin(new)[alive].min(initial=np.inf))
        relu_margin = min(relu_margin, np.abs(hidden[alive]).min(initial=np.inf))
        obs[:, t], acts[:, t], rew[:, t] = s, a, alive
        s = np.where(done[:, None], s, new)
        done = done | (alive & ends)
    G = returns_reference(rew, discount)
    mask = rew > 0
    adv = np.where(mask, G - G.sum(axis=0) / np.maximum(mask.sum(axis=0), 1), 0.0)
    count = mask.sum()
    scale = 1.0 / ((math.sqrt((adv ** 2).sum() / count) + 1e-8) * float(count))
    margins = dict(action=action_margin, end=end_margin, relu=relu_margin)
    return obs, acts, rew, done, adv, scale, margins


def mlx_policy_loss(mx, params, obs, actions, adv, scale):
    W1, b1, W2, b2 = params
    logits = mx.maximum(obs @ W1 + b1, 0.0) @ W2 + b2
    picked = mx.take_along_axis(logits, actions.reshape(-1, 1), axis=1)[:, 0]
    return scale * mx.sum(adv * (mx.logsumexp(logits, axis=1) - picked))


def test_one_update_gradient_matches_independent_reference():
    """8 个环境、20 步、γ = 0.9,策略网络 4 → 16 → 2。GPU 这边走 rollout → reinforce_loss → backward;参照用同样的
    初始权重、初始状态、均匀随机数,在主机上自己走一遍(numpy float64),梯度用 MLX 自动求导。
    先比动作、奖励、done(逐个相同),再比观测、loss,最后比每个参数的梯度。
    逐个相同的前提是没有压线的情况:u 离累积概率的分界线、新状态离结束线、ReLU 的输入离 0 都不能近到 float32 和
    float64 判得不同。断言这三个余量都大于 1e-4(这组种子实测:动作 1.3e-2,结束线 1.2e-3,ReLU 2.8e-4)。
    起点撒得比 CartPole-v1 宽(它是 ±0.05),好让 20 步内有的局结束、有的走满(实测 6 局结束、2 局走满)。
    容差:观测 1e-5(实测最大差 3.7e-7,float32 的舍入误差 20 步里慢慢放大);loss 相对 1e-4(实测 7e-7);
    梯度 max|差| / max|参照| 取 1e-4(实测最大 4.7e-7)。"""
    mx = pytest.importorskip("mlx.core")
    n, steps, discount = 8, 20, 0.9
    r = np.random.default_rng(2)
    policy = MLP([4, 16, 2], seed=3)
    init = np.stack([r.uniform(-2.2, 2.2, n), r.uniform(-1, 1, n), r.uniform(-0.15, 0.15, n),
                     r.uniform(-1.5, 1.5, n)], 1).astype(np.float32)
    uniforms = r.random((n, steps), dtype=np.float32)
    params = [p.numpy().astype(np.float64) for p in policy.parameters()]
    ep = rollout(policy, init, steps, uniforms)
    loss = reinforce_loss(policy, ep, discount)
    loss.backward()
    obs, acts, rew, done, adv, scale, margins = reference_update(params, init, uniforms, discount)
    assert min(margins.values()) > 1e-4, margins
    assert 2 <= done.sum() <= n - 2, done   # 有结束的,也有走满的
    np.testing.assert_array_equal(ep.actions.numpy().reshape(n, steps), acts)
    np.testing.assert_array_equal(ep.rewards.numpy(), rew)
    np.testing.assert_array_equal(ep.done.numpy(), done)
    assert ep.mean_length() == rew.sum() / n and ep.full_fraction() == 1 - done.mean()
    np.testing.assert_allclose(ep.obs.numpy().reshape(n, steps, 4), obs, rtol=1e-5, atol=1e-5)
    with mx.stream(mx.cpu):
        want_loss, want_grads = mx.value_and_grad(lambda ps: mlx_policy_loss(
            mx, ps, mx.array(obs.reshape(-1, 4), dtype=mx.float64), mx.array(acts.reshape(-1)),
            mx.array(adv.reshape(-1), dtype=mx.float64), scale))(
            [mx.array(p, dtype=mx.float64) for p in params])
    assert loss.item() == pytest.approx(want_loss.item(), rel=1e-4, abs=1e-6)
    for p, want in zip(policy.parameters(), want_grads):
        want = np.array(want)
        assert np.abs(p.grad.numpy() - want).max() <= 1e-4 * np.abs(want).max(), p.shape


# ================================================================== 5. 学得会、可复现、不漏显存

def train(updates, n, steps, seed, hidden=64, lr=1e-2):
    """example 06 的训练循环,缩小版。返回每次更新的平均每局步数、每次的 loss 和最后的参数。"""
    r = np.random.default_rng(seed)
    policy = MLP([4, hidden, 2], seed=seed)
    opt = AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    lengths, losses = [], []
    for _ in range(updates):
        ep = rollout(policy, r.uniform(-0.05, 0.05, (n, 4)).astype(np.float32), steps,
                     r.random((n, steps), dtype=np.float32))
        loss = reinforce_loss(policy, ep)
        loss.backward()
        opt.step()
        lengths.append(ep.mean_length())
        losses.append(loss.item())
    return lengths, losses, [p.numpy() for p in policy.parameters()]


def test_learns_to_balance():
    """256 个环境、每局最多 200 步、12 次更新:最后三次的平均每局步数都超过第一次(随机策略,20 步左右)的两倍。
    种子 0 实测从 21.9 涨到 98.0,约 0.7 秒(2026-12-03,M5 Max)。种子 1~5 也试过,都过:第一次 18~24 步,
    最后三次里最小的 47~60 步。"""
    lengths, _, _ = train(12, 256, 200, seed=0)
    assert lengths[0] < 35 and min(lengths[-3:]) > 2 * lengths[0], lengths


def test_training_is_bitwise_reproducible():
    """同样的种子跑两遍:每次的平均步数、loss、最后的参数逐位相同。GPU 上没有原子加,归约的顺序固定。"""
    first, second = train(3, 64, 100, seed=4), train(3, 64, 100, seed=4)
    assert first[0] == second[0] and first[1] == second[1]
    for a, b in zip(first[2], second[2]):
        np.testing.assert_array_equal(a, b)
    assert train(1, 64, 100, seed=5)[1] != first[1][:1]   # 换个种子确实不一样


def test_training_does_not_leak():
    """和 test_transformer 的同名测试一样:关掉循环 GC,训练若干次更新,显存和活着的 DeviceBuffer 个数都不涨。
    每次再建一张图、不 backward 就扔掉:带权交叉熵的反向闭包要是捕获了自己的结果,环就留下了。"""
    r = np.random.default_rng(0)
    policy = MLP([4, 16, 2], seed=0)
    opt = AdamW(policy.parameters(), lr=1e-2, weight_decay=0.0)

    def update():
        ep = rollout(policy, r.uniform(-0.05, 0.05, (32, 4)).astype(np.float32), 30,
                     r.random((32, 30), dtype=np.float32))
        reinforce_loss(policy, ep).backward()
        opt.step()
        reinforce_loss(policy, ep)   # 建了图、不 backward

    def live_buffers():
        return sum(isinstance(o, rt.DeviceBuffer) for o in gc.get_objects())
    gc.collect()
    gc.disable()
    try:
        for _ in range(3):
            update()
        rt.synchronize()
        rt.empty_cache()   # 缓存里没人用的 buffer 不算泄漏;量之前先清掉,量的就只是活着的
        before, buffers_before = rt.memory_allocated(), live_buffers()
        for _ in range(10):
            update()
        rt.synchronize()
        rt.empty_cache()
        after, buffers_after = rt.memory_allocated(), live_buffers()
    finally:
        gc.enable()
    assert after - before < (1 << 20), f"多占了 {(after - before) / 2**20:.1f} MB"
    assert buffers_after == buffers_before, f"多了 {buffers_after - buffers_before} 个 DeviceBuffer"


def test_all_full_batch_gives_zero_gradient():
    """收尾 B:整批都走满时回报每一列都一样,优势在数学上全是 0,REINFORCE 的梯度也是 0。要求 loss 和每个参数的梯度
    逐位是 0,别让舍入噪声除以同样是噪声的标准差、变成一步正经的更新(修之前拿 4 → 64 → 2 的网络、随机的观测和动作
    量过:256 局全走满时梯度范数 4.0e-3,长短不一的一批 4.4e-3)。
    对照:同样的观测和动作,只要有一局提前结束,梯度就不是 0。"""
    n, steps = 256, 500
    r = np.random.default_rng(7)
    policy = MLP([4, 16, 2], seed=0)
    obs = Tensor.from_numpy(r.uniform(-0.05, 0.05, (n * steps, 4)).astype(np.float32))
    actions = Tensor.from_numpy(r.integers(0, 2, n * steps).astype(np.uint32))

    def loss_and_grads(rewards):
        loss = reinforce_loss(policy, Episodes(obs, actions, Tensor.from_numpy(rewards),
                                               Tensor.from_numpy(np.zeros(n, np.float32))))
        loss.backward()
        grads = [p.grad.numpy() for p in policy.parameters()]
        for p in policy.parameters():
            p.grad = None
        return loss.item(), grads
    full = np.ones((n, steps), np.float32)
    loss, grads = loss_and_grads(full)
    assert loss == 0.0 and all(np.all(g == 0.0) for g in grads)
    full[5, 300:] = 0.0
    loss, grads = loss_and_grads(full)
    assert loss != 0.0 and all(np.abs(g).max() > 0.0 for g in grads)


def test_rollout_checks_inputs():
    policy = MLP([4, 8, 2], seed=0)
    with pytest.raises(ValueError, match="float32"):
        rollout(policy, np.zeros((3, 4)), 5)
    with pytest.raises(ValueError, match="uniforms"):
        rollout(policy, np.zeros((3, 4), np.float32), 5, np.zeros((3, 4), np.float32))
    with pytest.raises(ValueError, match="logits"):   # 三个输出的网络:kernel 按两个一行读,会悄悄读错行
        rollout(MLP([4, 8, 3], seed=0), np.zeros((3, 4), np.float32), 5)


# ================================================================== 6. cartpole.metal 头部的 CUDA 写法走到两条结束线

def test_cartpole_cuda_comment_reaches_both_limits():
    """test_cuda_dialect 已经把 cartpole.metal 头部的 CUDA 写法翻译后和 MSL 逐位比过,但它的输入是 [-1, 1] 的随机数,
    x 走一步到不了 ±2.4,出界那条结束线没走到。这里用上面逐步对拍那样撒得很开的起点,两边各走 40 步,全部 buffer
    逐位相同,而且出界和倒杆两种结束都发生过。动作里掺几个 7 和 2^32 - 1:只有 1 往右推,两边要一致。"""
    n, steps = 1000, 40
    r = np.random.default_rng(12)
    init = np.stack([r.uniform(-2.6, 2.6, n), r.uniform(-2, 2, n), r.uniform(-0.25, 0.25, n),
                     r.uniform(-2, 2, n)], 1).astype(np.float32)
    actions = r.integers(0, 2, (n, steps)).astype(np.uint32)
    actions[::7, 0], actions[3::7, 1] = 7, 2 ** 32 - 1
    host = [actions, init, np.zeros(n, np.float32),
            np.zeros(4 * n * steps, np.float32), np.zeros(n * steps, np.float32)]   # actions、state、done、obs、rewards
    results = []
    for kernel in (cuda_module("cartpole.metal").kernel("cartpole_step"),
                   rt.load_module("cartpole.metal").kernel("cartpole_step")):
        bufs = [rt.to_device(h) for h in host]
        for t in range(steps):
            kernel.launch(blocks_for(n, 256), 256, np.uint32(n), np.uint32(steps), np.uint32(t), *bufs)
        results.append([rt.to_host(b, np.uint32, h.size) for b, h in zip(bufs, host)])
    for got, want in zip(*results):
        np.testing.assert_array_equal(got, want)
    state, ended = results[1][1].view(np.float32).reshape(n, 4), results[1][2].view(np.float32) > 0
    assert (ended & (np.abs(state[:, 0]) > 2.4)).any() and (ended & (np.abs(state[:, 2]) > THETA_LIMIT)).any()
