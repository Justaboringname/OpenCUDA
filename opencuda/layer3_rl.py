"""第 3 层:强化学习要的库函数。和 layer3_blas.py 一样只调第 2 层:挑 kernel、算 grid、launch,全部异步。
kernel 在 layer1_kernels/ 的 cartpole.metal、reinforce.metal 里。数据都按环境排:[n, steps] 的表,第 i 个环境
第 t 步在第 i·steps + t 格。

cuBLAS、cuDNN 里没有环境、抽样、回报这些东西,下面多数函数没有对应的 CUDA 库函数,docstring 写的是 PyTorch 或
Gymnasium 里做同一件事的写法。环境和策略都放在 GPU 上、数据不经过 CPU,是 NVIDIA Isaac Gym 的思路(Makoviychuk 等
2021,arXiv:2108.10470 的摘要:物理仿真和策略训练都在 GPU 上);它的物理仿真在 GPU 上怎么分线程,这里没查。

前三个函数原地写调用方给的 buffer(像 saxpy、adamw_step):rollout 是一步一步往同一张表里填的。
其余的照第 3 层的规矩,输出自己 malloc 好再返回。
"""
import numpy as np

from .layer3_blas import _BLOCK, _blocks, _kernel, _need, _out, sum_all


def _check(t, steps, *buffers):
    if not 0 <= t < steps:
        raise ValueError(f"第 {t} 步不在 [0, {steps}) 里")
    for buf, count, what in buffers:
        _need(buf, count, what)


def cartpole_step(state, done, actions, obs, rewards, n, steps, t):
    """n 个 CartPole 各走一步:读动作 actions[i, t](uint32),把走之前的状态记进 obs[i, t],奖励写进 rewards[i, t],
    原地改 state [n, 4] 和 done [n];已经结束的环境不动,奖励 0。物理见 cartpole.metal。
    没有 CUDA 库函数对应。Gymnasium 里是 env.step(action),一次一个环境,在 CPU 上用 float64 算;它另有
    CartPoleVectorEnv,用 numpy 一次走一批,也在 CPU 上。"""
    _check(t, steps, (state, 4 * n, "state"), (done, n, "done"), (actions, n * steps, "actions"),
           (obs, 4 * n * steps, "obs"), (rewards, n * steps, "rewards"))
    _kernel("cartpole.metal", "cartpole_step").launch(
        _blocks(n), _BLOCK, np.uint32(n), np.uint32(steps), np.uint32(t), actions, state, done, obs, rewards)


def sample_actions(logits, u, actions, n, classes, steps, t):
    """按 softmax(logits[i]) 给第 i 行抽一个动作,写进 actions[i, t](uint32),用随机数 u[i, t];logits 是 [n, classes],
    u 是 [n, steps] 的 [0, 1) 均匀随机数。逆 CDF,见 reinforce.metal。
    PyTorch:torch.distributions.Categorical(logits=logits).sample()。随机数来源不同(PyTorch 用自己的生成器,
    这里由主机生成后拷上来),所以抽到的动作和 PyTorch 不会逐个相同,只是分布相同。没有直接对应的 CUDA 库函数。"""
    _check(t, steps, (logits, n * classes, "logits"), (u, n * steps, "u"), (actions, n * steps, "actions"))
    _kernel("reinforce.metal", "sample_actions").launch(
        _blocks(n), _BLOCK, *(np.uint32(v) for v in (n, classes, steps, t)), logits, u, actions)


def greedy_actions(logits, actions, n, classes, steps, t):
    """取 logits[i] 最大的动作写进 actions[i, t],一样大取编号小的。PyTorch:logits.argmax(dim=1)
    (文档说有多个最大值时返回第一个)。cuBLAS 的 cublasIsamax 找的是绝对值最大的,不是一回事。"""
    _check(t, steps, (logits, n * classes, "logits"), (actions, n * steps, "actions"))
    _kernel("reinforce.metal", "greedy_actions").launch(
        _blocks(n), _BLOCK, *(np.uint32(v) for v in (n, classes, steps, t)), logits, actions)


def discounted_returns(rewards, n, steps, discount):
    """折扣回报 G_t = r_t + discount·G_{t+1}(最后一步之后是 0),返回新的 [n, steps]。
    没有对应的 CUDA 库函数,PyTorch 也没有;常见写法是在 CPU 上对一局的奖励倒着循环。"""
    _need(rewards, n * steps, "rewards")
    returns = _out(n * steps)
    _kernel("reinforce.metal", "discounted_returns").launch(
        _blocks(n), _BLOCK, np.uint32(n), np.uint32(steps), np.float32(discount), rewards, returns)
    return returns


def center_returns(returns, mask, n, steps):
    """减基线:第 t 步的基线是 mask 为 1 的环境在这一步的平均回报,返回新的 [n, steps] 优势,mask 为 0 的格子是 0。
    一个线程管一列,先减去这一列的最大值再求平均(为什么见 reinforce.metal):回报全一样的列,优势逐位是 0。
    没有直接对应的库函数。"""
    _need(returns, n * steps, "returns")
    _need(mask, n * steps, "mask")
    adv = _out(n * steps)
    _kernel("reinforce.metal", "center_returns").launch(
        _blocks(steps), _BLOCK, np.uint32(n), np.uint32(steps), returns, mask, adv)
    return adv


def dot(a, b, n):
    """Σ a·b,返回只有 1 个元素的新 buffer:elementwise.metal 的 mul 逐元素乘,再 sum_all。
    对应 cublasSdot(handle, n, a, 1, b, 1, &result)。"""
    _need(a, n, "a")
    _need(b, n, "b")
    product = _out(n)
    _kernel("elementwise.metal", "mul").launch(_blocks(n), _BLOCK, np.uint32(n), a, b, product)
    return sum_all(product, n)


def weighted_cross_entropy(logits, labels, weights, rows, classes, scale):
    """每行的交叉熵乘 scale·weights[r],返回新的 [rows];labels 是 uint32 的 [rows]。
    PyTorch:F.cross_entropy(logits, labels, reduction='none') * weights * scale。F.cross_entropy 自己的 weight 参数
    是按类别的权重,不是按行的,对不上。cuDNN 没有对应的调用(理由同 layer3_blas.softmax_cross_entropy)。"""
    _need(logits, rows * classes, "logits")
    _need(labels, rows, "labels")
    _need(weights, rows, "weights")
    loss = _out(rows)
    _kernel("reinforce.metal", "weighted_xent_forward").launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(classes), np.float32(scale), logits, labels, weights, loss)
    return loss


def weighted_cross_entropy_backward(logits, labels, weights, dloss, rows, classes, scale):
    """上面那个函数的反向:dlogits = dloss[0]·scale·weights[r]·(softmax - onehot),返回新的 [rows×classes]。
    dloss 只有 1 个元素,是各行之和收到的梯度。没有对应的 cuDNN 调用。"""
    _need(logits, rows * classes, "logits")
    _need(labels, rows, "labels")
    _need(weights, rows, "weights")
    _need(dloss, 1, "dloss")
    dlogits = _out(rows * classes)
    _kernel("reinforce.metal", "weighted_xent_backward").launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(classes), np.float32(scale),
        logits, labels, weights, dloss, dlogits)
    return dlogits
