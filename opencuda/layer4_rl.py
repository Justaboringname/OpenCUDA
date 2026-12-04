"""第 4 层:强化学习。只调第 3 层和 layer4_autograd。

* weighted_cross_entropy:带逐行权重的交叉熵,一个 autograd 运算。策略梯度的损失就是它。
* rollout:n 个 CartPole 一起从给定的初始状态出发,每一步「策略网络前向 → 抽动作 → 环境走一步」,全在 GPU 上,
  走满 steps 步(结束了的环境停着不动),返回整批记录。
* reinforce_loss:REINFORCE 的损失:折扣回报 → 减每一步的基线 → 除以标准差 → 带权交叉熵。

PyTorch 本身没有环境。常见写法是 Gymnasium 的环境在 CPU 上一步步走,每一步把观测拷进 GPU 跑一次策略、
把动作拷回来。这里环境也在 GPU 上,一整批 rollout 中间不回主机。
"""
import math

import numpy as np

from . import layer3_blas as blas
from . import layer3_rl as rl
from .layer4_autograd import Tensor, _floats, _result, no_grad

ACTIONS = 2       # CartPole 的动作:0 往左推,1 往右推
MAX_STEPS = 500   # CartPole-v1 一局最多 500 步


def weighted_cross_entropy(logits, labels, weights, scale):
    """scale·Σ_r weights[r]·(-log softmax(logits[r])[labels[r]]),形状为 () 的标量。logits [rows×classes],
    labels 是 uint32 的 [rows],weights 是 float32 的 [rows]。PyTorch:
    scale * (F.cross_entropy(logits, labels, reduction="none") * weights.detach()).sum()。
    weights 当常数,不求它的梯度;要梯度的 weights 直接报错,免得它的梯度被悄悄丢掉。"""
    _floats(logits, weights)
    rows, classes = logits.shape
    if labels.shape != (rows,) or labels.dtype != np.uint32 or weights.shape != (rows,):
        raise ValueError(f"labels 要是 ({rows},) 的 uint32,weights 要是 ({rows},) 的 float32,"
                         f"收到 {labels.shape} 的 {labels.dtype} 和 {weights.shape}")
    if weights.requires_grad:
        raise ValueError("weights 当常数用,不能 requires_grad(PyTorch 里会写 weights.detach())")

    def backward(grad):
        return (rl.weighted_cross_entropy_backward(logits.buf, labels.buf, weights.buf, grad, rows, classes, scale),
                None, None)
    per_row = rl.weighted_cross_entropy(logits.buf, labels.buf, weights.buf, rows, classes, scale)
    return _result(blas.sum_all(per_row, rows), (), (logits, labels, weights), backward)


def _total(t):
    """t 所有元素的和:GPU 上 sum_all,只把一个数拿回主机。同步点。"""
    return Tensor(blas.sum_all(t.buf, t.size), ()).item()


class Episodes:
    """rollout 的结果:n 局,每局 steps 步,按环境排。都是 GPU 上的 Tensor:
    obs [n·steps, 4] 和 actions [n·steps](uint32)直接当训练数据;rewards [n, steps];done [n],1 表示杆倒了或车出界
    (哪怕正好倒在最后一步)。
    PyTorch、Gymnasium 里没有直接对应:Gymnasium 的 step() 每次只返回一步,一局的记录由调用方自己攒。"""

    def __init__(self, obs, actions, rewards, done):
        self.obs, self.actions, self.rewards, self.done = obs, actions, rewards, done
        self.n, self.steps = rewards.shape

    def mean_length(self):
        """平均每局走了几步。每走一步奖励 1,所以就是奖励总和 / n。没有直接对应。"""
        return _total(self.rewards) / self.n

    def full_fraction(self):
        """走满 steps 步、没有结束的局占几成。没有直接对应。"""
        return 1.0 - _total(self.done) / self.n


def rollout(policy, init_states, steps=MAX_STEPS, uniforms=None):
    """n 个 CartPole 从 init_states([n, 4] 的 float32)出发一起走 steps 步。第 t 步:policy 算出 logits →
    按 uniforms[:, t] 抽动作(uniforms 是 None 时取 logits 最大的,即贪心)→ 环境走一步。
    init_states 和 uniforms([n, steps] 的 [0, 1) float32)由调用方在主机上生成,开头一次拷上 GPU。
    CartPole-v1 的初始状态是每个分量独立的 U(-0.05, 0.05)。PyTorch 里没有直接对应(见模块 docstring)。"""
    init_states = np.asarray(init_states)
    n = len(init_states)
    if init_states.shape != (n, 4) or init_states.dtype != np.float32:
        raise ValueError(f"init_states 要是 [n, 4] 的 float32,收到 {init_states.shape} 的 {init_states.dtype}")
    if uniforms is not None and (uniforms.shape != (n, steps) or uniforms.dtype != np.float32):
        raise ValueError(f"uniforms 要是 ({n}, {steps}) 的 float32,收到 {uniforms.shape} 的 {uniforms.dtype}")
    state, done = blas.upload(init_states), blas.full(n, 0.0)
    u = None if uniforms is None else blas.upload(uniforms)
    # 三张表每格都会被 kernel 写到;先填 0 只因为第 3 层没有「只分配不填」的函数。0.0f 和 uint 的 0 位模式相同。
    obs, actions, rewards = blas.full(4 * n * steps, 0.0), blas.full(n * steps, 0.0), blas.full(n * steps, 0.0)
    with no_grad():
        for t in range(steps):
            logits = policy(Tensor(state, (n, 4)))   # state 下面会被原地改:hazard tracking 让它等前向读完再写
            if logits.shape != (n, ACTIONS):        # kernel 按每行 ACTIONS 个数读,形状不对会悄悄读错行
                raise ValueError(f"policy 要输出 ({n}, {ACTIONS}) 的 logits,收到 {logits.shape}")
            if u is None:
                rl.greedy_actions(logits.buf, actions, n, ACTIONS, steps, t)
            else:
                rl.sample_actions(logits.buf, u, actions, n, ACTIONS, steps, t)
            rl.cartpole_step(state, done, actions, obs, rewards, n, steps, t)
    return Episodes(Tensor(obs, (n * steps, 4)), Tensor(actions, (n * steps,), np.uint32),
                    Tensor(rewards, (n, steps)), Tensor(done, (n,)))


def reinforce_loss(policy, episodes, discount=0.99):
    """REINFORCE(Williams 1992)的损失,对参数求梯度就是策略梯度:
        loss = (1/有效步数)·Σ_{活着的 (i, t)} A[i, t]·(-log π(a[i, t] | s[i, t]))
    优势 A:折扣回报 G 减去第 t 步所有活着的环境的平均回报(基线),再除以 A 的标准差。基线是整批算的,不随这一格
    选了哪个动作而变(除了它自己约 1/n 的份额),所以减掉它不改变梯度的期望,只减小方差;除以标准差只是统一步子的尺度。
    CartPole 每走一步奖励 1、结束后是 0,奖励本身就是「这一格算数」的掩码。减完基线,活着的格子上 A 的均值是 0,
    标准差就是 √(Σ A² / 有效步数)。主机只读回 Σ A² 和有效步数这两个数,算出 scale。整批回报都一样时(比如全都走满),
    A 逐位是 0(见 center_returns),loss 和梯度也逐位是 0;AdamW 收到全 0 的梯度仍按动量走一步,PyTorch 的 Adam 也是这样。
    PyTorch 的常见写法(pytorch/examples 的 reinforce.py)是一局一局来:回报在 CPU 上倒着算、减均值除以标准差,
    loss = (-log_prob * returns).sum()。这里一批 n 局都在 GPU 上,而且按每一步减各自的平均。"""
    n, steps = episodes.n, episodes.steps
    rewards = episodes.rewards.buf
    adv = rl.center_returns(rl.discounted_returns(rewards, n, steps, discount), rewards, n, steps)
    count = _total(episodes.rewards)
    std = math.sqrt(Tensor(rl.dot(adv, adv, n * steps), ()).item() / count)
    scale = 1.0 / ((std + 1e-8) * count)
    return weighted_cross_entropy(policy(episodes.obs), episodes.actions, Tensor(adv, (n * steps,)), scale)
