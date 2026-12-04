"""在 Apple GPU 上用策略梯度(REINFORCE)教一个小网络玩 CartPole。

几千个 CartPole 环境在 GPU 上一起仿真,一个线程管一个环境(cartpole.metal)。每次更新:
1. 所有环境从随机初始状态出发,一起走满 500 步(CartPole-v1 的上限),已经结束的环境停着不动、奖励记 0。
   每一步:策略网络前向出 logits → 按 softmax 抽动作 → 环境走一步,三样都在 GPU 上,中间不回主机。
2. 折扣回报、减每一步的平均回报(基线)、除以标准差,得到每一格的优势,也都在 GPU 上。
3. 损失 = 优势 × 所选动作的负对数概率,在所有走过的格子上取平均;反向、AdamW 更新。
主机只做三件事:用 numpy 生成初始状态和均匀随机数(每次更新拷上去一次),读回几个求和的结果算均值、标准差,打印。

CartPole-v1 的规则:每走一步奖励 1,杆偏离竖直超过 12° 或小车出了 ±2.4 就结束,最多 500 步;Gymnasium 给它登记的
reward_threshold 是 475。物理照 Gymnasium 的 CartPole-v1 写,对着它的源码核对过(本机没装 Gymnasium,没和它的输出
对拍),用的是 float32,它用 float64。

矩阵乘默认用 mpp(Metal 4 的 matmul2d,全程 float32;要 macOS 26 以上,更老的系统加 --matmul naive)。反向里权重的梯度
dW = Aᵀ·dC 要把所有环境、所有步(4096 × 500 = 2,048,000 行)加起来,naive 的写法一个线程顺着加两百万项,一次更新
约 700 毫秒里它占了 600;换成 mpp 一次更新约 200 毫秒(2026-12-04,M5 Max)。两者只有求和的顺序不同,学到的策略一样好,
打印的数字在末位上不同。

运行:python3 -I examples/cartpole.py [--envs 4096] [--updates 60] [--lr 1e-2] [--seed 0] [--matmul mpp]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 让脚本找到 opencuda 包
from opencuda.layer4_half import CHOICES, set_matmul                # 矩阵乘的后端
from opencuda.layer4_nn import MLP                                  # 策略网络:4 → 64 → 2
from opencuda.layer4_rl import MAX_STEPS, reinforce_loss, rollout   # 环境和 REINFORCE
from opencuda.layer4_transformer import AdamW                       # torch.optim.AdamW

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--envs", type=int, default=4096, help="每次更新并行跑几个环境(几局)")
parser.add_argument("--updates", type=int, default=60, help="更新几次")
parser.add_argument("--lr", type=float, default=1e-2)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--hidden", type=int, default=64, help="策略网络隐层的宽度")
parser.add_argument("--discount", type=float, default=0.99, help="折扣 γ")
parser.add_argument("--matmul", choices=[c for c in CHOICES if "half" not in c], default="mpp",
                    help="矩阵乘的后端(默认 mpp;half 在两百万行上的梯度下溢没验证过,这里不给选)")
args = parser.parse_args()
set_matmul(args.matmul)
N, T = args.envs, MAX_STEPS


def start(rng, n):
    """CartPole-v1 的初始状态:四个数各自取 U(-0.05, 0.05)。"""
    return rng.uniform(-0.05, 0.05, (n, 4)).astype(np.float32)


# PyTorch:policy = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 2)).cuda()
#          opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
policy = MLP([4, args.hidden, 2], seed=args.seed)
opt = AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)   # weight_decay = 0 时就是 Adam
rng = np.random.default_rng(args.seed)
print(f"CartPole-v1:{N} 个环境并行,每局最多 {T} 步;策略网络 4 → {args.hidden} → 2(ReLU);"
      f"AdamW(lr {args.lr},weight_decay 0),γ = {args.discount},{args.updates} 次更新,种子 {args.seed};矩阵乘用 {args.matmul}")

best, steps_taken, begin = 0.0, 0.0, time.perf_counter()
for update in range(1, args.updates + 1):
    # 随机数一律直接生成 float32:float64 的 [0, 1) 转成 float32 时可能舍入成 1.0
    episodes = rollout(policy, start(rng, N), T, rng.random((N, T), dtype=np.float32))
    loss = reinforce_loss(policy, episodes, args.discount)
    loss.backward()
    opt.step()
    length = episodes.mean_length()   # 同步点:在 GPU 上求和,只拿回一个数
    best, steps_taken = max(best, length), steps_taken + length * N
    print(f"第 {update:3d} 次更新:这一批平均每局 {length:6.1f} 步,最好的一批 {best:6.1f} 步,"
          f"已用 {time.perf_counter() - begin:5.1f} 秒")
train_seconds = time.perf_counter() - begin
print(f"训练 {args.updates} 次更新用了 {train_seconds:.1f} 秒,环境一共真正走了 {steps_taken:,.0f} 步"
      f"(含前向、反向和更新,每秒 {steps_taken / train_seconds:,.0f} 步)")

# 评估:一批全新的环境(另一个种子),不再更新。贪心 = 每步取概率最大的动作;采样 = 和训练时一样按概率抽。
eval_rng = np.random.default_rng(args.seed + 1)
for name, uniforms in [("贪心", None), ("采样", eval_rng.random((N, T), dtype=np.float32))]:
    tick = time.perf_counter()
    episodes = rollout(policy, start(eval_rng, N), T, uniforms)
    length, full = episodes.mean_length(), round(episodes.full_fraction() * N)   # 两个都是同步点
    seconds = time.perf_counter() - tick
    print(f"评估({name},{N} 个新环境):平均每局 {length:.2f} 步,走满 {T} 步的 {full}/{N} 局;"
          f"{N} × {T} = {N * T:,} 个环境步用了 {seconds:.2f} 秒,每秒 {N * T / seconds:,.0f} 步"
          f"(其中真正走了的 {length * N:,.0f} 步,每秒 {length * N / seconds:,.0f} 步)")
