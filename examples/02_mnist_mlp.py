"""第二课:在 Apple GPU 上训练一个 MNIST 手写数字分类器。

784 → 128 → 10 的两层全连接网络(MLP),batch 64,SGD。前向、反向、参数更新全在 GPU 上,
一路穿过四层:这个脚本(相当于你写的 PyTorch 训练脚本)→ 第 4 层 autograd / nn
→ 第 3 层 blas → 第 2 层运行时 → 第 1 层 kernel。每一步旁边写了 PyTorch 版本会怎么写。

运行:python3 -I examples/02_mnist_mlp.py [--epochs 1] [--limit N] [--lr 0.1]
加 -I 是因为 MNIST 是下载来的文件:-I 让 Python 不把脚本所在目录和用户级 site-packages 自动加进模块搜索路径
(本脚本自己只把仓库根目录加进去)。
"""
import argparse
import gzip
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # 让脚本找到 opencuda 包
from opencuda.layer4_autograd import Tensor, cross_entropy, no_grad   # import torch, torch.nn.functional as F
from opencuda.layer4_nn import MLP, SGD                               # torch.nn、torch.optim


def load_mnist(directory, prefix, count):
    """读 MNIST 的 IDX 格式:gzip 解压后,开头是大端 int32 的文件头,后面是 uint8 原始字节。
    只用 gzip + np.frombuffer,不用 pickle / np.load:下载来的文件不该有机会执行代码。
    PyTorch: torchvision.datasets.MNIST(root, train=..., download=False)
    """
    with gzip.open(os.path.join(directory, f"{prefix}-images-idx3-ubyte.gz"), "rb") as f:
        raw = f.read()
    magic, n, rows, cols = np.frombuffer(raw, ">i4", 4)
    if (magic, n, rows, cols) != (2051, count, 28, 28) or len(raw) != 16 + n * 784:
        raise ValueError(f"{prefix} 图像文件头不对:{(magic, n, rows, cols)}")
    images = np.frombuffer(raw, np.uint8, offset=16).reshape(n, 784)
    with gzip.open(os.path.join(directory, f"{prefix}-labels-idx1-ubyte.gz"), "rb") as f:
        raw = f.read()
    magic, n = np.frombuffer(raw, ">i4", 2)
    if (magic, n) != (2049, count) or len(raw) != 8 + n:
        raise ValueError(f"{prefix} 标签文件头不对:{(magic, n)}")
    labels = np.frombuffer(raw, np.uint8, offset=8)
    # 在主机上装数据,和 PyTorch 官方 MNIST 示例一样(torchvision 的变换也在 CPU 上做):
    # ToTensor() 把像素缩放到 [0, 1];Normalize((0.1307,), (0.3081,)) 再减均值、除标准差,
    # 这两个数是训练集像素的均值和标准差。输入以 0 为中心时 SGD 收敛快得多:
    # 实测不做这一步,1 个 epoch 后测试准确率约 92.9%,做了约 96%。
    # 标签转成 uint32,和 kernel 里的 device const uint* 对上。
    pixels = (images.astype(np.float32) / 255.0 - np.float32(0.1307)) / np.float32(0.3081)
    return pixels, labels.astype(np.uint32)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--limit", type=int, default=None, help="只用前 N 个训练样本")
parser.add_argument("--data", default=os.path.join(ROOT, "data", "mnist"))
parser.add_argument("--lr", type=float, default=0.1)
args = parser.parse_args()

# 1. 数据。整份留在主机内存里,每一步只把一个 batch 拷上 GPU。
train_x, train_y = load_mnist(args.data, "train", 60000)
test_x, test_y = load_mnist(args.data, "t10k", 10000)
if args.limit:
    train_x, train_y = train_x[:args.limit], train_y[:args.limit]
n, batch = len(train_x), 64
print(f"训练样本 {n},测试样本 {len(test_x)},batch {batch},lr {args.lr},epochs {args.epochs}")

# 2. 模型和优化器。权重在主机上随机初始化,拷上 GPU。
#    PyTorch: model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).to("cuda")
#             opt = torch.optim.SGD(model.parameters(), lr=0.1)
model = MLP([784, 128, 10], seed=0)
opt = SGD(model.parameters(), lr=args.lr)
rng = np.random.default_rng(0)

for epoch in range(args.epochs):
    order = rng.permutation(n)   # PyTorch: DataLoader(..., shuffle=True),最后一个不满的 batch 也照用
    losses = []
    start_time = time.perf_counter()
    for start in range(0, n, batch):
        idx = order[start:start + batch]
        # 3. 一个 batch 拷上 GPU。和 cudaMemcpy 一样,拷之前先等上一步的 kernel 跑完。
        #    PyTorch: x, y = x.to("cuda"), y.to("cuda")
        x = Tensor.from_numpy(train_x[idx])
        y = Tensor.from_numpy(train_y[idx])
        # 4. 前向:每个运算 launch 一两个 kernel 就返回,同时记下计算图。
        #    PyTorch: loss = F.cross_entropy(model(x), y)
        loss = cross_entropy(model(x), y)
        # 5. 反向:按拓扑序倒着走计算图,参数拿到新的 .grad。
        #    PyTorch: opt.zero_grad(); loss.backward()   这里每次都生成新梯度,不用 zero_grad
        loss.backward()
        # 6. 更新参数:每个参数一次 saxpy,p = -lr·grad + p。
        #    PyTorch: opt.step()
        opt.step()
        # 7. 拿回这一步的 loss。item() 是同步点,要等这一步的 kernel 全跑完。
        #    PyTorch: running_loss += loss.item()
        #    (PyTorch 里要先 .item() 再累加:直接 running_loss += loss 会把每一步的计算图都串起来留着)
        losses.append(loss.item())
    seconds = time.perf_counter() - start_time
    mean_loss = math.fsum(losses) / len(losses)   # 已经在主机上的数,只是记账
    # relu(NaN) = 0 会把 NaN 藏在网络中间,但 loss 本身是 NaN / inf 一定能看到
    if not math.isfinite(mean_loss):
        sys.exit(f"epoch {epoch + 1}:loss 是 {mean_loss},训练发散或有 bug")
    print(f"epoch {epoch + 1}:平均 loss {mean_loss:.4f},训练 {seconds:.1f} 秒({n / seconds:.0f} 样本/秒)")

# 8. 测试集准确率。前向在 GPU 上算出 logits,再拿回主机用 numpy 做 argmax、数对了几个:
#    这一步只是拿回主机看结果,不在训练的计算路径上。
#    PyTorch: with torch.no_grad(): pred = model(x).argmax(dim=1); correct += (pred == y).sum().item()
correct = 0
with no_grad():
    for start in range(0, len(test_x), 1000):
        logits = model(Tensor.from_numpy(test_x[start:start + 1000])).numpy()
        correct += int((logits.argmax(axis=1) == test_y[start:start + 1000]).sum())
print(f"测试集准确率:{correct / len(test_x):.2%}({correct} / {len(test_x)})")
