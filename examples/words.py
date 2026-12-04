"""在 Apple GPU 上训练一个会「造词」的字符级小模型。

数据是系统自带的英文词表 /usr/share/dict/words(不是下载的),只留全是 a–z 小写、长度 3 到 12 的词,
打乱后 9:1 分成训练集和验证集。模型看前 3 个字符,猜下一个字符:输入是这 3 个字符的 one-hot 拼起来
(3 × 27 维;27 = 26 个字母,加一个表示「词的开头 / 结尾」的 .),经过 MLP 输出 27 类的 logits。
前向、反向、参数更新都在 GPU 上,一路穿过四层,和 MNIST 示例一样;numpy 只在主机上装数据、算参照、抽样。

训练完让它一个字符一个字符地造 30 个词:每一步在 GPU 上前向拿 logits,拿回主机用 numpy 做 softmax、按概率抽样。
两个参照(主机上用 numpy 算):均匀乱猜的 loss ln 27 ≈ 3.30;只看前 3 个字符的计数表(加一平滑)的验证 loss。

运行:python3 -B examples/words.py [--epochs 8] [--hidden 512] [--batch 256] [--lr 1.0](最后一个 epoch 用 lr/10)
"""
import argparse
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 让脚本找到 opencuda 包
from opencuda.layer4_autograd import Tensor, cross_entropy, no_grad
from opencuda.layer4_nn import MLP, SGD

CONTEXT, VOCAB, MAX_LEN = 3, 27, 20
ALPHABET = ".abcdefghijklmnopqrstuvwxyz"   # 第 0 号 . 表示词的开头和结尾
INDEX = {ch: i for i, ch in enumerate(ALPHABET)}


def examples(words):
    """每个词拆成「前 3 个字符 → 下一个字符」的样本:cat → (..., c) (..c, a) (.ca, t) (cat, .)。"""
    xs, ys = [], []
    for word in words:
        context = [0] * CONTEXT
        for ch in word + ".":
            xs.append(context)
            ys.append(INDEX[ch])
            context = context[1:] + [INDEX[ch]]
    return np.array(xs, np.int64), np.array(ys, np.uint32)   # 标签是 uint32,和 kernel 里的 uint 对上


def one_hot(contexts):
    """[n×3] 的字符编号 → [n×81] 的 float32 one-hot,第 k 个字符占第 27k 到 27k+26 列。只是在主机上装数据。"""
    out = np.zeros((len(contexts), CONTEXT * VOCAB), np.float32)
    out[np.arange(len(contexts))[:, None], contexts + VOCAB * np.arange(CONTEXT)] = 1
    return out


def mean_loss(model, xs, ys, batch=4096):
    """整个数据集上的平均交叉熵。前向在 GPU 上;每个 batch 的平均值按 batch 大小加权,最后一个 batch 不满。"""
    total = 0.0
    with no_grad():
        for s in range(0, len(xs), batch):
            loss = cross_entropy(model(Tensor.from_numpy(one_hot(xs[s:s + batch]))), Tensor.from_numpy(ys[s:s + batch]))
            total += loss.item() * len(ys[s:s + batch])
    return total / len(xs)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--hidden", type=int, default=512)
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--lr", type=float, default=1.0)
args = parser.parse_args()

# 1. 数据。按固定种子打乱,9:1 分开;同一个词的所有样本只落在一边。
with open("/usr/share/dict/words", encoding="utf-8") as f:
    dictionary = set(f.read().split())
words = sorted(w for w in dictionary if re.fullmatch("[a-z]{3,12}", w))
words = [words[i] for i in np.random.default_rng(0).permutation(len(words))]
cut = len(words) * 9 // 10
train_words, val_words = words[:cut], words[cut:]
(train_x, train_y), (val_x, val_y) = examples(train_words), examples(val_words)
print(f"词 {len(words)} 个(训练 {len(train_words)},验证 {len(val_words)});"
      f"样本:训练 {len(train_x)},验证 {len(val_x)}")

# 2. 参照。计数表:训练集里每种「前 3 个字符」后面各个字符出现几次,每格先放 1(加一平滑),归一化成概率。
counts = np.ones((VOCAB,) * (CONTEXT + 1))
np.add.at(counts, (*train_x.T, train_y), 1)
probs = counts / counts.sum(axis=-1, keepdims=True)
print(f"参照:均匀乱猜 {math.log(VOCAB):.4f};计数表(看前 3 个字符,加一平滑)验证 loss "
      f"{-np.log(probs[(*val_x.T, val_y)]).mean():.4f}")

# 3. 训练。和 MNIST 示例的循环一样:拷上 GPU → 前向 → 反向 → 更新 → item() 取回 loss。
model = MLP([CONTEXT * VOCAB, args.hidden, VOCAB], seed=0)   # nn.Sequential(Linear(81, h), ReLU(), Linear(h, 27))
opt = SGD(model.parameters(), lr=args.lr)
order_rng = np.random.default_rng(1)
print(f"MLP 81 → {args.hidden} → 27,batch {args.batch},lr {args.lr}(最后一个 epoch 用十分之一),epochs {args.epochs}")
for epoch in range(args.epochs):
    if args.epochs > 1 and epoch == args.epochs - 1:   # 最后一个 epoch 学习率降到十分之一,让参数在谷底附近别来回跳
        opt.lr = args.lr / 10
    order, losses, start = order_rng.permutation(len(train_x)), [], time.perf_counter()
    for s in range(0, len(order), args.batch):
        idx = order[s:s + args.batch]
        loss = cross_entropy(model(Tensor.from_numpy(one_hot(train_x[idx]))), Tensor.from_numpy(train_y[idx]))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    seconds = time.perf_counter() - start
    train_loss = math.fsum(losses) / len(losses)
    if not math.isfinite(train_loss):
        sys.exit(f"epoch {epoch + 1}:loss 是 {train_loss},训练发散或有 bug")
    print(f"epoch {epoch + 1}:训练 loss {train_loss:.4f}(本 epoch 各步的平均),验证 loss "
          f"{mean_loss(model, val_x, val_y):.4f},训练 {seconds:.1f} 秒({len(train_x) / seconds:.0f} 样本/秒)")

# 4. 造词:30 个词一起造,每一步是一个 30 行的 batch。GPU 前向出 logits,主机上 softmax、抽样。
sampler, contexts = np.random.default_rng(2), np.zeros((30, CONTEXT), np.int64)
made, done = [""] * 30, np.zeros(30, bool)
with no_grad():
    for _ in range(MAX_LEN + 1):
        logits = model(Tensor.from_numpy(one_hot(contexts))).numpy().astype(np.float64)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        nxt = np.array([sampler.choice(VOCAB, p=row) for row in p])
        for i in np.flatnonzero(~done):
            done[i] = nxt[i] == 0 or len(made[i]) == MAX_LEN
            made[i] += "" if done[i] else ALPHABET[nxt[i]]
        contexts = np.hstack([contexts[:, 1:], nxt[:, None]])
        if done.all():
            break
tags = {"训练集": set(train_words), "验证集(模型没见过的真词)": set(val_words), "词典里有,但被筛掉了": dictionary}
print("\n造出来的 30 个词:")
for word in made:
    tag = next((name for name, known in tags.items() if word in known), "新词")
    print(f"  {word:<{MAX_LEN}}  {tag}{f'(长度到了上限 {MAX_LEN})' if len(word) == MAX_LEN else ''}")

# 5. 第一层权重范数最大的 5 个隐藏单元。输入是三段 one-hot,单元 j 收到的 = 三段里各取一行相加(再加 bias),
#    所以每段分别取最大的一行,拼起来就是让它最兴奋的上下文;但这样拼出来的可能根本不会出现(比如 m.w),
#    所以另在训练集里真出现过的上下文中找最兴奋的 3 个。最后看它在第二层里最推高哪几个下一个字符。
W1, W2 = model.layers[0].weight.numpy(), model.layers[1].weight.numpy()   # [81 × h]、[h × 27],拿回主机看
seen = np.unique(train_x, axis=0)
print("\n第一层权重范数最大的 5 个隐藏单元(上下文里的 . 是词的开头):")
for j in np.argsort(-np.linalg.norm(W1, axis=0))[:5]:
    anywhere = "".join(ALPHABET[int(np.argmax(W1[k * VOCAB:(k + 1) * VOCAB, j]))] for k in range(CONTEXT))
    score = sum(W1[k * VOCAB + seen[:, k], j] for k in range(CONTEXT))
    real = " ".join("".join(ALPHABET[c] for c in seen[r]) for r in np.argsort(-score)[:3])
    pushes = " ".join(ALPHABET[int(c)] for c in np.argsort(-W2[j])[:3])
    print(f"  单元 {j:3d}:范数 {np.linalg.norm(W1[:, j]):.2f};不限制时最喜欢 {anywhere!r},"
          f"真出现过的上下文里最喜欢 {real};最推高的下一个字符 {pushes}")
