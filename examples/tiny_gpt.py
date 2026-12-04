"""在 Apple GPU 上训练一个字符级的小 GPT,再让它写一段字。

只有解码器的 transformer(GPT-2 的结构,缩小很多倍):上下文 64 个字符、宽度 128、4 个头、3 层、MLP 放大 4 倍、
pre-LN,batch 64,AdamW。前向、反向、参数更新全在 GPU 上,一路穿过四层,和 MNIST 示例一样;numpy 只在主机上
装数据、算参照、抽样。模型和新运算在 opencuda/layer4_transformer.py,kernel 在 attention.metal、
layernorm.metal、adamw.metal。

语料:--text 给的文件;不给就先找 data/tinyshakespeare.txt,没有就用本机的 zsh 手册(man zshall | col -b 的输出,
第一次运行时存成 data/zsh_manual.txt,之后直接读)。按字符编号,前 90% 训练、后 10% 验证,按连续的一段切,不打乱。

参照(主机上用 numpy 算):均匀乱猜;看前 1 个字符的计数表;看前 3 个字符的计数表(都加一平滑)。
最后 GPT 和三个参照在同一批验证字符上比:验证集切成首尾相接的 64 字符窗口,GPT 在窗口内看前面最多 64 个字符,
计数表看紧挨着的前 1 个或前 3 个字符。

训练完把权重存到 examples/out/tiny_gpt.npz(--save 换地方,每次训练都会覆盖它)。之后不用再训练,读回来接着写:
    python3 -I examples/tiny_gpt.py --load examples/out/tiny_gpt.npz --prompt "What is justice?"
模型按字符写字,只认训练语料里出现过的字符;它是接着往下写,不是回答问题。

运行:python3 -I examples/tiny_gpt.py [--steps 3000] [--lr 3e-3] [--text 路径] [--chars 500] [--temperature 0.8]
     [--matmul naive|mpp|half]
--matmul 选训练(和训练中评估)用的矩阵乘后端,生成一律用 naive。half(默认)是混合精度:矩阵乘的输入转成 half,
用 Metal 4 的 matmul2d 乘,按 float 累加,其余运算和参数仍是 float32(推断用上了 M5 的 Neural Accelerator,没有证实),
见 opencuda/layer4_half.py。naive、mpp 等阶梯上的后端全程 float32。half 和 mpp 要 Metal 4(macOS 26 以上);
更老的系统用 --matmul naive。
"""
import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # 让脚本找到 opencuda 包
from opencuda.layer4_autograd import Tensor, cross_entropy, no_grad   # import torch, torch.nn.functional as F
from opencuda.layer2_runtime import set_isolate_large   # 运行时怎么提交大 kernel 的开关,PyTorch 没有对应物
from opencuda.layer4_half import CHOICES, set_matmul   # 矩阵乘的后端;"half" 是混合精度,PyTorch 的对照见那个文件
from opencuda.layer4_transformer import GPT, AdamW, load_gpt, save_gpt   # 模型、torch.optim.AdamW、存取权重


def load_text(path):
    if path is not None:   # 给了 --text 就只用它,文件不在就报错,不悄悄换成别的语料
        with open(path, encoding="utf-8") as f:
            return path, f.read()
    path = os.path.join(ROOT, "data", "tinyshakespeare.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return path, f.read()
    path = os.path.join(ROOT, "data", "zsh_manual.txt")
    if not os.path.exists(path):   # 只生成一次:两个进程依次跑,不经过 shell
        print("没有 tinyshakespeare.txt,用本机的 zsh 手册:man zshall | col -b → data/zsh_manual.txt")
        page = subprocess.run(["man", "zshall"], capture_output=True, check=True).stdout
        text = subprocess.run(["col", "-b"], input=page, capture_output=True, check=True).stdout
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(text)
    with open(path, encoding="utf-8") as f:
        return path, f.read()


def ngram_loss(train, val, positions, order, vocab):
    """看前 order 个字符的计数表(加一平滑)在 val[positions] 上的平均 -log p:
    p(c | 前文) = (前文后面跟 c 的次数 + 1) / (前文出现的次数 + vocab)。前文没出现过就是均匀的 1/vocab。
    表很稀疏(vocab⁴ 有上亿格,出现过的只有几十万种),所以把「前文 + 下一个字符」编成一个整数,用 np.unique 数。"""
    def context(seq, pos):
        code = np.zeros(len(pos), np.int64)
        for k in range(order, 0, -1):
            code = code * vocab + seq[pos - k]
        return code

    def count(keys, table, counts):   # keys 在 table 里出现的次数,没有就是 0
        i = np.minimum(np.searchsorted(table, keys), len(table) - 1)
        return np.where(table[i] == keys, counts[i], 0)
    pos = np.arange(order, len(train))
    ctx = context(train, pos)
    pairs, ctxs = np.unique(ctx * vocab + train[pos], return_counts=True), np.unique(ctx, return_counts=True)
    vctx = context(val, positions)
    p = (count(vctx * vocab + val[positions], *pairs) + 1) / (count(vctx, *ctxs) + vocab)
    return float(-np.log(p).mean())


def windows(seq, starts, T):
    """每个起点取 T 个字符当输入、往后错一位的 T 个字符当答案。"""
    idx = starts[:, None] + np.arange(T)
    return seq[idx], seq[idx + 1].reshape(-1).astype(np.uint32)   # 标签是 uint32,和 kernel 里的 uint 对上


def mean_loss(model, seq, starts, T, batch):
    """这些窗口上每个字符的平均交叉熵。前向在 GPU 上,不记计算图。"""
    total = 0.0
    with no_grad():
        for i in range(0, len(starts), batch):
            x, y = windows(seq, starts[i:i + batch], T)
            labels = Tensor.from_numpy(y)   # 先传标签,理由见训练循环
            total += cross_entropy(model(x), labels).item() * len(y)
    return total / (len(starts) * T)


def opening(chars):
    """生成从哪段文字接着写:--prompt,不给就是一个换行。有字符表之外的字符就报错;训练之前就查,免得白训练。"""
    prompt = args.prompt or ("\n" if "\n" in chars else chars[0])
    unknown = sorted(set(prompt) - set(chars))
    if unknown:
        sys.exit(f"--prompt 里的 {unknown} 模型不认识:它只认训练语料里出现过的 {len(chars)} 个字符")
    return prompt


def generate(model, chars, prompt):
    """接着 prompt 写 args.chars 个字符。每次把最后最多 context 个字符送进模型,GPU 前向出 logits,
    拿回主机按温度做 softmax、抽一个字符。
    PyTorch:logits = model(idx)[:, -1, :] / temperature;idx_next = torch.multinomial(F.softmax(logits, -1), 1)
    生成一律用 naive 后端(全程 float32),不看 --matmul:一次只算一条序列,时间花在发射次数上,half 多出的转换反而慢
    (2000 个字符 6.7 秒对 4.5 秒)。所以读回权重生成的文字,和训练完直接生成的逐字节相同。"""
    set_matmul("naive")
    sampler, ids = np.random.default_rng(args.seed), [chars.index(c) for c in prompt]
    with no_grad():
        for _ in range(args.chars):
            logits = model(np.array([ids[-model.context:]])).numpy()[-1].astype(np.float64) / args.temperature
            p = np.exp(logits - logits.max())
            ids.append(int(sampler.choice(len(chars), p=p / p.sum())))
    return "".join(chars[i] for i in ids[len(prompt):])


def lr_at(step):
    if step <= 100:
        return args.lr * step / 100
    progress = (step - 100) / max(1, args.steps - 100)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--text", default=None, help="语料,UTF-8 文本文件")
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--lr", type=float, default=3e-3, help="学习率的峰值")
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--context", type=int, default=64)
parser.add_argument("--width", type=int, default=128)
parser.add_argument("--heads", type=int, default=4)
parser.add_argument("--layers", type=int, default=3)
parser.add_argument("--eval-every", type=int, default=500)
parser.add_argument("--chars", type=int, default=500, help="最后生成多少个字符")
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--seed", type=int, default=3, help="生成时抽样用的随机数种子;换一个就写出另一段")
parser.add_argument("--prompt", default=None, help="生成从这段文字接着写;不给就从一个换行开始")
parser.add_argument("--save", default=os.path.join(ROOT, "examples", "out", "tiny_gpt.npz"),
                    help="训练完把权重存到这个文件;给空字符串就不存")
parser.add_argument("--load", default=None, help="不训练,读这个文件里的权重直接生成(训练用的参数这时都不起作用)")
parser.add_argument("--matmul", default="half", choices=CHOICES,
                    help="训练用的矩阵乘后端:half(默认)是混合精度,见 opencuda/layer4_half.py;naive、mpp 等全程 float32。"
                         "half 和 mpp 要 macOS 26 以上,更老的系统用 naive")


def train_gpt():
    """读语料、算参照、训练,返回 (model, chars, prompt)。"""
    T, B = args.context, args.batch

    # 1. 数据。字符表取整份语料里出现过的字符;编号在主机上做。
    path, text = load_text(args.text)
    chars = sorted(set(text))
    V = len(chars)
    code = {c: i for i, c in enumerate(chars)}
    prompt = opening(chars)
    data = np.array([code[c] for c in text], np.int64)
    cut = len(data) * 9 // 10
    train, val = data[:cut], data[cut:]
    print(f"语料 {os.path.relpath(path, ROOT)}:{len(text):,} 个字符,字符表 {V} 个;训练 {len(train):,},验证 {len(val):,}")

    # 2. 参照。验证集切成首尾相接的窗口,第一个窗口从第 2 个字符起,所以每个要猜的字符前面都至少有 3 个字符。
    val_starts = np.arange(2, len(val) - T, T)
    positions = np.arange(3, 3 + len(val_starts) * T)   # 这些窗口要猜的全部字符,连续的一段
    print(f"参照(验证集上 {len(positions):,} 个字符的平均 loss,单位 nat):均匀乱猜 {math.log(V):.4f};"
          f"看前 1 个字符 {ngram_loss(train, val, positions, 1, V):.4f};"
          f"看前 3 个字符 {ngram_loss(train, val, positions, 3, V):.4f}")

    # 3. 模型和优化器。PyTorch:model = GPT(...).to("cuda");opt = torch.optim.AdamW(model.parameters(), lr=...)
    model = GPT(V, T, width=args.width, heads=args.heads, layers=args.layers, seed=0)
    opt = AdamW(model.parameters(), lr=args.lr)
    n_params = sum(p.size for p in model.parameters())
    print(f"GPT:上下文 {T},宽度 {args.width},{args.heads} 个头,{args.layers} 层,MLP {4 * args.width},参数 {n_params:,} 个;"
          f"batch {B},AdamW(lr 峰值 {args.lr},前 100 步线性升温,之后余弦降到十分之一,weight_decay 0.01),{args.steps} 步"
          f";矩阵乘用 {args.matmul}")

    # 4. 训练。每一步:随机取 B 个窗口、标签拷上 GPU → 前向 → 反向 → AdamW → item() 取回 loss。
    #    标签在前向之前上传:from_numpy 是同步点(和 cudaMemcpy 一样先等之前的 kernel),放在前向和反向之间会白等前向跑完。
    #    评估用固定的几批窗口,每次一样,前后好比。
    rng = np.random.default_rng(1)
    eval_train = np.random.default_rng(2).integers(0, len(train) - T, 8 * B)
    eval_val = val_starts[:8 * B]
    losses, train_seconds = [], 0.0
    for step in range(1, args.steps + 1):
        tick = time.perf_counter()
        opt.lr = lr_at(step)
        x, y = windows(train, rng.integers(0, len(train) - T, B), T)
        labels = Tensor.from_numpy(y)                          # PyTorch:y = y.to("cuda")
        loss = cross_entropy(model(x), labels)                 # PyTorch:F.cross_entropy(model(x).view(-1, V), y.view(-1))
        loss.backward()                                        # PyTorch:opt.zero_grad(); loss.backward()
        opt.step()
        losses.append(loss.item())                             # 同步点:等这一步的 kernel 全跑完
        train_seconds += time.perf_counter() - tick
        if not math.isfinite(losses[-1]):
            sys.exit(f"第 {step} 步 loss 是 {losses[-1]},训练发散或有 bug")
        if step % args.eval_every == 0 or step == args.steps:
            print(f"第 {step:5d} 步:最近 {args.eval_every} 步训练 loss 平均 {np.mean(losses[-args.eval_every:]):.4f};"
                  f"固定的 {len(eval_train) * T:,} 个字符上 训练 {mean_loss(model, train, eval_train, T, B):.4f},"
                  f"验证 {mean_loss(model, val, eval_val, T, B):.4f};lr {opt.lr:.2e};已用 {time.perf_counter() - start:.0f} 秒")
    print(f"训练 {args.steps} 步用了 {train_seconds:.1f} 秒(不含评估):每秒 {args.steps / train_seconds:.1f} 步,"
          f"{args.steps * B * T / train_seconds:,.0f} 个字符")
    print(f"整个验证集({len(positions):,} 个字符,和参照同一批):GPT {mean_loss(model, val, val_starts, T, B):.4f}")
    return model, chars, prompt


args = parser.parse_args()
set_matmul(args.matmul)
set_isolate_large(True)   # 大 kernel 单独占一个 command buffer:这个模型的中、大配置训练快 4% 左右(依据见 layer2_runtime 的模块说明)
start = time.perf_counter()
if args.load:   # 不训练:读回上次存下的形状、字符表和权重
    model, chars = load_gpt(args.load)
    prompt = opening(chars)
    print(f"读入 {args.load}:上下文 {model.context},宽度 {model.config[2]},{model.config[3]} 个头,{model.config[4]} 层,"
          f"参数 {sum(p.size for p in model.parameters()):,} 个,字符表 {len(chars)} 个。不训练,直接生成。")
else:
    model, chars, prompt = train_gpt()
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        save_gpt(model, chars, args.save)
        where = os.path.relpath(args.save)
        print(f"权重存到 {where}({os.path.getsize(args.save) / 1e6:.1f} MB)。之后不用再训练:"
              f"python3 -I examples/tiny_gpt.py --load {where} --prompt \"...\"")

# 5. 生成。给了 --prompt 就连它一起印出来,后面是模型接着写的。
how, shown = ("接着 --prompt 写", prompt) if args.prompt else ("从一个换行开始", "")
print(f"\n生成 {args.chars} 个字符({how},温度 {args.temperature}):\n" + shown + generate(model, chars, prompt))
print(f"\n总用时 {time.perf_counter() - start:.0f} 秒")
