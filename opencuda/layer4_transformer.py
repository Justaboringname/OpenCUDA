"""第 4 层:字符级 GPT 的运算、模块和优化器,对应 PyTorch 里的同名东西。只调第 3 层和 layer4_autograd。

新运算照 layer4_autograd 的写法:在 GPU 上算出结果,用 _result 记下输入和反向闭包。反向闭包只捕获输入
和前向顺手留下的 buffer(softmax 的输出、LayerNorm 每行的均值和 rstd),不捕获结果 Tensor 本身,
所以没有引用环,backward() 一走完中间结果就回收。

GPT 里的 Linear 都经 linear(layer, x, relu, residual) 调:残差的加法、MLP 的 relu 并进各自的 Linear,
混合精度("half")时合成一次 launch(见 linear),别的后端就是 layer(x)、add、relu 分开做,和以前逐位相同。
LayerNorm、位置嵌入的反向闭包在混合精度时把求和交给 layer4_half(逐位相同,读写少一些),并且认 backward() 给的两个提示
(除回缩放的那一乘、汇合处已有的梯度,见 layer4_half.with_hints);别的后端照旧。
混合精度时(第 5 版)Block 的整段注意力合成一个运算(fused_attention,做法在 layer4_half.attention),LayerNorm 的结果接着喂给
矩阵乘时顺手写 half 副本(layer_norm 的 half_copy);两样都和不合并时逐位相同,layer4_half 里各有开关。
第 7 版起 MLP 也合成一个运算(fused_mlp,做法在 layer4_half.mlp),注意力节点和 MLP 节点里几块中间量只存 half:这几样**不和不合并时
逐位相同**(舍入成 half 的位置多了三处,差在哪、怎么验证的见 layer4_half 的模块说明「只存 half 的中间量」),四个开关全关时逐位相同。

和 PyTorch 不同的地方:
* 词嵌入不是查表,而是 one-hot 乘嵌入表(见 GPT.__call__)。
* 激活一律留成二维 [B·T × C],批大小 B 由调用方告诉需要它的运算;注意力内部才是三维 (B·H, T, D)。
* AdamW 的 step() 用完梯度把 .grad 设成 None,和 layer4_nn.SGD 一样;一次 launch 更新最多 7 个参数(FUSE_ADAMW,
  像 PyTorch 的 fused=True,和每个参数一次逐位相同)。
"""
import math

import numpy as np

from . import layer3_blas as blas
from . import layer3_transformer as lt
from . import layer4_half as half
from .layer4_autograd import Tensor, _floats, _records, _result
from .layer4_nn import Linear


# ---------------------------------------------------------------- 运算

def add(a, b):
    """a + b,形状相同,对应 PyTorch 的 a + b。残差连接 x = x + f(x) 用它:x 被用了两次,
    两条路传回的梯度由 backward() 相加(layer4_autograd 本来就支持)。反向:两边都原样收到 grad。"""
    _floats(a, b)
    if a.shape != b.shape:
        raise ValueError(f"add 的两个形状要相同:{a.shape} 和 {b.shape}")

    def backward(grad):
        return (grad if a.requires_grad else None, grad if b.requires_grad else None)
    return _result(blas.add(a.buf, b.buf, a.size), a.shape, (a, b), backward)


def linear(layer, x, relu=False, residual=None, half_copy=False):
    """一个 Linear 层,可选地再加残差、过 relu:relu(layer(x) + residual)。不给 residual 就不加,relu=False 就不过。
    PyTorch:F.relu(layer(x) + residual) 这样分步写。

    layer4_half.set_matmul("half") 时(且 layer4_half.FUSE_EPILOGUE 开着)整个合成一次 launch:矩阵乘的结果在寄存器里加
    bias、加残差、过 relu 才写出,激活只写一遍(见 layer4_half.linear 和 half.metal 的 epilogue 一节)。half_copy=True
    表示结果接下来要喂给另一个矩阵乘(MLP 里 relu 之后的那个 Linear):融合时同一个 kernel 顺手写出 half 副本,下一个矩阵乘
    和反向都直接用它,省掉单独转一遍;结果不进计算图(no_grad() 里)时不写,照「no_grad 的结果不缓存 half 副本」的规矩。
    其余后端分开做 layer(x)、add、relu,和以前的写法逐位相同;融合和不融合的数值也逐位相同。
    残差那一路的梯度原样传回 residual,和 add 一样。"""
    if not half.fuses_linear():
        y = layer(x)
        if residual is not None:
            y = add(residual, y)
        return y.relu() if relu else y
    W, b = layer.weight, layer.bias
    _floats(x, W, b, *(() if residual is None else (residual,)))
    (M, K), (K2, N) = x.shape, W.shape
    if K != K2 or b.shape != (N,) or (residual is not None and residual.shape != (M, N)):
        raise ValueError(f"linear 形状对不上:x {x.shape}、W {W.shape}、b {b.shape}、"
                         f"residual {None if residual is None else residual.shape}")
    parents = ((residual,) if residual is not None else ()) + (x, W, b)   # 残差排第一个,和 add(x, f(x)) 的顺序一样
    out, out16, backward = half.linear(x, W, b, M, N, K, relu, residual, half_out=half_copy and _records(parents))
    t = _result(out, (M, N), parents, backward)
    if out16 is not None:
        t._half = (t.buf, out16)   # 和 layer4_half._half 缓存的格式一样
    return t


def add_position(x, table, batch):
    """位置嵌入:x[B·T × C] 的每个序列加同一份 table[:T]。PyTorch:x + pos_emb(torch.arange(T))。
    把 x 看成 B 行、每行 T·C 个数,这就是 add_bias:table 的前 T·C 个数当 bias 广播到每一行,
    反向是按列求和。只在 T 等于 table 的行数时能求 table 的梯度(训练时总是这样;生成时 T 较短,不求梯度)。"""
    _floats(x, table)
    rows, width = x.shape
    T = rows // batch
    if rows != batch * T or table.shape[1] != width or T > table.shape[0]:
        raise ValueError(f"x {x.shape}、batch {batch} 和位置表 {table.shape} 对不上")

    def backward(grad, unscale_for=None, pending=None):
        if not half.half_backward():
            return (grad if x.requires_grad else None,
                    blas.column_sum(grad, batch, T * width) if table.requires_grad else None)
        # 混合精度:求和交给 layer4_half.column_sum,unscale_for 的那一乘并进它的最后一轮(两个提示见 layer4_half.with_hints)
        fx, ft = unscale_for or (None, None)
        dx = half.unscaled(grad, x.size, fx) if x.requires_grad else None
        dtable = half.column_sum(grad, batch, T * width, ft) if table.requires_grad else None
        return half.plus_pending(pending, 0, dx, x.size), half.plus_pending(pending, 1, dtable, table.size)
    half.with_hints(backward)
    out = _result(blas.add_bias(x.buf, table.buf, batch, T * width), x.shape, (x, table), backward)
    if out.requires_grad and table.requires_grad and T != table.shape[0]:
        raise ValueError(f"序列长 {T} 比位置表短({table.shape[0]} 行),这时求不了位置表的梯度,请在 no_grad() 里用")
    return out


def layer_norm(x, gamma, beta, half_copy=False):
    """x[rows × C] 每行标准化,再乘 gamma[C]、加 beta[C],对应 F.layer_norm(x, (C,), gamma, beta)(eps = 1e-5)。
    half_copy=True 表示结果接下来要喂给矩阵乘(GPT 里 ln1 → q、k、v,ln2 → fc,ln_f → head):混合精度时(layer4_half 的
    LN_HALF_COPY 开着)同一个 kernel 顺手写出 half 副本挂在结果的 _half 上,矩阵乘直接用它,省掉单独转一遍;和 linear 的
    half_copy 同一套规矩,结果不进计算图(no_grad() 里)时不写不挂。数值和不写时逐位相同。"""
    _floats(x, gamma, beta)
    rows, cols = x.shape
    y16 = None
    if half_copy and half.writes_ln_half() and _records((x, gamma, beta)):
        y, mean, rstd, y16 = half.layer_norm(x.buf, gamma.buf, beta.buf, rows, cols)
    else:
        y, mean, rstd = lt.layer_norm(x.buf, gamma.buf, beta.buf, rows, cols)

    def backward(grad, unscale_for=None, pending=None):
        if half.half_backward():   # 混合精度:见 layer4_half.layer_norm_backward(逐位相同,少搬字节,并进 1/S 和汇合处的加法)
            dx, dgamma, dbeta = half.layer_norm_backward(x.buf, gamma.buf, mean, rstd, grad, rows, cols, unscale_for, pending)
        else:
            dx, dgamma, dbeta = lt.layer_norm_backward(x.buf, gamma.buf, mean, rstd, grad, rows, cols)
        return tuple(d if t.requires_grad else None for d, t in zip((dx, dgamma, dbeta), (x, gamma, beta)))
    half.with_hints(backward)
    out = _result(y, x.shape, (x, gamma, beta), backward)
    if y16 is not None:
        out._half = (out.buf, y16)   # 和 layer4_half._half 缓存的格式一样
    return out


def _permute0213(x, dims, shape):
    """x 按 dims = (n0, n1, n2, n3) 看,交换中间两维,结果记成 shape。反向就是把梯度换回去。"""
    n0, n1, n2, n3 = dims

    def backward(grad):
        return (lt.permute0213(grad, n0, n2, n1, n3),)
    return _result(lt.permute0213(x.buf, n0, n1, n2, n3), shape, (x,), backward)


def split_heads(x, batch, heads):
    """拆头:[B·T × H·D] → (B·H, T, D),每个头一组。PyTorch:x.view(B, T, H, D).transpose(1, 2)。"""
    _floats(x)
    rows, width = x.shape
    T, D = rows // batch, width // heads
    if rows != batch * T or width != heads * D:
        raise ValueError(f"{x.shape} 拆不成 batch {batch}、{heads} 个头")
    return _permute0213(x, (batch, T, heads, D), (batch * heads, T, D))


def merge_heads(x, batch):
    """并头,split_heads 的逆:(B·H, T, D) → [B·T × H·D]。PyTorch:y.transpose(1, 2).contiguous().view(B, T, C)。"""
    _floats(x)
    groups, T, D = x.shape
    heads = groups // batch
    if groups != batch * heads:   # 不查的话,多出来的那几组会被悄悄丢掉
        raise ValueError(f"{x.shape} 的组数不是 batch {batch} 的整数倍")
    return _permute0213(x, (batch, heads, T, D), (batch * T, heads * D))


def bmm(a, b, transpose_b=False):
    """a (n, M, K) 和 b (n, K, N) 逐组相乘,得 (n, M, N),对应 torch.bmm(a, b)。transpose_b 时 b 是
    (n, N, K),算 a·bᵀ,对应 torch.bmm(a, b.transpose(1, 2))。
    反向:C = A·B 时 dA = dC·Bᵀ、dB = Aᵀ·dC;C = A·Bᵀ 时 dA = dC·B、dB = dCᵀ·A。转置都只是换步长。
    layer4_half.set_matmul("half") 时前向、反向都交给 layer4_half.bmm(混合精度),其余后端都用这里的 float32 kernel。"""
    _floats(a, b)
    (n, M, K), (n2, P, Q) = a.shape, b.shape
    N, K2 = (P, Q) if transpose_b else (Q, P)
    if n != n2 or K != K2:
        raise ValueError(f"bmm 形状对不上:{a.shape} 和 {b.shape}(transpose_b={transpose_b})")
    if half.matmul_backend() == "half":
        out, backward = half.bmm(a, b, n, M, N, K, transpose_b)
        return _result(out, (n, M, N), (a, b), backward)

    def backward(grad):
        if transpose_b:
            da = lt.bmm(grad, b.buf, n, M, K, N) if a.requires_grad else None
            db = lt.bmm(grad, a.buf, n, N, K, M, trans_a=True) if b.requires_grad else None
        else:
            da = lt.bmm(grad, b.buf, n, M, K, N, trans_b=True) if a.requires_grad else None
            db = lt.bmm(a.buf, grad, n, K, N, M, trans_a=True) if b.requires_grad else None
        return da, db
    return _result(lt.bmm(a.buf, b.buf, n, M, N, K, trans_b=transpose_b), (n, M, N), (a, b), backward)


def causal_softmax(x, scale):
    """x (n, T, T) 每行 softmax(scale·x),第 i 行只看前 i + 1 个,其余是 0。PyTorch:
    (x * scale).masked_fill(mask, float("-inf")).softmax(-1),mask 是对角线以上为 True 的 T×T 矩阵。
    反向要用前向的输出 y:闭包捕获的是 y 这块 buffer,不是结果 Tensor,所以不成环。"""
    _floats(x)
    n, T, T2 = x.shape
    if T != T2:
        raise ValueError(f"causal_softmax 要 (n, T, T),收到 {x.shape}")
    y = lt.causal_softmax(x.buf, n * T, T, scale)

    def backward(grad):
        return (lt.causal_softmax_backward(y, grad, n * T, T, scale),)
    return _result(y, x.shape, (x,), backward)


def fused_attention(h, batch, heads, layers, residual=None):
    """混合精度时整段多头因果自注意力合成计算图里的一个运算(layer4_half 的 FUSE_ATTENTION):layers 是 (query, key, value, proj)
    四个 Linear,结果是 residual + proj(注意力(q, k, v)),和 Block.attention 不合并时那一串运算(三个 linear、split_heads、bmm、
    causal_softmax、bmm、merge_heads、带残差的 linear)算的是同样的数,前向、反向都逐位相同。中间量不建 Tensor,也不拆头、
    并头:矩阵乘直接在 [B·T × C] 的排布上按头取子矩阵,只写下一步要的那一份(float 或 half)。做法见 layer4_half.attention。
    PyTorch 的对照见 Block.attention(这里只是把同一串运算合成了一个节点)。"""
    params = tuple(p for layer in layers for p in (layer.weight, layer.bias))
    _floats(h, *params, *(() if residual is None else (residual,)))
    rows, width = h.shape
    T, D = rows // batch, width // heads
    if rows != batch * T or width != heads * D:
        raise ValueError(f"{h.shape} 拆不成 batch {batch}、{heads} 个头")
    for W, b in zip(params[::2], params[1::2]):
        if W.shape != (width, width) or b.shape != (width,):
            raise ValueError(f"注意力的 Linear 要是 {width} → {width},收到 W {W.shape}、b {b.shape}")
    if residual is not None and residual.shape != h.shape:
        raise ValueError(f"residual {residual.shape} 和 h {h.shape} 形状不同")
    parents = []   # 去重:同一个 Tensor 当了几个角色(比如 residual 就是 h)只算一个输入,见 layer4_half.attention
    for t in ((residual,) if residual is not None else ()) + (h,) + params:
        if all(t is not p for p in parents):
            parents.append(t)
    parents = tuple(parents)
    out, backward = half.attention(h, residual, params, batch, heads, parents, _records(parents))
    return _result(out, (rows, width), parents, backward)


def fused_mlp(h, layers, residual=None):
    """混合精度时 MLP 合成计算图里的一个运算(layer4_half 的 FUSE_MLP,第 7 版):layers 是 (fc, out) 两个 Linear,结果是
    residual + out(relu(fc(h))),和 Block 不合并时那两个融合的 linear(fc 带 relu、写 half 副本,out 带残差)算的是同样的前向。
    fc 的输出只写 half(不建 Tensor),反向的 relu 掩码读这份 half;和不合并时差在哪(掩码按 half(y) > 0、HALF_DC 时 fc 的 bias
    梯度由舍入成 half 的梯度求和)见 layer4_half.mlp。PyTorch 的对照见 Block(这里只是把同一串运算合成了一个节点)。"""
    params = tuple(p for layer in layers for p in (layer.weight, layer.bias))
    _floats(h, *params, *(() if residual is None else (residual,)))
    W1, b1, W2, b2 = params
    (rows, width), hidden = h.shape, W1.shape[1]
    if W1.shape != (width, hidden) or b1.shape != (hidden,) or W2.shape != (hidden, width) or b2.shape != (width,):
        raise ValueError(f"MLP 的两个 Linear 要是 {width} → H → {width},收到 W1 {W1.shape}、b1 {b1.shape}、"
                         f"W2 {W2.shape}、b2 {b2.shape}")
    if residual is not None and residual.shape != h.shape:
        raise ValueError(f"residual {residual.shape} 和 h {h.shape} 形状不同")
    parents = []   # 去重:同一个 Tensor 当了几个角色(比如 residual 就是 h)只算一个输入,见 layer4_half.mlp
    for t in ((residual,) if residual is not None else ()) + (h,) + params:
        if all(t is not p for p in parents):
            parents.append(t)
    parents = tuple(parents)
    out, backward = half.mlp(h, residual, params, parents, _records(parents))
    return _result(out, (rows, width), parents, backward)


def one_hot(indices, classes):
    """整数编号 → [n × classes] 的 float32 one-hot,在主机上做好拷上 GPU(装数据,和 from_numpy 一样是同步点)。
    PyTorch 里是 F.one_hot(idx, classes).float(),在 GPU 上做。"""
    indices = np.asarray(indices).reshape(-1)
    if indices.min() < 0 or indices.max() >= classes:   # 负数会被 numpy 当成从后往前数,悄悄取错列
        raise ValueError(f"编号要在 [0, {classes}) 里,收到 {indices.min()} 到 {indices.max()}")
    out = np.zeros((len(indices), classes), np.float32)
    out[np.arange(len(indices)), indices] = 1.0
    return Tensor.from_numpy(out)


# ---------------------------------------------------------------- 模块

class LayerNorm:
    """对应 nn.LayerNorm(width):gamma 初始为 1,beta 初始为 0。"""

    def __init__(self, width):
        self.gamma = Tensor.from_numpy(np.ones(width, np.float32), requires_grad=True)
        self.beta = Tensor.from_numpy(np.zeros(width, np.float32), requires_grad=True)

    def __call__(self, x, half_copy=False):
        return layer_norm(x, self.gamma, self.beta, half_copy)

    def parameters(self):
        return [self.gamma, self.beta]


class Block:
    """一个 transformer 块,pre-LN(先 LayerNorm 再进子层,GPT-2 的做法):
        x = x + 注意力(LN1(x));x = x + MLP(LN2(x)),MLP 是 Linear(C, 4C) → ReLU → Linear(4C, C)。
    PyTorch 没有叫 GPT 块的类;最接近的是 nn.TransformerEncoderLayer(C, H, 4C, dropout=0, norm_first=True),
    前向时传因果掩码。它的 q、k、v 合用一个形状 [3C, C] 的 in_proj_weight,这里是三个 Linear。"""

    def __init__(self, width, heads, rng):
        self.heads = heads
        self.ln1, self.ln2 = LayerNorm(width), LayerNorm(width)
        self.query, self.key, self.value, self.proj = (Linear(width, width, rng) for _ in range(4))
        self.fc, self.out = Linear(width, 4 * width, rng), Linear(4 * width, width, rng)

    def attention(self, h, batch, residual=None):
        """多头因果自注意力。PyTorch 一句 F.scaled_dot_product_attention(q, k, v, is_causal=True) 的事,这里拆开写。
        最后的输出投影顺手加上 residual(给了的话),即残差连接 x + 注意力(LN1(x)) 的那个加法。
        混合精度时(layer4_half.fuses_attention())整段合成一个运算(fused_attention),数值逐位相同。"""
        if half.fuses_attention():
            return fused_attention(h, batch, self.heads, (self.query, self.key, self.value, self.proj), residual)
        q, k, v = (split_heads(linear(f, h), batch, self.heads) for f in (self.query, self.key, self.value))
        scores = bmm(q, k, transpose_b=True)                       # (B·H, T, T)
        weights = causal_softmax(scores, 1.0 / math.sqrt(q.shape[2]))
        return linear(self.proj, merge_heads(bmm(weights, v), batch), residual=residual)   # (B·H, T, D) → [B·T × C]

    def __call__(self, x, batch):
        """x = x + 注意力(LN1(x)),x = x + MLP(LN2(x))。两个残差的加法都并进各自最后那个 Linear(见 linear):
        half 模式下和矩阵乘、bias 一起一次 launch 做完;fc 的 relu 同理,它的结果只喂给 out,所以顺手写 half 副本。
        两个 LayerNorm 的结果都只喂给矩阵乘,同样顺手写 half 副本(见 layer_norm)。
        混合精度时(第 7 版,layer4_half.fuses_mlp())整个 MLP 合成一个运算(fused_mlp):fc 的输出只写 half,数值上和不合并时差在
        relu 的掩码按 half(y) > 0 判断、fc 的 bias 梯度由舍入成 half 的梯度求和(见 layer4_half.mlp)。"""
        x = self.attention(self.ln1(x, half_copy=True), batch, residual=x)
        if half.fuses_mlp():
            return fused_mlp(self.ln2(x, half_copy=True), (self.fc, self.out), residual=x)
        return linear(self.out, linear(self.fc, self.ln2(x, half_copy=True), relu=True, half_copy=True), residual=x)

    def parameters(self):
        mods = (self.ln1, self.query, self.key, self.value, self.proj, self.ln2, self.fc, self.out)
        return [p for m in mods for p in m.parameters()]


class GPT:
    """只有解码器的字符级 transformer:嵌入 → layers 个 Block → LayerNorm → Linear 出每个字符的 logits。

    初始化都用 PyTorch 的默认:Linear 是 U(-1/√in, 1/√in),嵌入表 N(0, 1)(nn.Embedding 的默认),
    LayerNorm 的 gamma 为 1、beta 为 0。没有 dropout,输出层不和词嵌入共享权重。
    PyTorch 本身没有 GPT 类,这里的结构照 GPT-2 / nanoGPT,激活用 ReLU(GPT-2 用 GELU)。
    """

    def __init__(self, vocab, context, width=128, heads=4, layers=3, seed=0):
        rng = np.random.default_rng(seed)
        self.vocab, self.context = vocab, context
        self.config = (vocab, context, width, heads, layers)   # save_gpt 存它,load_gpt 照它重建
        self.token_table = Tensor.from_numpy(rng.standard_normal((vocab, width)).astype(np.float32), requires_grad=True)
        self.position_table = Tensor.from_numpy(rng.standard_normal((context, width)).astype(np.float32),
                                                requires_grad=True)
        self.blocks = [Block(width, heads, rng) for _ in range(layers)]
        self.ln_f = LayerNorm(width)
        self.head = Linear(width, vocab, rng)

    def __call__(self, idx):
        """idx 是主机上 [B × T] 的整数数组(T ≤ context),返回 [B·T × vocab] 的 logits,第 b·T + t 行是
        第 b 个序列看完前 t + 1 个字符后,对下一个字符的打分。

        词嵌入:PyTorch 的 nn.Embedding 是查表(gather,第 i 行取 table[idx[i]]),反向是 scatter-add:
        把每个位置的梯度加回 table 的第 idx[i] 行。同一个字符出现多次,就有多个线程往同一行加,GPU 上
        要用原子加或先排序再分段求和,否则是数据竞争。这里换成 one_hot(idx) @ table:前向取出的一样是
        那几行,反向是普通矩阵乘 one_hotᵀ @ grad,不需要新 kernel,也没有竞争;代价是多做了
        vocab 倍的乘法(大多乘的是 0)。
        """
        batch = len(idx)
        x = one_hot(idx, self.vocab) @ self.token_table             # [B·T × C]
        x = add_position(x, self.position_table, batch)
        for block in self.blocks:
            x = block(x, batch)
        return linear(self.head, self.ln_f(x, half_copy=True))

    def parameters(self):
        return ([self.token_table, self.position_table] + [p for b in self.blocks for p in b.parameters()]
                + self.ln_f.parameters() + self.head.parameters())


# ---------------------------------------------------------------- 存取权重

def save_gpt(model, chars, path):
    """把模型的形状、字符表 chars(第 i 个字符的编号是 i)和全部参数存进一个 .npz 文件。参数先从 GPU 拷回主机
    (同步点),文件在主机上用 numpy 写。PyTorch:torch.save(model.state_dict(), path);state_dict 里只有参数,
    模型的形状和字符表要另外存。优化器的状态(AdamW 的 m、v)不存,所以读回来能生成、能接着训练,但优化器从头起步。"""
    if len(chars) != model.vocab:
        raise ValueError(f"字符表有 {len(chars)} 个字符,模型的 vocab 是 {model.vocab}")
    arrays = {f"p{i}": p.numpy() for i, p in enumerate(model.parameters())}
    with open(path, "wb") as f:   # 传文件对象:传路径的话 numpy 会自己在后面补 .npz
        np.savez(f, config=np.array(model.config, np.int64), chars=np.array([ord(c) for c in chars], np.uint32), **arrays)


def load_gpt(path):
    """save_gpt 的逆:照文件里的形状建一个 GPT,把每个参数换成文件里的值,返回 (model, chars)。
    PyTorch:model.load_state_dict(torch.load(path))。文件和模型对不上(缺参数、形状或类型不同)就报错。"""
    with np.load(path, allow_pickle=False) as f:
        model = GPT(*(int(n) for n in f["config"]))
        chars, params = [chr(c) for c in f["chars"]], model.parameters()
        if len(chars) != model.vocab or sorted(f.files) != sorted(["config", "chars"] + [f"p{i}" for i in range(len(params))]):
            raise ValueError(f"{path} 不是这个形状的 GPT 存下的:{len(chars)} 个字符,数组 {sorted(f.files)}")
        for i, p in enumerate(params):
            array = f[f"p{i}"]
            if array.shape != p.shape or array.dtype != np.float32:
                raise ValueError(f"{path} 的第 {i} 个参数是 {array.dtype} {array.shape},模型要 float32 {p.shape}")
            p.buf = blas.upload(array)   # 参数是叶子,没有别处握着旧 buffer,换掉它旧的就回收
    return model, chars


# ---------------------------------------------------------------- 优化器

FUSE_ADAMW = True   # AdamW.step() 几个参数一次 launch(adamw_multi,第 6 版);False 回到每个参数一次 adamw。逐位相同,每次 step 时读


class AdamW:
    """对应 torch.optim.AdamW(params, lr, betas, eps, weight_decay),默认值也一样;传进来的参数全都做
    权重衰减(PyTorch 传一个参数列表时也是这样)。公式见 adamw.metal,m、v 两块状态在 GPU 上,和参数一样大,从 0 起步。
    FUSE_ADAMW 开着(默认)时一次 launch 更新最多 7 个参数(adamw_multi.metal,像 PyTorch 的 fused=True),关掉就是每个参数
    一个 adamw kernel;两种做法每个元素的算式一样,逐位相同。小 GPT 最小的配置一步 54 个参数,54 次 launch 变 8 次。

    每个参数各记自己更新了几步,和 PyTorch 的 state["step"] 一样:这一步没拿到梯度的参数不更新,也不加步数。
    step() 用完梯度把 .grad 设成 None(见 layer4_nn.SGD)。改 self.lr 就能调学习率。
    同一个 Tensor 在 params 里出现两次时,和以前一样只按第一次出现的那份状态更新一次(更新完 .grad 就是 None 了)。
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr, (self.beta1, self.beta2), self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.state = [(blas.full(p.size, 0.0), blas.full(p.size, 0.0)) for p in self.params]
        self.steps = [0] * len(self.params)

    def step(self):
        if not FUSE_ADAMW:
            for i, (p, (m, v)) in enumerate(zip(self.params, self.state)):
                if p.grad is None:
                    continue
                self.steps[i] += 1
                t = self.steps[i]
                lt.adamw_step(p.buf, p.grad.buf, m, v, p.size, self.lr, self.beta1, self.beta2, self.eps,
                              self.weight_decay, 1.0 - self.beta1 ** t, 1.0 - self.beta2 ** t)
                p.grad = None
            return
        group, written, read = [], set(), set()   # 这一组要写、要读的 buffer(按对象),防止同一块 buffer 在一次 launch 里又读又写
        for i, (p, (m, v)) in enumerate(zip(self.params, self.state)):
            if p.grad is None:
                continue
            self.steps[i] += 1
            t = self.steps[i]
            g = p.grad.buf
            mine = {id(p.buf), id(m), id(v)}
            if group and (mine & (written | read) or id(g) in written):   # 和组里的撞了:先把组里的更新掉,保住原来的先后
                self._launch(group)
                group, written, read = [], set(), set()
            group.append((p.buf, g, m, v, p.size, 1.0 - self.beta1 ** t, 1.0 - self.beta2 ** t))
            written |= mine
            read.add(id(g))
            p.grad = None
            if len(group) == lt.ADAMW_GROUP:
                self._launch(group)
                group, written, read = [], set(), set()
        if group:
            self._launch(group)

    def _launch(self, group):
        lt.adamw_multi_step(group, self.lr, self.beta1, self.beta2, self.eps, self.weight_decay)
