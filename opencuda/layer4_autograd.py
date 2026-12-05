"""第 4 层:框架,对应 PyTorch 的 torch.Tensor 和 autograd(loss.backward())。只调第 3 层。

一个 Tensor 独占一块 DeviceBuffer,外加形状。matmul、add_bias、relu、cross_entropy 这几个运算
在 GPU 上算出结果的同时,在结果上记下「输入是谁」和「怎么把梯度传回输入」(反向闭包),
连起来就是计算图。backward() 从 loss 出发,按拓扑序倒着走一遍这张图。

内存:Tensor 不显式 free。Python 的引用计数归零时,Tensor 和它独占的 DeviceBuffer 一起被回收,
MTLBuffer 的最后一个引用随之消失,Metal 释放内存。这相当于 PyTorch 把显存还给它的缓存分配器
(PyTorch 不立刻 cudaFree)。kernel 还在排队时回收也安全:command buffer 对它用到的资源
持有强引用,在 GPU 上跑完才放(MTLCommandQueue.commandBuffer 文档)。
引用计数只有在没有引用环时才能立刻回收,所以有两条规矩:
1. 反向闭包只捕获输入,不捕获自己的输出(结果 → 闭包 → 结果 就是一个环);
2. backward() 走过一个节点就拆掉它的闭包和父节点。backward() 一返回,loss 就只剩它自己那一个数,
   中间结果全部回收,不用等 loss 这个变量在下一步被覆盖。
   PyTorch 默认(retain_graph=None,这时跟随 create_graph 的值,也就是 False)也是 backward 之后
   就释放计算图。
"""
import contextlib
import math

import numpy as np

from . import layer3_blas as blas
from . import layer4_half as half   # 矩阵乘用哪个后端、混合精度,见那个文件

_grad_enabled = True


@contextlib.contextmanager
def no_grad():
    """对应 torch.no_grad():里面的运算不记计算图,也就不留反向要用的中间结果。评估时用。"""
    global _grad_enabled
    previous, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = previous


def _graph_freed(grad):
    raise RuntimeError("这张计算图在上一次 backward() 之后已经释放了。"
                       "PyTorch 里要第二次 backward,得在第一次传 retain_graph=True;这里不支持。")


class Tensor:
    """GPU 上的一个数组,对应 device 在 GPU 上的 torch.Tensor。

    requires_grad=True 的叶子(模型参数)在 backward() 之后有 .grad,也是一个 Tensor;
    中间结果不留梯度,和 PyTorch 一样。
    """

    def __init__(self, buf, shape, dtype=np.float32, requires_grad=False, parents=(), backward_fn=None):
        self.buf, self.shape, self.dtype = buf, tuple(shape), np.dtype(dtype)
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = parents          # 算出我的那些输入
        self._backward = backward_fn     # 收到我的梯度,返回每个输入的梯度(不需要的给 None)
        self._half = None                # 混合精度时我的 half 副本,见 layer4_half.py

    @property
    def size(self):
        return math.prod(self.shape)

    @staticmethod
    def from_numpy(array, requires_grad=False):
        """主机数组拷上 GPU,对应 torch.tensor(array, device="cuda", requires_grad=...)。
        float32 之外只收 uint32(当分类标签用)。和 cudaMemcpy 一样会先等 GPU 上之前的活干完。"""
        array = np.asarray(array)
        if array.dtype not in (np.float32, np.uint32):
            raise TypeError(f"Tensor 只收 float32(数据)和 uint32(标签),收到 {array.dtype}。先 .astype()。")
        if requires_grad and array.dtype != np.float32:   # PyTorch 同样只让浮点 Tensor 要梯度
            raise TypeError("只有 float32 的 Tensor 能要梯度")
        return Tensor(blas.upload(array), array.shape, array.dtype, requires_grad)

    def numpy(self):
        """拷回主机,对应 .cpu().numpy()。这是同步点:要等算出它的 kernel 都跑完。"""
        return blas.download(self.buf, self.dtype, self.shape)

    def item(self):
        """只有一个元素时取出 Python 数,对应 .item(),同样是同步点。"""
        if self.size != 1:
            raise ValueError(f"item() 只能用在只有一个元素的 Tensor 上,这个的形状是 {self.shape}")
        return self.numpy().reshape(()).item()

    def __matmul__(self, other):
        return matmul(self, other)

    def relu(self):
        return relu(self)

    def backward(self):
        """从这个标量出发反向传播,对应 loss.backward()。

        每次都生成新的梯度:图里的参数,.grad 被替换,不是在旧的上面累加(PyTorch 默认是累加)。
        图外的参数 .grad 不动;SGD.step() 用完梯度就把它设成 None。所以训练循环整体相当于
        PyTorch 每步先 optimizer.zero_grad(set_to_none=True) 再 backward()。
        """
        if self.size != 1 or not self.requires_grad:
            raise RuntimeError("backward() 要从一个需要梯度的标量开始(一般是 loss)")
        # 混合精度时,认得两个提示的反向闭包(layer4_half 标过 hints 的)会多收两个参数(见 layer4_half 的「反向少搬字节」):
        # unscale_for:梯度带着缩放 S,参数拿到 .grad 前要乘 1/S。只收到一份梯度的参数,这一乘交给产出它的闭包,
        #   并进那里最后一次求和;收到好几份的先相加再乘,和以前一样。
        # pending:输入已经从别的路收到的梯度(残差连接的汇合处)。闭包把自己那一份加上去再返回(加法并进它自己的 kernel),
        #   这里就不再单独 add。注意力节点(第 5 版)标的是 hints = "always",不管开关都要 pending:它内部一律合并加法,
        #   加法的先后要和不合并时一样,只能从已有的那份加起。
        fold, absorb = half.folds_unscale(), half.absorbs_adds()
        inverse = 1.0 / half.loss_scale()
        repeated = set() if fold else None   # 被不止一条边用到的节点的 id
        prescaled = set()                    # 梯度已经由闭包乘过 1/S 的叶子
        # 1. 拓扑排序。倒过来走时,轮到一个节点,用到它的节点都已经处理过,它的梯度已经收齐了。
        order = _topological_order(self, repeated)
        # 2. 倒着走。grads 只活在这一次 backward 里,键是节点的 id,值是 DeviceBuffer。
        grads = {id(self): blas.full(1, half.loss_scale())}   # d loss / d loss = 1;混合精度时先乘缩放,见 layer4_half
        for node in reversed(order):
            grad = grads.pop(id(node), None)
            if node._backward is None:           # 叶子:参数拿到 .grad,输入数据什么都不用做
                if grad is not None and node.requires_grad:
                    unscaled = grad if id(node) in prescaled else half.unscale(grad, node.size)
                    node.grad = Tensor(unscaled, node.shape)
                continue
            backward_fn, parents = node._backward, node._parents
            node._parents, node._backward = (), _graph_freed   # 拆图,见模块 docstring
            if grad is None:
                continue
            pending = None
            hints = getattr(backward_fn, "hints", False)   # "always":不管 ABSORB_ADD,pending 都要(注意力节点,见 layer4_half.with_hints)
            if hints and (fold or absorb or hints == "always"):
                unscale_for = None
                if fold:   # 要梯度的叶子、整张图里只有这一条边用到它:让闭包把 1/S 乘进去(第 i 项不是 None 就必须乘)
                    unscale_for = tuple(inverse if p._backward is None and p.requires_grad and id(p) not in repeated
                                        else None for p in parents)
                    prescaled.update(id(p) for p, f in zip(parents, unscale_for) if f is not None)
                if (absorb or hints == "always") and len({id(p) for p in parents}) == len(parents):   # 同一个输入出现两次时不交给闭包
                    pending = tuple(grads.get(id(p)) for p in parents)
                parent_grads = backward_fn(grad, unscale_for, pending)
            else:
                parent_grads = backward_fn(grad)
            for i, (parent, parent_grad) in enumerate(zip(parents, parent_grads)):
                if parent_grad is None:
                    continue
                if id(parent) in grads and (pending is None or pending[i] is None):
                    # 同一个 Tensor 被用了不止一次:各条路传回的梯度相加(交给闭包的那些,闭包已经加过了)
                    parent_grad = blas.add(grads[id(parent)], parent_grad, parent.size)
                grads[id(parent)] = parent_grad


def _topological_order(root, repeated=None):
    """深度优先:先排完一个节点的所有输入,再把它自己排进 order。

    不写成递归:递归每深一层占一个 Python 栈帧,几百层的网络就撞上递归上限(默认 1000)。
    这里用显式的栈,每项是(节点, 它的输入里还没看到的那部分);输入都排完了,节点才出栈进 order。
    写成模块级函数而不是 backward() 里的嵌套函数:递归的嵌套函数通过闭包单元引用它自己,
    是一个引用环,会把 order 连同整张图留到循环 GC 才回收。tests 里关掉 GC 的那个测试抓到过。
    给了 repeated(一个 set)的话,顺手把被不止一条边用到的节点的 id 放进去:每条边(节点 → 它的一个输入)正好看一次,
    看到时那个输入已经见过,就是第二次以上被用到(同一个节点的输入里出现两次也算两次)。
    """
    order, seen, stack = [], {id(root)}, [(root, iter(root._parents))]
    while stack:
        node, parents = stack[-1]
        for parent in parents:   # parents 是迭代器,接着上次停下的地方往后看
            if id(parent) not in seen:
                seen.add(id(parent))
                stack.append((parent, iter(parent._parents)))
                break
            if repeated is not None:
                repeated.add(id(parent))
        else:                    # 输入全排好了,轮到它自己
            stack.pop()
            order.append(node)
    return order


def _floats(*tensors):
    """运算只收 float32。DeviceBuffer 不带类型:uint32 的位会被 kernel 当成 float 读,悄悄算出垃圾。"""
    for t in tensors:
        if t.dtype != np.float32:
            raise TypeError(f"这个运算只收 float32 的 Tensor,收到 {t.dtype}(uint32 只能当 cross_entropy 的 labels)")


def _records(parents):
    """以 parents 为输入的运算会不会记进计算图:有输入需要梯度、又不在 no_grad() 里。"""
    return _grad_enabled and any(p.requires_grad for p in parents)


def _result(buf, shape, parents, backward_fn):
    """包装一个运算的结果。有输入需要梯度、又不在 no_grad() 里,才记进计算图。"""
    if _records(parents):
        return Tensor(buf, shape, requires_grad=True, parents=parents, backward_fn=backward_fn)
    return Tensor(buf, shape)


def matmul(a, b):
    """a[M×K] @ b[K×N],对应 torch.matmul。反向:dA = dC·Bᵀ,dB = Aᵀ·dC。
    转置是显式做出来的新矩阵,闭包返回后就没人引用,自动回收。
    用第 3 层哪个后端由 layer4_half.set_matmul 定(默认 naive);选 "half" 时前向、反向都交给 layer4_half.matmul。"""
    _floats(a, b)
    (M, K), (K2, N) = a.shape, b.shape
    if K != K2:
        raise ValueError(f"matmul 形状对不上:{a.shape} @ {b.shape}")
    backend = half.matmul_backend()
    if backend == "half":
        out, backward = half.matmul(a, b, M, N, K)
    else:
        def backward(grad):
            da = blas.matmul(grad, blas.transpose(b.buf, K, N), M, K, N, backend) if a.requires_grad else None
            db = blas.matmul(blas.transpose(a.buf, M, K), grad, K, N, M, backend) if b.requires_grad else None
            return da, db
        out = blas.matmul(a.buf, b.buf, M, N, K, backend)
    return _result(out, (M, N), (a, b), backward)


def add_bias(x, b):
    """x[rows×cols] + b[cols],b 广播到每一行,对应 PyTorch 里的 x + b。
    反向:dx 就是收到的梯度本身,db 是它按列求和。"""
    _floats(x, b)
    rows, cols = x.shape
    if b.shape != (cols,):
        raise ValueError(f"bias 的形状应该是 ({cols},),收到 {b.shape}")

    def backward(grad):
        return (grad if x.requires_grad else None,
                blas.column_sum(grad, rows, cols) if b.requires_grad else None)
    return _result(blas.add_bias(x.buf, b.buf, rows, cols), x.shape, (x, b), backward)


def relu(x):
    """max(x, 0),对应 torch.relu。反向用前向的输入 x 判断哪里放行梯度。
    注意和 PyTorch 不同:这里 relu(NaN) = 0(和 CUDA 的 fmaxf 一样),而 torch.relu(NaN) 仍是 NaN
    (它调用 clamp_min,会把 NaN 原样传下去)。NaN 会在这里被藏起来,训练时要看 loss 是否有限。"""
    _floats(x)

    def backward(grad):
        return (blas.relu_backward(grad, x.buf, x.size),)
    return _result(blas.relu(x.buf, x.size), x.shape, (x,), backward)


def cross_entropy(logits, labels):
    """一个 batch 的平均交叉熵,对应 F.cross_entropy(logits, labels)(默认 reduction='mean')。
    logits 是 [batch×classes] 的 float32,labels 是 [batch] 的 uint32(PyTorch 用 int64)。
    结果是形状为 () 的标量 Tensor,和 PyTorch 一样。"""
    _floats(logits)
    rows, classes = logits.shape
    if labels.shape != (rows,) or labels.dtype != np.uint32:
        raise ValueError(f"labels 要是形状 ({rows},) 的 uint32 Tensor,收到 {labels.shape} 的 {labels.dtype}")
    scale = 1.0 / rows   # 求平均的 1/batch 只在这里出现,前向和反向各乘一次

    def backward(grad):
        return blas.softmax_cross_entropy_backward(logits.buf, labels.buf, grad, rows, classes, scale), None
    per_row = blas.softmax_cross_entropy(logits.buf, labels.buf, rows, classes, scale)
    return _result(blas.sum_all(per_row, rows), (), (logits, labels), backward)
