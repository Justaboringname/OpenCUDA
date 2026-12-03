"""第 4 层:网络模块和优化器,对应 torch.nn 和 torch.optim。只调第 3 层和 layer4_autograd。"""
import numpy as np

from . import layer3_blas as blas
from .layer4_autograd import Tensor, add_bias


class Linear:
    """全连接层 y = x·W + b,对应 torch.nn.Linear(in_features, out_features)。

    权重按 [in, out] 存,前向直接算 x @ W。PyTorch 存成 [out, in],前向是 y = x·Aᵀ + b;
    这里换个存法,省掉每步前向里的那次转置。
    初始化和 PyTorch 同分布:W、b 都取均匀分布 U(-1/√in, 1/√in)(PyTorch 文档写作 U(-√k, √k),
    k = 1/in_features)。随机数在主机上用 numpy 生成,再拷上 GPU,这一步只是装数据。
    """

    def __init__(self, in_features, out_features, rng):
        bound = 1.0 / np.sqrt(in_features)
        weight = rng.uniform(-bound, bound, (in_features, out_features)).astype(np.float32)
        bias = rng.uniform(-bound, bound, out_features).astype(np.float32)
        self.weight = Tensor.from_numpy(weight, requires_grad=True)
        self.bias = Tensor.from_numpy(bias, requires_grad=True)

    def __call__(self, x):
        return add_bias(x @ self.weight, self.bias)

    def parameters(self):
        return [self.weight, self.bias]


class MLP:
    """多层感知机:Linear → ReLU → Linear → … → Linear,最后一层不接 ReLU,输出 logits。
    MLP([784, 128, 10]) 对应 nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))。"""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.layers = [Linear(i, o, rng) for i, o in zip(sizes[:-1], sizes[1:])]

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = x.relu()
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


class SGD:
    """最朴素的随机梯度下降 p ← p - lr·p.grad,对应 torch.optim.SGD(params, lr)(不带 momentum)。

    更新是原地的:saxpy(a = -lr)直接改参数自己的 buffer,对应 cublasSaxpy。写之前可能还有
    这一步的 kernel 在读这个参数(前向的 matmul、反向里的转置),由 Metal 的 hazard tracking
    保证先读完再写(MTLHazardTrackingMode.tracked 文档:"Delay write operations until all
    previous read operations finish")。

    没有 zero_grad():backward() 每次都生成新的 .grad,step() 用完就把它设成 None,所以这一步
    没进计算图的参数,下一步不会被上一步的旧梯度再推一次。合起来相当于 PyTorch 每步
    zero_grad(set_to_none=True)、backward()、step();不同的是 PyTorch 的 step() 之后 .grad 还在。
    """

    def __init__(self, params, lr):
        self.params, self.lr = list(params), lr

    def step(self):
        for p in self.params:
            if p.grad is not None:
                blas.saxpy(-self.lr, p.grad.buf, p.buf, p.size)
                p.grad = None
