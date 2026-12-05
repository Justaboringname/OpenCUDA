"""第 4 层:选矩阵乘的后端,以及混合精度(half 输入、按 float 累加、float32 输出)的 matmul 和 bmm。只调第 3 层。

开关是 set_matmul(name),默认 "naive"。name 取第 3 层 MATMUL_BACKENDS 里的名字(输入输出都是 float32,和以前一样,只是换个
kernel;其中 mpp_half 在后端里面每次把输入现转成 half),或者 "half"。它管第 4 层所有的矩阵乘:layer4_autograd.matmul(Linear、词嵌入的 one-hot 乘表)和
layer4_transformer.bmm(注意力)。那两个函数开头看一眼当前后端:是 "half" 就把前向和反向都交给这里的同名函数,
否则走原来的 float32 路径(bmm 的 float32 路径只有它自己那个朴素 kernel,不看后端名)。GPT 的 Linear 经
layer4_transformer.linear:"half" 模式下交给这里的 linear(融合的 epilogue,见下),否则照旧是 matmul 加 add_bias。

"half" 做的事:
* 矩阵乘的两个输入先转成 half,用 half.metal 里 Metal 4 的 matmul2d 乘,按 float 累加,输出 float32。其余运算
  (LayerNorm、softmax、加法、交叉熵、优化器)照旧全是 float32,参数和 .grad 也都存成 float32。
* 计算图里算出来的激活(运算的结果,建好以后不再变)的 half 副本只转一次,存在 Tensor._half 上:同一个激活喂给几个
  Linear(q、k、v),前向和反向也都用这一份;Tensor 被回收时它跟着回收。叶子(参数、输入数据)每次用时现转:优化器会
  原地改参数,存下来的副本会过时。no_grad() 里不建图,结果和叶子分不开,也每次现转。反向进来的梯度转一次,dA、dB 共用。
* 反向不做显式转置:dA = dC·Bᵀ、dB = Aᵀ·dC 用 matmul2d 的转置标志直接读同一份 half。
* 只有一组(n = 1)的 dB = Aᵀ·dC(Linear 和词嵌入的权重梯度)K = B·T 很长、输出块很少,K 能被 SPLIT_K(8)整除时
  拆成 8 段并行算再加起来(layer3_half.matmul 的 split)。注意力的 bmm(n > 1)、K 不整除时不拆;输出超过
  SPLIT_MAX_BLOCKS(48)个 64×64 的块时也不拆:块多了不拆也喂得饱 GPU,拆了只是多读写一遍部分和。2026-12-04 在
  M5 Max 上连发 40 次量「拆 8 段的时间 ÷ 不拆的时间」:K = 16384 时 4 块 0.18、36 块 0.57、64 块 0.75、96 到 144 块
  0.96 到 1.09;K = 8192 时 36 块 0.59、64 块 0.97、96 到 144 块 1.04 到 1.15;K = 4096 时 36 块 0.63、64 块 1.07、
  96 到 144 块 1.10 到 1.22。求和顺序变了,数值在末位上和不拆时不同。SPLIT_K = 1 就不拆(测试和量速度用)。
* Linear 的 epilogue(linear,由 layer4_transformer.linear 和 GPT 用):矩阵乘、加 bias、可选的残差、可选的 relu 合成一次
  launch(half.metal 的 linear_half*),输出要喂给下一个矩阵乘时(MLP 的 fc)同一个 kernel 顺手写出 half 副本,挂在结果的
  _half 上(结果在计算图里时才写,规矩同上:no_grad() 里的结果不挂)。数值和分开做逐位相同。反向:relu 的掩码改用输出
  (y > 0 当且仅当 relu 的输入 > 0,NaN 也一样被挡住),db 是梯度按列求和,残差那一路原样收到梯度。FUSE_EPILOGUE = False
  回到分开做(测试拿它逐位对比)。

和 PyTorch 的对照(2026-12-04 对着 PyTorch 2.15 的文档核过):
* torch.set_float32_matmul_precision("medium") 最像:也是全局开关,输入输出仍是 float32,文档说这时 "float32 matrix
  multiplications use the bfloat16 datatype (8 mantissa bits with 7 bits explicitly stored) for internal computations"。
  它用的是 bfloat16:指数范围和 float32 一样,最小正规数也和 float32 一样;这里用 half,尾数多 3 位,指数范围小得多,
  最小正规数只有 6.1e-5(见下面的梯度缩放)。
* torch.autocast("cuda", dtype=torch.float16) 也把 matmul、bmm、linear 换成 float16 算(文档的
  "CUDA Ops that can autocast to float16" 表),但这些运算输出 float16(文档的例子:"produces float16 output");
  这里输出 float32。它的 cache_enabled 缓存的是权重的转换(文档:"Whether the weight cache inside autocast should be
  enabled"),这里正好反过来:缓存激活,参数现转。

梯度下溢和缩放:平均 loss 的梯度带 1/(B·T),half 的最小正规数是 6.1e-5。2026-12-04 实测(小 GPT,batch 64,上下文 64 / 128 / 256、
宽 128 / 192 / 384,B·T = 4096 / 8192 / 16384,真实语料,初始化时):不缩放的话,反向里送去转 half 的梯度 100% 落在 half 的非规格化区,
B·T = 16384 时一块梯度里最多 99.8% 的非零元素直接变成 0,参数梯度相对 float32 的误差 ‖Δ‖/‖g‖ 最大 0.92(8192 时 0.43,
4096 时 0.045)。所以 "half" 模式做静态缩放:backward() 从「loss 的梯度 = LOSS_SCALE」起步,参数拿到 .grad 时乘
1/LOSS_SCALE 换回来(layer4_autograd 里两处挂钩)。反向里每个运算都对上游梯度是线性的,LOSS_SCALE 又是 2 的幂,所以
float32 的那些运算算出来的正好是不缩放时的 LOSS_SCALE 倍(不碰到 float32 的上下溢就逐位如此),只有转 half 的几处受益。
缩不缩放看调用 backward() 时的开关,不看建图时的:在 "half" 下建图、切回别的后端再 backward,就是不缩放的 half 反向。
缩放后初始化时的误差最大 3.8e-3,和 float32 自己对参数相对扰动 2⁻¹² 的敏感度(4.7e-3)同一量级。训练 300 步之后误差
最大 1.8e-2(上下文 256 那个在某一批数据上到 1.3),float32 对同样扰动的变化也一样大(1.9e-2、1.4):那时的梯度本身就病态,
不是下溢。取 2¹⁰ 时初始化的误差已经和 2¹⁴ 一样;取 2¹⁴ 不取更大,是给溢出留余量:缩放后转 half 的梯度绝对值实测最大 4.5。
这相当于 torch.amp.GradScaler("cuda", init_scale=LOSS_SCALE) 去掉动态的部分:GradScaler 的梯度里有 inf/NaN 时跳过这一步
(文档示例的注释:"otherwise, optimizer.step() is skipped"),再调整缩放("Updates the scale for next iteration");这里都不做。
溢出:绝对值 ≥ 65520 的数转成 half 是 ±inf,乘出来是 inf 或 NaN,这里不检查。梯度里一旦有 inf/NaN,AdamW 会把参数
写成 NaN,examples/tiny_gpt.py 的「loss 有限」检查要到下一步才报出来。LOSS_SCALE 是按 B·T 在 4096 到 16384 之间定的:
行数少得多(梯度大)时溢出的余量变小,行数多得多(强化学习一次两百万行)时可能仍会下溢,都没有试过。
"""
from . import layer3_blas as blas
from . import layer3_half as lh

CHOICES = (*blas.MATMUL_BACKENDS, "half")
LOSS_SCALE = 2.0 ** 14
SPLIT_K = 8             # 权重梯度 Aᵀ·dC 的 K 拆成几段;1 就不拆。每次调用时读,改了立刻生效
SPLIT_MAX_BLOCKS = 48   # 输出超过这么多个 64×64 的块就不拆(依据见模块说明)。同上
FUSE_EPILOGUE = True    # half 模式下 Linear 走融合的 kernel;False 回到矩阵乘、add_bias、relu、add 分开做。同上
_backend = "naive"


def set_matmul(name):
    """第 4 层的矩阵乘从此用 name 这个后端(见模块说明),返回之前的那个,方便换回去。"""
    global _backend
    if name not in CHOICES:
        raise ValueError(f"没有叫 {name!r} 的矩阵乘后端,有的是:{', '.join(CHOICES)}")
    previous, _backend = _backend, name
    return previous


def matmul_backend():
    return _backend


def loss_scale():
    """backward() 的起点:"half" 模式下是 LOSS_SCALE,否则是 1。"""
    return LOSS_SCALE if _backend == "half" else 1.0


def unscale(grad, n):
    """参数拿到梯度时除回 loss_scale(),返回新 buffer(grad 可能还被别处用着,不原地改)。不缩放时原样返回,不发 kernel。"""
    s = loss_scale()
    return grad if s == 1.0 else lh.scale(grad, n, 1.0 / s)


def _half(t):
    """t 的 half 副本。计算图里算出来的 Tensor(有 _parents)第一次用到时转,连同转的是哪块 buffer 存在 t._half 上
    (t.buf 被整块换掉就重转);叶子和 no_grad() 里的结果每次现转、不存,它们的 buffer 可能被原地改。"""
    if t._half is not None and t._half[0] is t.buf:
        return t._half[1]
    converted = lh.to_half(t.buf, t.size)
    if t._parents:
        t._half = (t.buf, converted)
    return converted


def fuses_linear():
    """Linear 现在要不要走融合的 kernel:"half" 模式、而且 FUSE_EPILOGUE 开着。"""
    return _backend == "half" and FUSE_EPILOGUE


def _transposed_times(x, y, n, M, N, K):
    """n 组 xᵀ·y:x 每组存成 K×M,y 存成 K×N,结果 M×N。n = 1、K 能被 SPLIT_K 整除、结果不超过 SPLIT_MAX_BLOCKS 个
    64×64 的块时拆 K(见模块说明)。"""
    small = -(-M // 64) * -(-N // 64) <= SPLIT_MAX_BLOCKS
    split = SPLIT_K if n == 1 and SPLIT_K > 1 and K % SPLIT_K == 0 and small else 1
    return lh.matmul(x, y, n, M, N, K, trans_a=True, split=split)


def bmm(a, b, n, M, N, K, transpose_b=False):
    """n 组 C = A·op(B):A 是 (n, M, K),B 是 (n, K, N),transpose_b 时 B 是 (n, N, K)、取它的转置。返回
    (结果 C 的 float32 buffer, 反向闭包),由 layer4_transformer.bmm 包成 Tensor;n = 1 就是 layer4_autograd.matmul。
    反向:C = A·B 时 dA = dC·Bᵀ、dB = Aᵀ·dC;C = A·Bᵀ 时 dA = dC·B、dB = dCᵀ·A。闭包只捕获输入 a、b,不捕获结果。"""
    def backward(grad):
        g = lh.to_half(grad, n * M * N)   # 只转一次,dA、dB 共用
        if transpose_b:
            da = lh.matmul(g, _half(b), n, M, K, N) if a.requires_grad else None
            db = _transposed_times(g, _half(a), n, N, K, M) if b.requires_grad else None
        else:
            da = lh.matmul(g, _half(b), n, M, K, N, trans_b=True) if a.requires_grad else None
            db = _transposed_times(_half(a), g, n, K, N, M) if b.requires_grad else None
        return da, db
    return lh.matmul(_half(a), _half(b), n, M, N, K, trans_b=transpose_b), backward


def linear(x, W, b, M, N, K, relu=False, residual=None, half_out=False):
    """融合的 Linear:relu(x·W + b + residual),x 是 [M×K]、W 是 [K×N]、b 是 [N]、residual 是 [M×N] 或 None,都是 Tensor。
    一次 launch(layer3_half.linear)。返回 (结果的 float32 buffer, 它的 half 副本或 None, 反向闭包),由
    layer4_transformer.linear 包成 Tensor;half_out 由调用方定(结果会进计算图、又要喂给下一个矩阵乘时才要)。
    反向闭包收到 grad,按 (residual,) x、W、b 的顺序返回梯度:
      gz = relu 时 grad·[y > 0](y 是前向的输出,闭包捕获的是它的 buffer,不是结果 Tensor,所以不成环),否则就是 grad;
      residual 的梯度 = gz;db = gz 按列求和;gz 转一次 half,dx = gz·Wᵀ,dW = xᵀ·gz(K 长时拆 K)。
    和分开做(matmul、add_bias、relu、add 各自的反向)算的是同样的数,逐位相同。"""
    out, out16 = lh.linear(_half(x), _half(W), M, N, K, bias=b.buf, residual=None if residual is None else residual.buf,
                           relu=relu, half_out=half_out)

    def backward(grad):
        gz = blas.relu_backward(grad, out, M * N) if relu else grad
        g = lh.to_half(gz, M * N)   # 只转一次,dx、dW 共用
        dx = lh.matmul(g, _half(W), 1, M, K, N, trans_b=True) if x.requires_grad else None
        dW = _transposed_times(_half(x), g, 1, K, N, M) if W.requires_grad else None
        db = blas.column_sum(gz, M, N) if b.requires_grad else None
        if residual is None:
            return dx, dW, db
        return (gz if residual.requires_grad else None), dx, dW, db
    return out, out16, backward


def matmul(a, b, M, N, K):
    """a[M×K] @ b[K×N],返回 (结果 buffer, 反向闭包),由 layer4_autograd.matmul 包成 Tensor。"""
    return bmm(a, b, 1, M, N, K)
