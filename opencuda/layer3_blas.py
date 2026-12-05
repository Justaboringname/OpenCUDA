"""第 3 层:库,对应 cuBLAS(线性代数)和 cuDNN(神经网络算子)。

薄封装,只调第 2 层:每个函数挑好 kernel、算好 grid、launch,输入输出都是 DeviceBuffer 加形状,
不知道 autograd 的存在。和 cuBLAS 比有几处不同:

* 行主序。cuBLAS 沿用 Fortran BLAS 的列主序(cuBLAS 文档 1.1 节:"column-major storage,
  and 1-based indexing");本项目和 numpy、PyTorch 一样是行主序。matmul 的 docstring 写了怎么换算。
* 输出由函数自己 malloc 好再返回。cuBLAS 要调用方事先 cudaMalloc 好输出传进去,
  这里返回新 buffer,第 4 层写起来简单,代价是每次调用都分配一次。
* 没有 handle,也没有 alpha / beta。cuBLAS 的 gemm 算 C = α·A·B + β·C,这里只做 α = 1、β = 0。
* 和 cuBLAS 一样是异步的:函数返回时 kernel 可能还在排队。

下面对照的 cuDNN 函数(cudnnAddTensor、cudnnActivationForward / Backward、cudnnReduceTensor、
cudnnOpTensor)在 cuDNN 9.0 都标成了 deprecated,官方推荐改用 graph API。仍写它们的名字,
因为它们和这里的函数一一对应,好对照。
"""
import numpy as np

from . import layer2_runtime as rt

_BLOCK = 256   # 一维 kernel 每个 block 的线程数
_LANGUAGE = {"matmul_mpp.metal": rt.LANGUAGE_VERSION_4_0}   # 不在表里的文件按 Metal 的默认版本编


_kernels = {}   # (文件名, kernel 名) → Kernel。第 2 层本来就缓存,这里再记一份,省掉每次 launch 前两层查找


def _kernel(filename, name):
    kernel = _kernels.get((filename, name))
    if kernel is None:
        kernel = _kernels[filename, name] = rt.load_module(filename, _LANGUAGE.get(filename)).kernel(name)
    return kernel


def _blocks(n, block=_BLOCK):
    return (n + block - 1) // block


def _need(buf, count, what):
    """DeviceBuffer 不带形状也不带 dtype,形状传错时 kernel 会悄悄读写越界,GPU 不报错。
    所以每个函数先查一遍字节数。本层所有元素都是 4 字节(float32 或 uint32)。"""
    if buf.nbytes < 4 * count:
        raise ValueError(f"{what} 应该有 {count} 个元素({4 * count} 字节),这块 buffer 只有 {buf.nbytes} 字节")


def _out(count):
    return rt.malloc(4 * count)


# ---------------------------------------------------------------- 搬数据
# cuBLAS 不管分配:调用方自己 cudaMalloc(cuBLAS 文档 1.2 节说 cublasAlloc / cublasFree 已弃用),
# 再用 cublasSetVector / cublasGetVector 搬数据。本项目规定第 4 层只调第 3 层,所以把第 2 层的
# 搬运函数从这里转出去;真实的 PyTorch 分配显存是直接调 CUDA 运行时的。

def upload(array):
    """主机数组 → 新的 DeviceBuffer。对应 cudaMalloc 加 cublasSetVector(文档原话:"copies n elements
    from a vector x in host memory space to a vector y in GPU memory space")。"""
    return rt.to_device(array)


def download(buf, dtype, shape):
    """DeviceBuffer → 新的主机数组。对应 cublasGetVector。cuBLAS 文档只说它相对主机是同步的
    (另有走指定 stream 的 cublasGetVectorAsync),没写它和之前的 kernel 谁先谁后。
    本函数自己会先等 GPU 把之前的 kernel 跑完,是同步点。"""
    return rt.to_host(buf, dtype, shape)


def empty_cache():
    """转发第 2 层的 empty_cache()(第 4 层和示例不直接碰第 2 层):把缓存里没人用的 buffer 还掉,对应 torch.cuda.empty_cache()。"""
    rt.empty_cache()


# ---------------------------------------------------------------- 矩阵乘

def _tiled_backend(filename, rows, cols, block):
    """造一个矩阵乘后端:kernel 名和文件名相同,每个 threadgroup 算 C 的 rows × cols 一块,
    grid 按块数向上取整,(x, y) = (列块, 行块)。block 必须和 .metal 里的常量一致:kernel 按编译期常量
    给线程分活,线程数不对会漏算而 GPU 不报错,只能靠 tests/test_matmul_ladder.py 的对拍发现。"""
    name = filename[:-len(".metal")]

    def backend(a, b, c, M, N, K):
        grid = (_blocks(N, cols), _blocks(M, rows))
        return [_kernel(filename, name).launch(grid, block, np.uint32(M), np.uint32(N), np.uint32(K), a, b, c)]
    return backend


def _matmul_uncoalesced(a, b, c, M, N, K):
    grid = (_blocks(M, 32), _blocks(N, 32))   # 反过来:(x, y) = (行, 列)
    return [_kernel("matmul_uncoalesced.metal", "matmul_uncoalesced").launch(
        grid, (32, 32), np.uint32(M), np.uint32(N), np.uint32(K), a, b, c)]


_SIMDGROUPS_4 = 128              # 4 个 SIMD-group × 32 个线程,见下面 simdgroup、mpp 两级的说明
_half_workspace = [None, None]   # mpp_half 放 half 输入的两块 buffer,跨调用复用


def _matmul_mpp_half(a, b, c, M, N, K):
    """half 输入的 matmul2d,对外接口不变(a、b、c 都是 float32)。先在 GPU 上用 float_to_half 把 a、b 转进
    两块 half 的临时 buffer,再做 half × half → float。一共三次 launch,不经过主机,中间也不同步。

    临时 buffer 跨调用复用,只在不够大时换一块大的(像 cuBLAS 的 workspace),不每次新分配。新分配的 buffer
    和谁都没有依赖:连续调用时,下一次的转换会提前开跑,和上一次的乘法挤在 GPU 上一起跑,bench 单看每个
    launch 的时长就虚高很多。复用的话,下一次转换要写的 buffer 正被上一次的乘法读着,hazard tracking 让它等
    读完再写(和 SGD 原地更新靠的是同一条,见 test_write_waits_for_earlier_read),调用之间又是一个接一个。
    代价是用过的最大那次的两块一直占着
    (N = 4096 时共 64 MB)。偏大的 buffer 没关系:float_to_half 只写前 n 个,matmul2d 只按张量形状读。"""
    for i, need in enumerate((2 * M * K, 2 * K * N)):   # half 每个元素 2 字节
        if _half_workspace[i] is None or _half_workspace[i].nbytes < need:
            _half_workspace[i] = rt.malloc(need)   # 换下来的旧 buffer,还在排队的 command buffer 自己拿着
    a16, b16 = _half_workspace
    to_half = _kernel("matmul_mpp.metal", "float_to_half")
    return [to_half.launch(_blocks(M * K), _BLOCK, np.uint32(M * K), a, a16),
            to_half.launch(_blocks(K * N), _BLOCK, np.uint32(K * N), b, b16),
            _kernel("matmul_mpp.metal", "matmul_mpp_half").launch(
                (_blocks(N, 64), _blocks(M, 64)), _SIMDGROUPS_4, np.uint32(M), np.uint32(N), np.uint32(K), a16, b16, c)]


# 矩阵乘的后端表,前五级按 siboehm《How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance》的顺序排,
# 每一级只多一个想法。括号里是他的 kernel 编号,讲解在各 .metal 文件开头:
#   uncoalesced (1) 反面教材:x 管行,同一个 SIMD-group 的线程读 A 的不同行
#   naive       (2) x 管列,相邻线程读相邻地址。本项目一开始就这么写,是第 1 级(uncoalesced 算第 0 级,只当反例)
#   smem        (3) 32×32 的块先搬进 threadgroup 内存,全组共用
#   reg1d       (4) 每个线程算一列 8 个输出,读一次 threadgroup 内存用 8 次
#   reg2d       (5) 每个线程算 4×4 个输出(外积)
#   simdgroup   (无) 一个 SIMD-group 合起来调用一次 simdgroup_multiply_accumulate 算 8×8 的乘加,对应 CUDA 的 wmma
#   mpp         (无) Metal 4 的 matmul2d:只说这组线程算 C 的哪一块,其余交给库,对应 cuBLASDx 那种块级 GEMM
#   mpp_half    (无) 同上,输入先在 GPU 上转成 half。推断用上了 M5 的 Neural Accelerator(间接推断,见 matmul_mpp.metal)
# simdgroup、mpp、mpp_half 的矩阵乘 kernel 按 4 个 SIMD-group 写死,block 必须正好 128 个线程:mpp 的头文件说
# SIMD-group 个数不符是未定义行为,simdgroup 少了线程会有输出块没人算,都不报错。launch() 只查上限,
# 这一条由本层保证,tests/test_matmul_ladder.py 有测试钉住。
# 接口:backend(a, b, c, M, N, K) 把 A·B 写进调用方给的 c(都是 float32),返回这次矩阵乘发出的全部
# Launch 的列表(第 2 层的 Launch;bench 取它们 GPU 时间区间的并集)。只有 mpp_half 发三次,其余一次。
MATMUL_BACKENDS = {
    "uncoalesced": _matmul_uncoalesced,
    "naive": _tiled_backend("matmul_naive.metal", 16, 16, (16, 16)),
    "smem": _tiled_backend("matmul_smem.metal", 32, 32, (32, 32)),
    "reg1d": _tiled_backend("matmul_reg1d.metal", 64, 64, 512),
    "reg2d": _tiled_backend("matmul_reg2d.metal", 64, 64, 256),
    "simdgroup": _tiled_backend("matmul_simdgroup.metal", 64, 64, _SIMDGROUPS_4),
    "mpp": _tiled_backend("matmul_mpp.metal", 64, 64, _SIMDGROUPS_4),
    "mpp_half": _matmul_mpp_half,
}


def matmul(a, b, M, N, K, backend="naive"):
    """C[M×N] = A[M×K] · B[K×N],全部行主序,返回新的 C。

    对应 cublasSgemm(handle, transa, transb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc),
    它算 C = α·op(A)·op(B) + β·C,三个矩阵都按列主序存。一块行主序的 M×N 内存按列主序读,
    读出来的是它的转置(N×M)。所以行主序的 C = A·B,在 cuBLAS 眼里是 Cᵀ = Bᵀ·Aᵀ:
    A、B 对调,m、n 对调,不用真的转置任何东西:

        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d_B, N, d_A, K, &zero, d_C, N);
    """
    if backend not in MATMUL_BACKENDS:
        raise ValueError(f"没有叫 {backend!r} 的矩阵乘后端,有的是:{', '.join(MATMUL_BACKENDS)}")
    _need(a, M * K, "A")
    _need(b, K * N, "B")
    c = _out(M * N)
    MATMUL_BACKENDS[backend](a, b, c, M, N, K)
    return c


def transpose(x, rows, cols):
    """x[rows×cols] 的转置,返回新的 [cols×rows]。

    对应 cublasSgeam 取 transa = CUBLAS_OP_T、α = 1、β = 0。geam 算 C = α·op(A) + β·op(B),
    cuBLAS 文档的 geam 一节称它做 "matrix-matrix addition/transposition";cuBLAS 里没有
    单独的转置函数。
    反向传播只在这里做显式转置,再交给普通的 matmul;cuBLAS 的做法是直接给 gemm 传
    CUBLAS_OP_T,不生成转置后的矩阵。
    """
    _need(x, rows * cols, "x")
    out = _out(rows * cols)
    _kernel("transpose.metal", "transpose").launch(
        (_blocks(cols, 16), _blocks(rows, 16)), (16, 16), np.uint32(rows), np.uint32(cols), x, out)
    return out


# ---------------------------------------------------------------- 逐元素

def add(a, b, n):
    """a + b,返回新 buffer。对应 cublasSgeam 取 α = β = 1(cuDNN 是 cudnnOpTensor 配 CUDNN_OP_TENSOR_ADD)。"""
    _need(a, n, "a")
    _need(b, n, "b")
    out = _out(n)
    _kernel("elementwise.metal", "add").launch(_blocks(n), _BLOCK, np.uint32(n), a, b, out)
    return out


def saxpy(alpha, x, y, n):
    """y = alpha·x + y,原地改 y,不返回。对应 cublasSaxpy(handle, n, &alpha, x, 1, y, 1)
    (文档:"multiplies the vector x by the scalar α and adds it to the vector y")。"""
    _need(x, n, "x")
    _need(y, n, "y")
    _kernel("saxpy.metal", "saxpy").launch(_blocks(n), _BLOCK, np.uint32(n), np.float32(alpha), x, y)


def full(n, value):
    """n 个元素都等于 value 的新 buffer。对应 cuDNN 的 cudnnSetTensor(把张量的所有元素设成同一个值);
    cuBLAS 没有对应函数。cudaMemset 按字节填,填不出 1.0f:它的位模式是 0x3F800000,4 个字节
    不全相同(驱动 API 的 cuMemsetD32 按 32 位填,倒是能填)。"""
    out = _out(n)
    _kernel("elementwise.metal", "fill").launch(_blocks(n), _BLOCK, np.uint32(n), np.float32(value), out)
    return out


def relu(x, n):
    """max(x, 0),返回新 buffer。对应 cudnnActivationForward,激活函数描述符设成 CUDNN_ACTIVATION_RELU。"""
    _need(x, n, "x")
    out = _out(n)
    _kernel("elementwise.metal", "relu").launch(_blocks(n), _BLOCK, np.uint32(n), x, out)
    return out


def relu_backward(dy, x, n):
    """relu 的反向:dx = dy·[x > 0],x 是前向的输入。对应 cudnnActivationBackward
    (它收 y、dy、x 三个,算 dx)。"""
    _need(dy, n, "dy")
    _need(x, n, "x")
    dx = _out(n)
    _kernel("elementwise.metal", "relu_backward").launch(_blocks(n), _BLOCK, np.uint32(n), x, dy, dx)
    return dx


# ---------------------------------------------------------------- bias 与求和

def add_bias(x, b, rows, cols):
    """out[r][c] = x[r][c] + b[c],b 广播到每一行,返回新 buffer。

    对应 cudnnAddTensor(文档:"adds the scaled values of a bias tensor to another tensor",
    bias 的每一维要么和目标相同、要么是 1)。它是原地加到目标上的,这里输出到新 buffer。
    """
    _need(x, rows * cols, "x")
    _need(b, cols, "b")
    out = _out(rows * cols)
    _kernel("bias.metal", "add_bias").launch(
        _blocks(rows * cols), _BLOCK, np.uint32(rows), np.uint32(cols), x, b, out)
    return out


def column_sum(x, rows, cols):
    """每一列的和,返回新的 [cols]。bias 的梯度就是它。

    cuDNN 里是 cudnnReduceTensor 做加法归约,输出描述符里要被加掉的那一维设成 1
    (文档:"The dimensions equal to 1 indicate the dimensions of A to be reduced")。
    只用 cuBLAS 的话,常见写法是 cublasSgemv 乘一个全 1 向量;这是惯用法,不是专门的 API。

    kernel 一轮把每列 256 行一段加成部分和,得 [ceil(rows/256) × cols],一轮轮做到只剩一段,
    和 sum_all 一样全在 GPU 上(见 bias.metal)。rows ≤ 256 时只有一轮。
    """
    _need(x, rows * cols, "x")
    while True:
        segments = _blocks(rows)
        out = _out(segments * cols)
        _kernel("bias.metal", "column_sum").launch(
            _blocks(segments * cols), _BLOCK, np.uint32(rows), np.uint32(cols), x, out)
        if segments == 1:
            return out
        x, rows = out, segments


def sum_all(x, n):
    """n 个数的总和,返回只有 1 个元素的新 buffer。reduce_sum 一轮把 n 个数变成 ceil(n/256) 个
    部分和,一轮轮做到只剩一个,全在 GPU 上。

    cuBLAS 没有对应:cublasSasum 算的是绝对值之和("the sum of the absolute values"),
    不取绝对值的和常见做法是和全 1 向量做 cublasSdot。cuDNN 里是 cudnnReduceTensor,所有维都设成 1。
    """
    _need(x, n, "x")
    reduce = _kernel("reduce_sum.metal", "reduce_sum")
    while True:
        groups = _blocks(n)
        out = _out(groups)
        reduce.launch(groups, _BLOCK, np.uint32(n), x, out)
        if groups == 1:
            return out
        x, n = out, groups   # 上一轮的部分和没人引用了就会被回收;排队中的 kernel 自己拿着它


# ---------------------------------------------------------------- softmax + 交叉熵

def softmax_cross_entropy(logits, labels, rows, classes, scale):
    """每行的交叉熵 loss 乘 scale,返回新的 [rows]。labels 是 uint32 的 [rows]。
    scale = 1 是每行各自的 loss(PyTorch 的 reduction='none');scale = 1/rows 时再 sum_all 一下
    就是平均值(reduction='mean')。

    没有一个 cuDNN 调用直接对应。cudnnSoftmaxForward(handle, algorithm, mode, ...) 只算 softmax:
    algorithm 参数取 CUDNN_SOFTMAX_LOG 时算 log-softmax,取 ACCURATE 或 LOG 时先按最大值缩放
    防溢出;mode 参数另管沿哪些维做(INSTANCE / CHANNEL)。取出正确类别那一项、取负的那一半,
    cuDNN 没有单独的函数:legacy API 里唯一的 loss 是 CTC loss(cudnnCTCLoss),graph API 的
    operation 里也没有 loss(2026-12 查)。PyTorch 文档说 cross_entropy 等价于 LogSoftmax 后接
    NLLLoss,两步;这里一个 kernel 做完。
    """
    _need(logits, rows * classes, "logits")
    _need(labels, rows, "labels")
    loss = _out(rows)
    _kernel("softmax_xent.metal", "softmax_xent_forward").launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(classes), np.float32(scale), logits, labels, loss)
    return loss


def softmax_cross_entropy_backward(logits, labels, dloss, rows, classes, scale):
    """上面那个函数的反向:dlogits = dloss[0]·scale·(softmax(logits) - onehot(labels)),返回新的
    [rows×classes]。dloss 是只有 1 个元素的 buffer:平均 loss 本身收到的梯度。

    同样没有一个 cuDNN 调用直接对应。cudnnSoftmaxBackward 算 softmax 的梯度,要先给它
    loss 对 softmax 输出的梯度;(softmax - onehot) 这条把两步合起来的捷径不是 cuDNN 的调用。
    """
    _need(logits, rows * classes, "logits")
    _need(labels, rows, "labels")
    _need(dloss, 1, "dloss")
    dlogits = _out(rows * classes)
    _kernel("softmax_xent.metal", "softmax_xent_backward").launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(classes), np.float32(scale),
        logits, labels, dloss, dlogits)
    return dlogits
