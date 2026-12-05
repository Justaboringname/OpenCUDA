"""第 3 层:混合精度矩阵乘(half 输入、按 float 累加、float32 输出)要的库函数。只调第 2 层;和 layer3_blas 一样输出
由函数自己准备好再返回,全部异步。kernel 在 layer1_kernels/half.metal;float → half 用 matmul_mpp.metal 里阶梯第 7 级
也在用的 float_to_half。两个文件都按 Metal 语言 4.0 编。

和阶梯里的 mpp_half 后端(layer3_blas)不同:那个后端每次乘之前都把两个 float32 输入现转一遍 half,接口和别的后端一样。
这里把转换单拿出来,什么时候转、转好的留多久由调用方(第 4 层的 layer4_half)决定,一份 half 可以喂好几次矩阵乘。
另有两样是为了少搬字节:matmul 的 split(长 K、输出块很少时把 K 拆成几段并行算)和 linear(矩阵乘的结果在寄存器里
加 bias、残差、过 relu 再写出,见 half.metal 的 epilogue 一节)。
反向用的三样(见 half.metal 的「反向的按列求和」一节):column_sum(和 layer3_blas.column_sum 逐位相同,只是读得快,
最后一轮可以顺手乘梯度缩放的 1/S)、linear_grad(Linear 反向的第一遍:relu 掩码、转 half、db 的第一轮一遍做完)、
layer_norm_backward(dγ、dβ 不经过写出的 dy·x̂)。
注意力合成一个节点(第 5 版,第 4 层的 layer4_half.attention)用的几样,见文件最后一节和 half.metal 的最后几节:
attention_scores / attention_mix(直接在 [B·T × C] 排布上按头取子矩阵的批量矩阵乘,不拆头并头)、causal_softmax /
causal_softmax_backward / layer_norm(和 layer3_transformer 的同名函数逐位相同,另写或只写 half)、attention_softmax /
attention_softmax_backward(打分并进 softmax)、to_half_x4、linear_x3、matmul_nt_sum3(几次合成一次 launch);
linear 的 float_out = False、matmul 的 half_out = True 是只写 half 的两种。
少发 launch(第 6 版,第 4 层的 COLSUM_ONE_LAUNCH、BATCH_NODE_GRADS):column_sum、linear_grad、layer_norm_backward 的
once = True(按列求和的几轮一次 launch 做完,段数 2 到 16 时;见 _make_once_plan),column_sum_x4、linear_grad_x4(形状相同的
最多 4 份一次 launch)。都和原来的做法逐位相同。
只存 half 的中间量(第 7 版,第 4 层的 HALF_P、FUSE_MLP、HALF_DC、HALF_DQKV):column_sum_half / column_sum_half_x4(按列加只存 half
的梯度)、linear_grad 的 y_half(掩码读 half 的输出)、matmul 的 relu_y16(dc 在 epilogue 里套掩码、只写 half)、linear 带 relu 的
float_out = False、attention_mix 的 trans_a 加 half_out、两个 softmax 反向的 y_half。每个函数本身和「把 half 转回 float 再用原来的
函数」逐位相同;第 4 层用它们时,结果和不合并时差在 half 的那次舍入(见 layer4_half 的模块说明)。
输出照常 rt.malloc;它会复用缓存里的旧 buffer(见第 2 层的 empty_cache),所以每个函数都把输出整块写满。
"""
import numpy as np

from . import layer2_runtime as rt
from .layer3_blas import _BLOCK, _SIMDGROUPS_4, _blocks, _kernel as _kernel_default, _need

_PASS_BLOCK = 128   # 按列求和这几个 kernel 每个 threadgroup 的线程数(依据见 half.metal 的「反向的按列求和」)
_ONCE_MIN_GROUPS = 16       # 按列求和一次做完(*_once)时,每组列数取到 threadgroup 至少有这么多个为止(依据见 _once_plan)
_ONCE_MAX_SEGMENTS = 256    # 段数超过它,旧做法要三轮,一次做完的加法顺序不一样(见 half.metal 的「按列求和一次做完」)
ONCE_SEGMENT_LIMIT = 16     # 段数超过它时一次做完反而慢,退回两轮(依据见 _once_plan);和上一个不同,这个只管快慢、不管对错


_kernels = {}   # (文件名, kernel 名) → Kernel。第 2 层本来就缓存,这里再记一份,省掉每次 launch 前两层查找(第 6 版,主机端开销)


def _kernel(filename, name):
    kernel = _kernels.get((filename, name))
    if kernel is None:
        kernel = _kernels[filename, name] = rt.load_module(filename, rt.LANGUAGE_VERSION_4_0).kernel(name)
    return kernel


_plans = {}   # _once_plan 的结果,按 (kernel 名, rows, cols, ONCE_SEGMENT_LIMIT) 记下(每步训练同样的形状要问二十来次)


def _once_plan(name, rows, cols):
    """按列求和一次做完怎么发,见 _make_once_plan;同样的问题只算一次。"""
    key = (name, rows, cols, ONCE_SEGMENT_LIMIT)
    if key not in _plans:
        _plans[key] = _make_once_plan(name, rows, cols)
    return _plans[key]


def _make_once_plan(name, rows, cols):
    """按列求和一次做完(half.metal 的 *_once)怎么发:返回 (kernel, 每组列数 cpt, 每组线程数, threadgroup 个数);
    只有 1 段(旧做法本来就一次 launch)、段数超过 _ONCE_MAX_SEGMENTS 或 ONCE_SEGMENT_LIMIT、或者一组放不下全部段时返回
    None,调用方退回旧做法。
    每组的列数 cpt:从 32、16、8、4 里取最大的、而且 threadgroup 还有至少 _ONCE_MIN_GROUPS 个的那个(一组的线程数 = 段数 × cpt
    不超过上限);都不够 16 组(列很少)时取 4。cpt 大,一个 SIMD-group 读同一行连续的字节多;threadgroup 少了又喂不饱 GPU。
    2026-12-04 在 M5 Max 上量(同一个 command buffer 里连录 40 次,GPU 时间 / 40,「两轮」是第一轮加第二轮两次 launch,µs):
      4096 行(16 段)× 128 列:linear_grad 两轮 29.0,cpt 32 / 16 / 8 / 4 是 10.8 / 8.8 / 9.2 / 9.9;× 512 列:18.5 对 17.9 / 20.5 /
      21.2 / 26.7;× 81 列:7.8 对 16.8 / 12.5 / 11.1 / 10.7。8192 行(32 段)× 192 列:14.3 对 19.7 / 16.0 / 15.4 / 27.3;× 768 列
      的 linear_grad_relu:163.7 对 155.1 / 174.4 / 187.1 / 206.0。
    为什么段数多了退回(ONCE_SEGMENT_LIMIT = 16,也就是 4096 行以内):一组要装下一列的全部段,段数 × cpt 又不能超过 1024,
    段数一多,要么 cpt 小(读的连续字节少),要么 threadgroup 少。段数 64(大配置的 16384 行)时 cpt 最大 16,宽的明显慢:
    16384 × 1536 的 linear_grad_relu 两轮 728.8,一次做完 777.9;× 384 列 158.6 对 178.1;81 列 23.5 对 44.4。段数 32(中配置的
    8192 行)时单个 kernel 互有快慢(见上),但中配置受 GPU 限制,省下的 launch 不顶用:训练一步逐 kernel 量(每次 launch 一个
    command buffer),这几个 kernel 合计 1.396 → 1.438 ms,端到端 105.8 → 104.5 步/秒(各 7 轮的中位数)。小配置(16 段)
    受 launch 次数限制,一步少 33 次 launch,GPU 时间也少(两轮的 linear_grad 本来就慢),所以只给段数 ≤ 16 的用。"""
    segments = _blocks(rows)
    if segments == 1 or segments > min(_ONCE_MAX_SEGMENTS, ONCE_SEGMENT_LIMIT):
        return None
    kernel = _kernel("half.metal", name)
    cap = min(kernel.max_threads_per_block, 1024)   # 1024 是 kernel 里 threadgroup 数组的长度
    if segments > cap:
        return None
    fits = [c for c in (32, 16, 8, 4, 2, 1) if segments * c <= cap]
    cpt = next((c for c in fits if _blocks(cols, c) >= _ONCE_MIN_GROUPS), min(4, fits[0]))
    return kernel, cpt, segments * cpt, _blocks(cols, cpt)


def to_half(x, n):
    """float32 的 x[n] 转成 half(2n 字节),返回新的 buffer:舍入到最近、一样近取偶;绝对值 ≥ 65520 的变 ±inf,
    很小的变成非规格化数或 0(见 matmul_mpp.metal 的 float_to_half)。
    cuBLAS 没有对应的函数;CUDA 里逐元素是 __float2half(cuda_fp16.h),PyTorch 是 x.half()。"""
    _need(x, n, "x")
    out = rt.malloc(2 * n)
    _kernel("matmul_mpp.metal", "float_to_half").launch(_blocks(n), _BLOCK, np.uint32(n), x, out)
    return out


def to_half_x4(xs, n):
    """四块各 n 个 float32 一次转成 half,返回四块新的 buffer,和分别 to_half 逐位相同(half.metal 的 float_to_half_x4)。
    注意力节点的四个权重(layer4_half 的 FUSE_QKV)用它:四次 launch 变一次。"""
    if len(xs) != 4:
        raise ValueError(f"to_half_x4 要正好四块,收到 {len(xs)} 块")
    for i, x in enumerate(xs):
        _need(x, n, f"x{i}")
    outs = [rt.malloc(2 * n) for _ in range(4)]
    _kernel("half.metal", "float_to_half_x4").launch(_blocks(4 * n), _BLOCK, np.uint32(n), *xs, *outs)
    return outs


def scale(x, n, s):
    """s·x(float32 [n]),返回新的 buffer。对应 cublasSscal(handle, n, &alpha, x, 1),它原地改 x,这里输出到新 buffer。"""
    _need(x, n, "x")
    out = rt.malloc(4 * n)
    _kernel("half.metal", "scale").launch(_blocks(n), _BLOCK, np.uint32(n), np.float32(s), x, out)
    return out


def column_sum(x, rows, cols, scale=1.0, fast=True, once=False):
    """每一列的和乘 scale,返回新的 [cols](x 是 float32 [rows×cols])。和 layer3_blas.column_sum 同样分段(每列 256 行一段)、
    同样一轮轮做到只剩一段、同样的加法顺序,所以 scale = 1 时两者逐位相同;kernel(half.metal 的 column_sum_scale)每次先把
    16 行读进寄存器再按顺序加,读的延迟藏得住,行少列少时快好几倍(4096 行 × 128 列的第一轮 118 µs → 9 µs 左右)。
    scale 只乘在最后一轮(段数 = 1 的那一轮):加完再乘,和「column_sum 之后再 scale()」是同一个乘法,逐位相同。梯度缩放
    除回去(1/LOSS_SCALE)用它,省掉单独的那次 scale。fast = False 时,除了要乘 scale 的最后一轮,其余各轮改用 layer3_blas 的
    column_sum kernel(结果一样;量速度时把「读得快」这一项单独关掉用)。
    once = True 时,段数在 2 到 256 之间的一次 launch 做完(half.metal 的 column_sum_once:一个 threadgroup 管几列的全部段,
    第二轮在 threadgroup 内存里加),结果和一轮轮做逐位相同;1 段本来就一次,段数更多的照旧一轮轮做(见 _once_plan)。
    对应 cuDNN 的 cudnnReduceTensor(加法归约),它算 C = alpha·reduce(A) + beta·C,scale 就是 alpha、beta = 0。"""
    _need(x, rows * cols, "x")
    plan = _once_plan("column_sum_once", rows, cols) if once else None
    if plan is not None:
        kernel, cpt, threads, groups = plan
        out = rt.malloc(4 * cols)
        kernel.launch(groups, threads, np.uint32(rows), np.uint32(cols), np.uint32(cpt), np.float32(scale), x, out)
        return out
    while True:
        segments = _blocks(rows)
        last = segments == 1
        out = rt.malloc(4 * segments * cols)
        if fast or (last and scale != 1.0):
            _kernel("half.metal", "column_sum_scale").launch(
                _blocks(segments * cols, _PASS_BLOCK), _PASS_BLOCK, np.uint32(rows), np.uint32(cols),
                np.float32(scale if last else 1.0), x, out)
        else:
            _kernel_default("bias.metal", "column_sum").launch(
                _blocks(segments * cols), _BLOCK, np.uint32(rows), np.uint32(cols), x, out)
        if last:
            return out
        x, rows = out, segments


def column_sum_half(x16, rows, cols, scale=1.0, once=False):
    """只存 half 的 x16[rows×cols] 每一列的和乘 scale,返回新的 float [cols](第 7 版)。读进来先转成 float(精确),分段、加法顺序、
    scale 只乘在最后一轮都和 column_sum 一样,所以结果和「把 x16 转回 float、再 column_sum(…, scale)」逐位相同;第一轮是
    half.metal 的 column_sum_h16(once 而且段数 2 到 ONCE_SEGMENT_LIMIT 时是 column_sum_h16_once,一次做完),后面几轮照旧是
    column_sum_scale。第 4 层的 HALF_DC、HALF_DQKV 用它求 fc、q、k、v 的 bias 梯度:梯度只存了 half,bias 梯度就由舍入成 half 的
    梯度求和(不合并时是由 float 的梯度求和,两者差在每项的那次舍入,见 layer4_half 的模块说明)。
    对应 cuDNN 的 cudnnReduceTensor(A 取 CUDNN_DATA_HALF、C 取 float 的组合这次没有对着文档核,不写原文)。"""
    _need_half(x16, rows * cols, "x16")
    plan = _once_plan("column_sum_h16_once", rows, cols) if once else None
    if plan is not None:
        kernel, cpt, threads, groups = plan
        out = rt.malloc(4 * cols)
        kernel.launch(groups, threads, np.uint32(rows), np.uint32(cols), np.uint32(cpt), np.float32(scale), x16, out)
        return out
    segments = _blocks(rows)
    last = segments == 1
    part = rt.malloc(4 * segments * cols)
    _kernel("half.metal", "column_sum_h16").launch(_blocks(segments * cols, _PASS_BLOCK), _PASS_BLOCK, np.uint32(rows),
                                                   np.uint32(cols), np.float32(scale if last else 1.0), x16, part)
    return part if last else column_sum(part, segments, cols, scale)


def column_sum_half_x4(xs16, rows, cols, scales, once=False):
    """最多 4 份形状相同的 column_sum_half 一起做(第 7 版,注意力节点里 v、k、q 三个 bias 的梯度,第 4 层的 HALF_DQKV 连同
    BATCH_NODE_GRADS):返回 [column_sum_half(xs16[i], rows, cols, scales[i], once)],逐位相同;第一轮一次 launch
    (column_sum_h16_x4,once 而且段数合适时是 column_sum_h16_once_x4、直接出结果),后面几轮也是几份一起(column_sum_x4)。"""
    if len(scales) != len(xs16):
        raise ValueError(f"{len(xs16)} 份输入配了 {len(scales)} 个 scale")
    for i, x in enumerate(xs16):
        _need_half(x, rows * cols, f"第 {i} 份输入")
    count = len(xs16)
    scales = [float(s) for s in scales]
    plan = _once_plan("column_sum_h16_once_x4", rows, cols) if once else None
    if plan is not None:
        kernel, cpt, threads, groups = plan
        outs = [rt.malloc(4 * cols) for _ in range(count)]
        kernel.launch((groups, 1, count), threads, np.uint32(rows), np.uint32(cols), np.uint32(count),
                      *(np.float32(s) for s in _four(scales, "scale")), np.uint32(cpt), *_four(xs16, "输入"), *_four(outs, "输出"))
        return outs
    segments = _blocks(rows)
    parts = [rt.malloc(4 * segments * cols) for _ in range(count)]
    _kernel("half.metal", "column_sum_h16_x4").launch(
        (_blocks(segments * cols, _PASS_BLOCK), 1, count), _PASS_BLOCK, np.uint32(rows), np.uint32(cols), np.uint32(count),
        *(np.float32(s if segments == 1 else 1.0) for s in _four(scales, "scale")), *_four(xs16, "输入"), *_four(parts, "输出"))
    return parts if segments == 1 else column_sum_x4(parts, segments, cols, scales)


def linear_grad(grad, M, N, y=None, write_gz=False, scale=1.0, fast=True, once=False, y_half=False):
    """Linear 反向的第一遍,一次 launch 读一遍 grad(和 y):返回 (g16, gz, db)。
    * gz = grad·[y > 0](给了 y 时,y 是前向的输出,relu 的掩码),否则就是 grad;y_half 时 y 是只存了 half 的输出(第 7 版,
      MLP 节点里 fc 的输出),掩码是 half(y) > 0(linear_grad_relu16*;和把 y16 转回 float 再用 float 版逐位相同);
    * g16 是 gz 的 half 副本(和 to_half(gz) 逐位相同),给 dx = gz·Wᵀ、dW = xᵀ·gz 两个矩阵乘;
    * db = gz 按列求和乘 scale(和 column_sum(gz, M, N, scale) 逐位相同:第一轮就在这一遍里,后面几轮照旧);
    * write_gz 时另写一份 float 的 gz 返回(残差那一路要它,而且带 relu 时它不是 grad 本身),否则 gz 返回 None。
    不并的话是 relu_backward、to_half、column_sum 三个 kernel,gz 写一遍、读两遍(见 half.metal 的「反向的按列求和」)。
    once = True 时 db 的后几轮也并进这一次 launch(linear_grad*_once,条件和做法见 column_sum 的 once),结果逐位相同。
    对应:cuBLASLt 的 epilogue CUBLASLT_EPILOGUE_DRELU_BGRAD 也是一次出 relu 的梯度和 bias 的梯度(cuBLAS 13.5 文档:
    "Apply independently ReLu and Bias gradient to matmul output",bias 梯度写进 CUBLASLT_MATMUL_DESC_BIAS_POINTER
    那块),但它挂在一次矩阵乘的输出上,掩码要另给一个输入(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER);这里是矩阵乘
    之前单独一遍,掩码用前向的输出。文档没写它的 bias 梯度是按掩码之前还是之后的值求的,这里是之后(db 本来就该这样)。"""
    _need(grad, M * N, "grad")
    if y is not None:
        (_need_half if y_half else _need)(y, M * N, "y")
    if write_gz and y is None:
        raise ValueError("不带 relu 时 gz 就是 grad 本身,不用另写")
    if y_half and (y is None or write_gz):
        raise ValueError("y_half 只做了带 relu、不写 gz 的那一种")
    segments = _blocks(M)
    g16 = rt.malloc(2 * M * N)
    gz = rt.malloc(4 * M * N) if write_gz else None
    name = "linear_grad" + ("_relu16" if y_half else "_relu" * (y is not None)) + "_gz" * write_gz
    plan = _once_plan(name + "_once", M, N) if once else None
    part = rt.malloc(4 * (N if plan is not None else segments * N))
    args = [grad] + ([y] if y is not None else []) + [g16] + ([gz] if write_gz else []) + [part]
    if plan is not None:
        kernel, cpt, threads, groups = plan
        kernel.launch(groups, threads, np.uint32(M), np.uint32(N), np.uint32(cpt), np.float32(scale), *args)
        return g16, gz, part
    _kernel("half.metal", name).launch(_blocks(segments * N, _PASS_BLOCK), _PASS_BLOCK, np.uint32(M), np.uint32(N),
                                       np.float32(scale if segments == 1 else 1.0), *args)
    db = part if segments == 1 else column_sum(part, segments, N, scale, fast)
    return g16, gz, db


def _four(bufs, what):
    """*_x4 kernel 的四个槽:1 到 4 块 buffer,不满 4 块时用最后一块补上(kernel 靠 count 不碰它们)。"""
    if not 1 <= len(bufs) <= 4:
        raise ValueError(f"{what} 要 1 到 4 份,收到 {len(bufs)} 份")
    return list(bufs) + [bufs[-1]] * (4 - len(bufs))


def column_sum_x4(xs, rows, cols, scales):
    """最多 4 份形状相同的按列求和一起做:返回 [column_sum(xs[i], rows, cols, scales[i])],每份和单独调 column_sum(fast = True)
    逐位相同,只是每一轮所有份一次 launch(half.metal 的 column_sum_scale_x4,grid 第三维是第几份)。注意力节点里四个权重
    拆 K 之后的相加(rows = 8,一轮)用它,第 4 层的 BATCH_NODE_GRADS。单份的对照见 column_sum(cudnnReduceTensor,它一次
    归约一个张量);几个张量一次 launch 归约的 cuDNN / cuBLAS 调用,这次没有去文档里找,不写对照。"""
    if len(scales) != len(xs):
        raise ValueError(f"{len(xs)} 份输入配了 {len(scales)} 个 scale")
    for i, x in enumerate(xs):
        _need(x, rows * cols, f"第 {i} 份输入")
    count = len(xs)
    scales = [float(s) for s in scales]
    kernel = _kernel("half.metal", "column_sum_scale_x4")
    while True:
        segments = _blocks(rows)
        last = segments == 1
        outs = [rt.malloc(4 * segments * cols) for _ in range(count)]
        kernel.launch((_blocks(segments * cols, _PASS_BLOCK), 1, count), _PASS_BLOCK, np.uint32(rows), np.uint32(cols),
                      np.uint32(count), *(np.float32(s if last else 1.0) for s in _four(scales, "scale")),
                      *_four(xs, "输入"), *_four(outs, "输出"))
        if last:
            return outs
        xs, rows = outs, segments


def linear_grad_x4(grads, M, N, scales, once=False):
    """最多 4 个(不带 relu、不写 gz 的)Linear 反向的第一遍一起做:grads 是几块形状相同的 float [M×N],返回
    [(g16, db)],每份和单独调 linear_grad(grads[i], M, N, scale=scales[i], once=once)(fast = True)逐位相同。
    第一遍一次 launch(half.metal 的 linear_grad_x4;once 而且段数合适时是 linear_grad_once_x4,db 直接是最终结果),
    后面几轮也是几份一起(column_sum_x4)。注意力节点里 v、k、q 三个 Linear 的 db 用它,第 4 层的 BATCH_NODE_GRADS。
    单份的对照见 linear_grad;几份一次的 cuBLASLt 写法这次没有去文档里找,不写对照。"""
    if len(scales) != len(grads):
        raise ValueError(f"{len(grads)} 份梯度配了 {len(scales)} 个 scale")
    for i, g in enumerate(grads):
        _need(g, M * N, f"第 {i} 份 grad")
    count = len(grads)
    scales = [float(s) for s in scales]
    segments = _blocks(M)
    g16s = [rt.malloc(2 * M * N) for _ in range(count)]
    plan = _once_plan("linear_grad_once_x4", M, N) if once else None
    if plan is not None:
        kernel, cpt, threads, groups = plan
        dbs = [rt.malloc(4 * N) for _ in range(count)]
        kernel.launch((groups, 1, count), threads, np.uint32(M), np.uint32(N), np.uint32(count),
                      *(np.float32(s) for s in _four(scales, "scale")), np.uint32(cpt),
                      *_four(grads, "grad"), *_four(g16s, "g16"), *_four(dbs, "db"))
        return list(zip(g16s, dbs))
    parts = [rt.malloc(4 * segments * N) for _ in range(count)]
    _kernel("half.metal", "linear_grad_x4").launch(
        (_blocks(segments * N, _PASS_BLOCK), 1, count), _PASS_BLOCK, np.uint32(M), np.uint32(N), np.uint32(count),
        *(np.float32(s if segments == 1 else 1.0) for s in _four(scales, "scale")),
        *_four(grads, "grad"), *_four(g16s, "g16"), *_four(parts, "part"))
    dbs = parts if segments == 1 else column_sum_x4(parts, segments, N, scales)
    return list(zip(g16s, dbs))


def layer_norm_backward(x, gamma, mean, rstd, dy, rows, cols, scale_gamma=1.0, scale_beta=1.0, fuse=True, fast=True,
                        residual=None, once=False):
    """layer3_transformer.layer_norm_backward 的 half 路径版本,返回新的 (dx, dγ·scale_gamma, dβ·scale_beta),三样都和那边
    (再各自 scale)逐位相同。fuse 时 dx 由 layernorm_backward_dx 算(不写 dy·x̂),dγ、dβ 的第一轮由 layernorm_param_grads
    一遍读 x、dy 现算(见 half.metal),后面几轮用上面的 column_sum;不 fuse 时照旧写出 dy·x̂,再两次 column_sum。
    scale_* 乘在各自求和的最后一轮(梯度缩放除回去)。给了 residual(float32 [rows×cols])时 dx 返回的是 residual + dx,
    在同一个 kernel 里加(和 layer3_blas.add(residual, dx) 逐位相同)。once = True 时 dγ、dβ 的后几轮并进第一轮那次 launch
    (fuse 时是 layernorm_param_grads_once;不 fuse 时交给 column_sum 的 once),结果逐位相同。
    PyTorch:aten 的 native_layer_norm_backward。"""
    for buf, count, what in [(x, rows * cols, "x"), (gamma, cols, "gamma"), (mean, rows, "mean"),
                             (rstd, rows, "rstd"), (dy, rows * cols, "dy")]:
        _need(buf, count, what)
    if residual is not None:
        _need(residual, rows * cols, "residual")
    res = [] if residual is None else [residual]
    dx = rt.malloc(4 * rows * cols)
    if not fuse:
        dy_xhat = rt.malloc(4 * rows * cols)
        if residual is None:
            kernel = _kernel_default("layernorm.metal", "layernorm_backward")
        else:
            kernel = _kernel("half.metal", "layernorm_backward_res")
        kernel.launch(_blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols), x, gamma, mean, rstd, dy, *res, dx, dy_xhat)
        return (dx, column_sum(dy_xhat, rows, cols, scale_gamma, fast, once), column_sum(dy, rows, cols, scale_beta, fast, once))
    _kernel("half.metal", "layernorm_backward_dx" + "_res" * (residual is not None)).launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols), x, gamma, mean, rstd, dy, *res, dx)
    plan = _once_plan("layernorm_param_grads_once", rows, cols) if once else None
    if plan is not None:
        kernel, cpt, threads, groups = plan
        dgamma, dbeta = rt.malloc(4 * cols), rt.malloc(4 * cols)
        kernel.launch(groups, threads, np.uint32(rows), np.uint32(cols), np.uint32(cpt), np.float32(scale_gamma),
                      np.float32(scale_beta), x, mean, rstd, dy, dgamma, dbeta)
        return dx, dgamma, dbeta
    segments = _blocks(rows)
    one = segments == 1
    part_g, part_b = rt.malloc(4 * segments * cols), rt.malloc(4 * segments * cols)
    _kernel("half.metal", "layernorm_param_grads").launch(
        _blocks(segments * cols, _PASS_BLOCK), _PASS_BLOCK, np.uint32(rows), np.uint32(cols),
        np.float32(scale_gamma if one else 1.0), np.float32(scale_beta if one else 1.0), x, mean, rstd, dy, part_g, part_b)
    if one:
        return dx, part_g, part_b
    return dx, column_sum(part_g, segments, cols, scale_gamma, fast), column_sum(part_b, segments, cols, scale_beta, fast)


def _need_half(buf, count, what):
    if buf.nbytes < 2 * count:   # half 每个元素 2 字节;_need 按 4 字节查,这里自己查
        raise ValueError(f"{what} 应该有 {count} 个 half({2 * count} 字节),这块 buffer 只有 {buf.nbytes} 字节")


def matmul(a, b, batch, M, N, K, trans_a=False, trans_b=False, split=1, scale=1.0, fast=True, residual=None, half_out=False,
           relu_y16=None):
    """一批矩阵乘 C[g] = op(A[g])·op(B[g]),g = 0 … batch-1。A、B 是 half(to_half 转好的),返回新的 float32
    [batch×M×N]。op(A) 是 M×K:trans_a 时 A 的每组存成 K×M,取它的转置;B 同理。各组紧挨着存,和
    layer3_transformer.bmm 一样;batch = 1 就是普通的矩阵乘。转置不搬数据,交给 matmul2d 的转置标志(见 half.metal)。

    对应 cublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, &alpha, A, Atype, lda, strideA, B, Btype, ldb,
    strideB, &beta, C, Ctype, ldc, strideC, batchCount, computeType, algo),Atype = Btype = CUDA_R_16F,
    Ctype = CUDA_R_32F,computeType = CUBLAS_COMPUTE_32F(batch = 1 时是 cublasGemmEx)。行主序的换算照
    layer3_transformer.bmm:A、B 对调,m、n 对调,lda = trans_a ? M : K,ldb = trans_b ? K : N:

        cublasGemmStridedBatchedEx(handle, opB, opA, N, M, K, &one, d_B, CUDA_R_16F, ldb, K * N, d_A, CUDA_R_16F, lda,
                                   M * K, &zero, d_C, CUDA_R_32F, N, M * N, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);

    split > 1 是「拆 K」:只用于 batch = 1、trans_a、不 trans_b(反向的 dB = Aᵀ·dC 就是这个形状),K 要能被 split 整除。
    这时 A 存成 K×M、B 存成 K×N,沿 K 切成 split 段,每段正好是两者连续的 K/split 行,所以直接当成一批 split 个矩阵乘
    (不拷贝)算出 [split × M × N] 的部分和,再用 column_sum(rows = split)加起来。为什么:Linear 的 dW 输出只有
    in×out(GPT 里 128×128 到 384×1536,4 到 144 个 64×64 的块),K = B·T 却有 4096 到 16384,一块一个 threadgroup
    喂不饱 GPU;拆成 8 段就有 8 倍的 threadgroup。代价是多一次 launch、多写读一块 split·M·N 的部分和,段数大了求和
    反而比省下的多(以前试过拆成 64 段以上,收益被求和吃掉,撤回过)。求和的顺序变了:结果和不拆的在末位上不同,
    仍在 K 项求和的 γ_K 误差界里(任何加法顺序都是)。cuBLASLt 里这是算法配置的一项:CUBLASLT_ALGO_CONFIG_SPLITK_NUM
    (文档:"SPLITK_NUM parts of matrix multiplication will be computed in parallel")配 CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
    (中间结果按计算类型存在 workspace 里,另一步再加起来;这里计算类型和输出都是 float32)。拆不拆由调用方决定。
    拆的时候 scale 乘在相加的那一步(结果是 scale·C,梯度缩放除回去用,见 column_sum);fast = False 时相加用
    layer3_blas 的 column_sum(结果一样,量速度、对比用)。不拆时这两个参数不起作用,scale 必须是 1。

    residual(float32 [M×N])只用于 batch = 1、不 trans_a、trans_b(Linear 反向的 dx = dC·Wᵀ):返回 residual + C,
    在矩阵乘的 epilogue 里加(half.metal 的 matmul_half_nt_res),和 layer3_blas.add(residual, C) 逐位相同。
    对应 cuBLAS 的 gemm 取 beta = 1、C 事先放 residual(cublas<t>gemm 的文档:C = α·op(A)·op(B) + β·C;cuBLAS 原地
    写回 C,这里写到新 buffer)。

    half_out 同样只用于 batch = 1、不 trans_a、trans_b、不带 residual、不拆 K:不写 float,返回新的 half [M×N] = half(A·Bᵀ)
    (half.metal 的 matmul_half_nt_h16only,和写出 float 再 to_half 逐位相同)。注意力节点里输出投影的反向 dx 只喂给后面的
    矩阵乘,用它。(cuBLAS 里 C 取 half 的组合这次没有对着文档核,不写对照。)
    relu_y16(第 7 版,只和 half_out 一起用):写之前再套 relu 的掩码,返回 half(relu_y16 > 0 ? A·Bᵀ : 0)(half.metal 的
    matmul_half_nt_relu16_h16only),relu_y16 是 M×N 的 half(MLP 节点里 fc 只写 half 的输出)。和「写出 float、再
    linear_grad(…, y=relu_y16, y_half=True) 的 g16」逐位相同。第 4 层的 HALF_DC 用它算 MLP 反向里的 dc:不写 float 的那一块。
    (cuBLASLt 的 CUBLASLT_EPILOGUE_DRELU 也是在矩阵乘的输出上套 relu 的掩码,掩码另给一个输入;它输出的类型这次没有对着文档核。)
    """
    _need_half(a, batch * M * K, "A")
    _need_half(b, batch * K * N, "B")
    if relu_y16 is not None and not half_out:
        raise ValueError("relu_y16 只和 half_out 一起用")
    if half_out:
        if batch != 1 or trans_a or not trans_b or split != 1 or residual is not None:
            raise ValueError(f"只写 half 只支持 batch = 1、不 trans_a、trans_b、不拆 K、不带 residual,收到 batch {batch}、"
                             f"trans_a {trans_a}、trans_b {trans_b}、段数 {split}、residual {residual is not None}")
        c16 = rt.malloc(2 * M * N)
        if relu_y16 is not None:
            _need_half(relu_y16, M * N, "relu_y16")
            _kernel("half.metal", "matmul_half_nt_relu16_h16only").launch(
                (_blocks(N, 64), _blocks(M, 64)), _SIMDGROUPS_4, np.uint32(M), np.uint32(N), np.uint32(K), a, b, relu_y16, c16)
            return c16
        _kernel("half.metal", "matmul_half_nt_h16only").launch((_blocks(N, 64), _blocks(M, 64)), _SIMDGROUPS_4,
                                                               np.uint32(M), np.uint32(N), np.uint32(K), a, b, c16)
        return c16
    if residual is not None:
        if batch != 1 or trans_a or not trans_b or split != 1:
            raise ValueError(f"带 residual 只支持 batch = 1、不 trans_a、trans_b、不拆 K,收到 batch {batch}、"
                             f"trans_a {trans_a}、trans_b {trans_b}、段数 {split}")
        _need(residual, M * N, "residual")
        c = rt.malloc(4 * M * N)
        _kernel("half.metal", "matmul_half_nt_res").launch((_blocks(N, 64), _blocks(M, 64)), _SIMDGROUPS_4,
                                                           np.uint32(M), np.uint32(N), np.uint32(K), a, b, residual, c)
        return c
    if split > 1:
        if batch != 1 or not trans_a or trans_b or K % split:
            raise ValueError(f"拆 K 只支持 batch = 1、trans_a、不 trans_b、K 被段数整除,收到 batch {batch}、"
                             f"trans_a {trans_a}、trans_b {trans_b}、K {K}、段数 {split}")
        parts = matmul(a, b, split, M, N, K // split, trans_a=True)   # 第 g 组 = A、B 的第 g 段行
        return column_sum(parts, split, M * N, scale, fast)
    if scale != 1.0:
        raise ValueError("不拆 K 时 matmul 不带缩放,另外调 scale")
    c = rt.malloc(4 * batch * M * N)
    name = "matmul_half_" + "nt"[trans_a] + "nt"[trans_b]
    # 每组 128 个线程(4 个 SIMD-group):少发不报错,静默算错,见 half.metal
    _kernel("half.metal", name).launch((_blocks(N, 64), _blocks(M, 64), batch), _SIMDGROUPS_4,
                                       np.uint32(batch), np.uint32(M), np.uint32(N), np.uint32(K), a, b, c)
    return c


def linear(a, b, M, N, K, bias=None, residual=None, relu=False, half_out=False, float_out=True):
    """C = act(A·B + bias + residual),一次 launch:A 是 M×K、B 是 K×N 的 half;bias 是 float32 [N],广播到每一行;
    residual 是 float32 [M×N];relu 时 act 是 max(·, 0)(relu 在残差之后)。bias、residual 给 None 就不加。返回
    (C, C16):C 是新的 float32 [M×N];half_out 时 C16 是同时写出的 C 的 half 副本(和 to_half(C) 逐位相同),否则 None。
    矩阵乘的结果在寄存器里加完、过完 relu 才写出(matmul2d 的 epilogue,见 half.metal),和「matmul、add_bias、加残差、
    relu、to_half」一步步做逐位相同,只是激活只写一遍、不读回来。

    对应 cuBLASLt 的 cublasLtMatmul(它算 D = alpha*(A*B) + beta*(C),C、D 可以是两块):bias 是 CUBLASLT_EPILOGUE_BIAS
    (bias 由 CUBLASLT_MATMUL_DESC_BIAS_POINTER 给),bias 加 relu 是 CUBLASLT_EPILOGUE_RELU_BIAS,残差是 beta = 1、C 传残差。
    行主序照 matmul 的换算 A、B 对调,cuBLAS 的 D 是这里 C 的转置,文档说 bias 的长度等于「D 的行数」,也就是这里的 N。
    文档没写 beta·C 和 bias、relu 的先后;C16 在 cuBLASLt 里没找到对应。

    float_out = False 时不写 float 的 C,只写 C16,返回 (None, C16):注意力节点里 q、k、v 的 Linear(结果只喂给矩阵乘)用,
    kernel 是 linear_half_bias_h16only;第 7 版另有带 relu 的 linear_half_bias_relu_h16only(MLP 节点里 fc 的前向,结果只喂给
    out 的矩阵乘、反向的掩码也读这份 half)。只做了这两种(带 bias、不带残差),别的组合报错。"""
    _need_half(a, M * K, "A")
    _need_half(b, K * N, "B")
    if bias is not None:
        _need(bias, N, "bias")
    if residual is not None:
        _need(residual, M * N, "residual")
    if not float_out:
        if bias is None or residual is not None:
            raise ValueError("只写 half 的 linear 只做了带 bias、不带残差的两种(过不过 relu)")
        c16 = rt.malloc(2 * M * N)
        _kernel("half.metal", "linear_half_bias" + "_relu" * relu + "_h16only").launch(
            (_blocks(N, 64), _blocks(M, 64)), _SIMDGROUPS_4, np.uint32(M), np.uint32(N), np.uint32(K), a, b, bias, c16)
        return None, c16
    c = rt.malloc(4 * M * N)
    c16 = rt.malloc(2 * M * N) if half_out else None
    name = "linear_half" + "_bias" * (bias is not None) + "_res" * (residual is not None) + "_relu" * relu + "_h16" * half_out
    args = [a, b] + [x for x in (bias, residual) if x is not None] + [c] + ([c16] if half_out else [])
    # 每组 128 个线程(4 个 SIMD-group),和 matmul 一样
    _kernel("half.metal", name).launch((_blocks(N, 64), _blocks(M, 64)), _SIMDGROUPS_4,
                                       np.uint32(M), np.uint32(N), np.uint32(K), *args)
    return c, c16


def linear_x3(a, bs, biases, M, N, K):
    """同一个 A(half,M×K)乘三套 (B, bias):返回三块新的 half [M×N],第 i 块 = half(A·B_i + bias_i),和分别调
    linear(a, B_i, …, bias=bias_i, float_out=False) 逐位相同,只发一次 launch(half.metal 的 linear_half_bias_h16only_x3,
    grid 的第三维是第几套)。注意力节点的 q、k、v(layer4_half 的 FUSE_QKV)用它。主机端最接近的是带指针数组的批量 GEMM
    (见 attention_scores),三组的 A 指针相同;bias 和只写 half 的 epilogue 没有对照。"""
    if len(bs) != 3 or len(biases) != 3:
        raise ValueError("linear_x3 要正好三套 B 和 bias")
    _need_half(a, M * K, "A")
    for i, (b, bias) in enumerate(zip(bs, biases)):
        _need_half(b, K * N, f"B{i}")
        _need(bias, N, f"bias{i}")
    outs = [rt.malloc(2 * M * N) for _ in range(3)]
    _kernel("half.metal", "linear_half_bias_h16only_x3").launch((_blocks(N, 64), _blocks(M, 64), 3), _SIMDGROUPS_4,
                                                                np.uint32(M), np.uint32(N), np.uint32(K), a, *bs, *biases, *outs)
    return outs


# ---------------------------------------------------------------- 注意力合成一个节点要的几样(见 half.metal 最后一节)

def _heads(batch, heads, T, D):
    """注意力的几个函数共用的检查:返回 (组数 n = B·H, 每行的宽 C = H·D)。"""
    if min(batch, heads, T, D) < 1:
        raise ValueError(f"batch {batch}、heads {heads}、T {T}、D {D} 都要至少是 1")
    return batch * heads, heads * D


def attention_scores(a, b, batch, heads, T, D):
    """n = B·H 组 C_g = A_g·B_gᵀ:A、B 是 half 的 [B·T × C](C = H·D,q、k 的 Linear 写出的排布,不拆头),第 g = b·H + h 组
    是从第 b·T 行、第 h·D 列起的 T 行 D 列(行距 C),直接在这个排布上取,不搬数据。返回新的 float (n, T, T),各组紧挨着存。
    前向的打分 Q·Kᵀ 和反向的 dP = dO·Vᵀ 都是它。和「先拆头(permute 成 (n, T, D))、再 matmul(…, trans_b=True)」逐位相同。
    对应 cuBLAS 的带指针数组的批量 GEMM(cublasSgemmBatched 一族,第 g 组的指针指到子矩阵的起点、lda = C,这一条是从文档的
    定义推出来的;half 输入、float 累加的应该是 cublasGemmBatchedEx,文档正文没有核对,见 half.metal 最后一节)。"""
    n, C = _heads(batch, heads, T, D)
    _need_half(a, batch * T * C, "A")
    _need_half(b, batch * T * C, "B")
    c = rt.malloc(4 * n * T * T)
    # 每组 128 个线程(4 个 SIMD-group),和 matmul 一样
    _kernel("half.metal", "attention_nt").launch((_blocks(T, 64), _blocks(T, 64), n), _SIMDGROUPS_4,
                                                 np.uint32(n), np.uint32(heads), np.uint32(T), np.uint32(D), a, b, c)
    return c


def attention_mix(p, b, batch, heads, T, D, trans_a=False, half_out=False):
    """n 组 C_g = op(P_g)·B_g,结果写进 [B·T × C] 的排布(第 g 组写到从第 b·T 行、第 h·D 列起的 T 行 D 列,也就是并头之后的
    位置,不再单独 permute):P 是 (n, T, T) 紧挨着存的 half(softmax 的权重或 dscores),trans_a 时取每组的转置;B 是 half 的
    [B·T × C],第 g 组同样直接取子矩阵。返回新的 [B·T × C]:half_out 时只写 half(前向的 P·V,只喂给输出投影),否则 float
    (反向的 dV = Pᵀ·dO、dQ = dS·K、dK = dSᵀ·Q,接着给 Linear 的反向)。和「拆头、matmul、并头(再 to_half)」逐位相同。
    第 7 版(第 4 层的 HALF_DQKV)反向的 dV、dQ、dK 也只写 half(它们只喂给 v、k、q 三个 Linear 的反向),trans_a 时是
    attention_tn_h16only。
    对应同上。"""
    n, C = _heads(batch, heads, T, D)
    _need_half(p, n * T * T, "P")
    _need_half(b, batch * T * C, "B")
    out = rt.malloc((2 if half_out else 4) * batch * T * C)
    name = ("attention_tn" if trans_a else "attention_nn") + "_h16only" * half_out
    _kernel("half.metal", name).launch((_blocks(D, 64), _blocks(T, 64), n), _SIMDGROUPS_4,
                                       np.uint32(n), np.uint32(heads), np.uint32(T), np.uint32(D), p, b, out)
    return out


def causal_softmax(x, rows, cols, scale, keep_float=True):
    """layer3_transformer.causal_softmax 的 half 路径版本:同样的 kernel 写法(逐位相同),每格另写一份 half。返回新的
    (y, y16):y 是 float [rows×cols](反向要用;keep_float = False 时不写,返回 None,no_grad() 里用),y16 是它的 half 副本
    (喂给后面的矩阵乘)。对照见 layer3_transformer.causal_softmax。"""
    _need(x, rows * cols, "x")
    y16 = rt.malloc(2 * rows * cols)
    if keep_float:
        y = rt.malloc(4 * rows * cols)
        _kernel("half.metal", "causal_softmax_h16").launch(_blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols),
                                                           np.float32(scale), x, y, y16)
        return y, y16
    _kernel("half.metal", "causal_softmax_h16only").launch(_blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols),
                                                           np.float32(scale), x, y16)
    return None, y16


def causal_softmax_backward(y, dy, rows, cols, scale, y_half=False):
    """layer3_transformer.causal_softmax_backward 的 half 路径版本:同样的写法,dx 只写 half(它只喂给 dQ、dK 两个矩阵乘),
    返回新的 half [rows×cols],和那边的结果再 to_half 逐位相同。对照见那个函数(cudnnSoftmaxBackward,alpha = scale)。
    y_half(第 7 版,第 4 层的 HALF_P):y 是前向只写的 half 权重(causal_softmax_backward_y16),读进来转成 float 照旧算,和「把它
    转回 float 再用 float 的版本」逐位相同;和 float 的 y 比,差别只在 y 舍入成了 half。"""
    (_need_half if y_half else _need)(y, rows * cols, "y")
    _need(dy, rows * cols, "dy")
    dx16 = rt.malloc(2 * rows * cols)
    _kernel("half.metal", "causal_softmax_backward_y16" if y_half else "causal_softmax_backward_h16only").launch(
        _blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols), np.float32(scale), y, dy, dx16)
    return dx16


def layer_norm(x, gamma, beta, rows, cols):
    """layer3_transformer.layer_norm 的 half 路径版本,多返回一份 y 的 half 副本:(y, mean, rstd, y16),前三样和那边逐位相同,
    y16 和 to_half(y) 逐位相同。LayerNorm 的结果接着喂给矩阵乘时用(同一个 kernel 顺手写,省掉单独转 half 的那一遍)。
    对照见那个函数(torch.native_layer_norm)。"""
    _need(x, rows * cols, "x")
    _need(gamma, cols, "gamma")
    _need(beta, cols, "beta")
    y, mean, rstd, y16 = rt.malloc(4 * rows * cols), rt.malloc(4 * rows), rt.malloc(4 * rows), rt.malloc(2 * rows * cols)
    _kernel("half.metal", "layernorm_forward_h16").launch(_blocks(rows), _BLOCK, np.uint32(rows), np.uint32(cols),
                                                          x, gamma, beta, y, mean, rstd, y16)
    return y, mean, rstd, y16


def attention_softmax(q, k, batch, heads, T, D, scale, keep_float=True):
    """打分并进 softmax:y = causal_softmax(Q·Kᵀ, scale) 一个 kernel 算完,打分矩阵不写出去(half.metal 的 attention_softmax,
    沿列一块块现算、用完就扔;按行的 max、求和照 causal_softmax_forward 的顺序,结果逐位相同)。q、k 是 half 的 [B·T × C],
    按头取子矩阵(见 attention_scores)。返回 (y, y16),和 causal_softmax(attention_scores(q, k, …), …) 逐位相同:keep_float
    时 y 是 float (n, T, T)(反向要用),否则 None(no_grad() 里);y16 是它的 half 副本。layer4_half 的 FUSE_SCORES 用。"""
    n, C = _heads(batch, heads, T, D)
    _need_half(q, batch * T * C, "Q")
    _need_half(k, batch * T * C, "K")
    y16 = rt.malloc(2 * n * T * T)
    y = rt.malloc(4 * n * T * T) if keep_float else None
    name = "attention_softmax" if keep_float else "attention_softmax_h16only"
    outs = [y, y16] if keep_float else [y16]
    # 每组 128 个线程(4 个 SIMD-group);一组管一个头的 64 行
    _kernel("half.metal", name).launch((1, _blocks(T, 64), n), _SIMDGROUPS_4, np.uint32(n), np.uint32(heads), np.uint32(T), np.uint32(D),
                                       q, k, np.float32(scale), *outs)
    return y, y16


def attention_softmax_backward(do, v, y, batch, heads, T, D, scale, y_half=False):
    """softmax 的反向并进 dP = dO·Vᵀ:返回新的 half (n, T, T) 的 dS,和
    causal_softmax_backward(y, attention_scores(do, v, …), …, y_half) 逐位相同,dP 不写出去(half.metal 的
    attention_softmax_backward)。do、v 是 half 的 [B·T × C],y 是前向的 float (n, T, T);y_half(第 7 版,第 4 层的 HALF_P)时
    y 是前向只写的 half 权重 P16(attention_softmax_backward_y16)。"""
    n, C = _heads(batch, heads, T, D)
    _need_half(do, batch * T * C, "dO")
    _need_half(v, batch * T * C, "V")
    (_need_half if y_half else _need)(y, n * T * T, "y")
    ds16 = rt.malloc(2 * n * T * T)
    _kernel("half.metal", "attention_softmax_backward_y16" if y_half else "attention_softmax_backward").launch(
        (1, _blocks(T, 64), n), _SIMDGROUPS_4, *(np.uint32(v_) for v_ in (n, heads, T, D)), do, v, np.float32(scale), y, ds16)
    return ds16


def matmul_nt_sum3(as_, bs, M, N, K, residual=None):
    """C = ((residual + A0·B0ᵀ) + A1·B1ᵀ) + A2·B2ᵀ(没有 residual 就从 A0·B0ᵀ 起),一次 launch(half.metal 的
    matmul_half_nt_sum3[_res]):A_i 是 M×K 的 half,B_i 存成 N×K 的 half(取转置),residual、C 是 float [M×N]。和一个个算、
    一个个加(matmul(…, trans_b=True) 再 matmul(…, trans_b=True, residual=上一个))逐位相同,只写一次。注意力节点的反向里
    h 从 v、k、q 三路收到的梯度(layer4_half 的 FUSE_DX)用它。对应 cuBLAS:三次 gemm 写同一个 C,后两次 beta = 1。"""
    if len(as_) != 3 or len(bs) != 3:
        raise ValueError("matmul_nt_sum3 要正好三对 A、B")
    for i, (a, b) in enumerate(zip(as_, bs)):
        _need_half(a, M * K, f"A{i}")
        _need_half(b, N * K, f"B{i}")
    if residual is not None:
        _need(residual, M * N, "residual")
    c = rt.malloc(4 * M * N)
    name = "matmul_half_nt_sum3" + "_res" * (residual is not None)
    res = [] if residual is None else [residual]
    _kernel("half.metal", name).launch((_blocks(N, 64), _blocks(M, 64)), _SIMDGROUPS_4, np.uint32(M), np.uint32(N), np.uint32(K),
                                       *as_, *bs, *res, c)
    return c
