"""第 2 层:运行时,对应 CUDA 的 libcudart。

CUDA 主机端的四件事 —— cudaMalloc 申请显存、cudaMemcpy 搬数据、kernel<<<grid, block>>>(...)
发射、cudaDeviceSynchronize 等它跑完 —— 这里用 Metal 各做一个最小版。和 CUDA 有四点不同:

* 统一内存。CPU 和 GPU 共用物理内存,storageModeShared 的 MTLBuffer 两边看到的是同一批字节,
  所以 memcpy 只是主机上的普通拷贝,不走 PCIe。剩下的问题只有一个:要不要先等 GPU。
* 命令先录再交。CUDA 一句 <<<>>> 就进了 stream;Metal 要从 command queue 拿一个
  command buffer,用 compute encoder 录下 pipeline、每个槽位的 buffer、threadgroup 个数,
  再 commit。
* 攒着再交。这里一直开着一个 command buffer 和它的一个 compute encoder,launch 只往里录一次 dispatch
  就返回;攒满 LAUNCH_BATCH 次(默认 16)才 endEncoding、commit,这一步叫 flush()。另外三种情况立刻 flush:
  这次 launch 绑的 DeviceBuffer 合计不少于 FLUSH_BYTES(默认 16 MB)时,录完立刻交(大 kernel 不攒:同一个
  command buffer 里的 dispatch 一个接一个执行,不同的 command buffer 才可能在 GPU 上重叠;原型里不分大小一律攒 16 次时,
  大的 GPT 配置慢 5%,CartPole 的反向慢 26%);synchronize()(memcpy_htod、memcpy_dtoh、view()、to_device、to_host
  都先经过它);Launch.gpu_times() 发现自己还没提交。
  大 kernel 要不要和它前面攒着的小 kernel 分开,由 set_isolate_large() 定,默认不分开。分开(录大 kernel 之前先把
  攒着的交出去,它单独占一个 command buffer)的道理:一个 command buffer 要等它里面所有 dispatch 用到的 buffer 都
  空出来才开始,大 kernel 和一串不相干的小 kernel 绑在一起就被它们拖住。但两种做法各有输赢,2026-12-04 在 M5 Max 上量:
    小 GPT 用 half 训练,步/秒,三个配置从小到大(每次 launch 一个 command buffer 时是 93.9 / 55.2 / 9.20):
      不分开 167.5 / 53.4 / 8.98;分开 166.0 / 55.4 / 9.39。
    CartPole 一次更新的反向,毫秒(每次 launch 一个 command buffer 时是 647;换成 mpp 后端是 154):
      不分开 654(mpp 160);分开 846(mpp 230)。
  CartPole 分开反而慢,是最后一个大矩阵乘被排到了另一个大矩阵乘跑完之后才开始。这两个 command buffer 不共用任何
  buffer,主机也早就都提交了,所以是 Metal 自己的调度;为什么小 kernel 的分组方式会影响到它,没有查明
  (每次 launch 一个 command buffer 时同样的顺序就不会)。所以默认取不分开。
  examples/tiny_gpt.py 原先自己打开,2026-12-04 反向做了几处合并(layer4_half 的「反向少搬字节」)之后去掉了:同样三个配置
  不分开 271.1 / 91.0 / 11.97,分开 270.2 / 91.1 / 11.67。kernel 的组成一变,哪种快就可能跟着变。
  第 6 版(少发 launch)之后三个旋钮又量了一遍(同一进程轮着量,各 5 轮的中位数;S / M / L 是步/秒,CartPole 是示例默认配置
  60 次更新的训练秒数):现在的默认(16 次一交、16 MB、不分开)393.9 / 104.8 / 14.59、12.75 秒;攒 32 次 374.2 / 106.2 / 14.74、
  12.75 秒;攒 64 次 336.4 / 106.1 / 14.71、12.91 秒;分开 391.9 / 106.9 / 14.69、17.04 秒;FLUSH_BYTES 取 8 MB 375.0 / 105.8 /
  14.63、取 32 MB 394.3 / 107.0 / 14.46、取 64 MB 395.3 / 104.3 / 14.46、12.57 秒(4 MB 时 CartPole 13.37 秒)。最小的配置现在
  受 GPU 限制,而 GPU 要等主机录完第一批才开工,一批攒得越多开工越晚,所以攒 32、64 次反而慢;M、L 的差别在 2% 以内,
  轮与轮之间本来就差这么多;分开在 CartPole 上慢三成。所以都没改。
  同一天查到的几件事(小 GPT 的大配置,一步 472 个 command buffer):内核在 GPU 开始跑之前约 3 ms 就把 command buffer
  交下去了(kernelStartTime),先后是 GPU 那一侧排的;同时在跑的最多 2 个(3 个的时间不到 1%);约四分之三的 command buffer
  正好在「更早提交、和它共用某块 buffer、且至少一方把它声明成可写」的那些全部结束时开始,其中约四成共用的是 malloc 从缓存里
  拿到的旧 buffer(上一个用户还在排队,两者其实不相干);剩下四分之一开始得比这更晚,原因没有查明。缓存改成先进先出
  (拿最早还回来的那块)试过,三个配置的变化都在 2% 以内,没有采用。
  为什么攒:每次 launch 新建 command buffer 和 encoder、commit 一次,主机要多花约 13.5 µs(2026-12-04,M5 Max),
  小 GPT 训练一步四百多次 launch,GPU 有一半时间在等主机。代价:攒着的 launch 在 flush 之前 GPU 看不到;
  Launch 的计时量的是它所在的整个 command buffer;GPU 上出错时只能报出那一批有哪些 kernel。
  set_launch_batch(1)(或环境变量 OPENCUDA_LAUNCH_BATCH=1)回到每次 launch 一个 command buffer、录完立刻 commit。
  CUDA 的公开 API 里没有「把 <<<>>> 攒着再交」的调用。CUDA 要一次交一串 kernel,做法是 CUDA Graph
  (Programming Guide 4.2:cudaStreamBeginCapture / cudaStreamEndCapture 把 stream 上的操作录成图,实例化之后
  cudaGraphLaunch),那是显式录制、可以反复发射的图,和这里自动攒、交一次就完的 command buffer 不是一回事。
* 顺序的来源。唯一的 MTLCommandQueue 充当默认 stream。CUDA 同一 stream 里的操作按入队顺序
  一个接一个执行(Programming Guide 2.5.2),不管碰不碰同一块内存。同一个 command buffer 里,encoder 是默认的
  串行类型 MTLDispatchTypeSerial(MTLCommandBuffer.h:"Command encoder dispatches are executed in dispatched order";
  MTLComputeCommandEncoder.h 说在串行 encoder 上插 memoryBarrier "is allowed, but ignored";据此推断前一次 dispatch
  的写入后一次看得到、不用插 barrier。把 encoder 改成并发类型时,test_runtime 里有 3 个顺序测试失败),
  一次 dispatch 接一次执行,和 stream 一样。不同的 command buffer 之间,Metal 对同一 queue 只保证
  按 commit 顺序「开始」(MTLCommandBuffer.commit 文档),碰不同 buffer 的两个 command buffer 可以在
  GPU 上重叠。后一个 kernel 能读到前一个写完的结果,靠的是 hazard tracking:直接从 device 建的
  buffer 默认开着,有命令写它时,后面用到它的命令要等写完才跑(MTLHazardTrackingMode 文档;
  只管 setBuffer 直接绑定的 buffer,只对 MTLCommandQueue 生效)。结果和 CUDA 一样,计时可能重叠。
"""
import atexit
import operator
import os

import numpy as np

from . import _metal, layer1_cuda_dialect


class CompileError(RuntimeError):
    """MSL 源码编译失败,对应 nvcc / NVRTC 报错。消息里带 Metal 编译器的原文。"""


class KernelError(RuntimeError):
    """已提交的 kernel 在 GPU 上以错误结束,对应 cudaDeviceSynchronize 返回的错误码。
    消息里带出错的那个 command buffer 装了哪些 kernel;一个 command buffer 攒了多次 launch 时,分不出是其中哪一个。"""


_device = _metal.default_device()
_queue = _device.newCommandQueue()   # 唯一的默认 stream
_in_flight = []   # 已 commit、还没确认结束的 command buffer,按 commit 的顺序
_errors = []      # 已经以 error 结束、还没报给调用者的错误


def device_name():
    """GPU 的名字。对应 cudaGetDeviceProperties(&prop, 0) 之后的 prop.name。"""
    return str(_device.name())


def memory_allocated():
    """本进程在这块 GPU 上分配的总字节数,Metal 驱动统计(MTLDevice.currentAllocatedSize)。

    CUDA 运行时没有完全对应的调用:cudaMemGetInfo 的 total - free 是整张卡的数,含别的进程。
    这个数包括 buffer、pipeline 等所有 Metal 资源,不等于 malloc 字节数之和;也包括缓存里没人用的 buffer
    (见 empty_cache),所以相当于 PyTorch 的 torch.cuda.memory_reserved(),不是 torch.cuda.memory_allocated()。
    """
    return int(_device.currentAllocatedSize())


# ---------------------------------------------------------------- 内存

CACHE_LIMIT = int(_device.recommendedMaxWorkingSetSize()) // 4   # 缓存最多放多少字节,放不下的那一块直接还掉;设成 0 就不缓存
CACHE_BLOCK_LIMIT = 256 << 20   # 单块超过这么多字节的不进缓存。两个取值的依据见 empty_cache
_cache = {}             # 字节数 → 这个大小、没人用了的 MTLBuffer 列表
_cached_bytes = 0       # 缓存里现有的字节数


class DeviceBuffer:
    """一块 GPU 内存:cudaMalloc 给你的那个 device 指针,外加字节数。"""

    def __init__(self, mtl_buffer, nbytes):
        self._mtl = mtl_buffer
        self.nbytes = nbytes
        self._viewed = False   # 给出过 view() 的不进缓存

    def __del__(self):
        """Python 里最后一个引用消失:底层 MTLBuffer 放进缓存,下次 malloc 同样字节数时直接拿去用(见 empty_cache)。
        free() 过的、给出过 view() 的、单块太大或缓存放不下的,照旧放掉。这里只动 Python 的容器,不调 Metal;
        解释器退出时模块的全局变量可能已经是 None,出错就不缓存了。"""
        global _cached_bytes
        try:
            if (self._mtl is not None and not self._viewed and self.nbytes <= CACHE_BLOCK_LIMIT
                    and _cached_bytes + self.nbytes <= CACHE_LIMIT):
                _cache.setdefault(self.nbytes, []).append(self._mtl)
                _cached_bytes += self.nbytes
        except Exception:
            pass

    def _alive(self):
        if self._mtl is None:
            raise ValueError("这块 DeviceBuffer 已经 free 过了(CUDA 里这是 use-after-free,行为未定义)")
        return self._mtl

    def view(self, dtype, shape):
        """主机端的零拷贝 numpy 视图。独立显卡的 device 指针主机不能解引用,CUDA 里最接近的是
        cudaMallocManaged 的统一内存。

        取视图时先 synchronize()(把攒着的 launch 交出去并等它们跑完;这块内存也可能刚从缓存里拿出来,上一个用户排队中的
        kernel 还在读写它)。之后再 launch 的 kernel 视图**不会**等:它们可能还攒在没提交的 command buffer 里,也可能正在跑,
        读到的是旧值或半新半旧,写会和它抢同一块内存;先 synchronize(),或改用 memcpy_dtoh / to_host。

        视图拿着底层的 MTLBuffer,所以 free() 之后内存也要等视图被回收才真正释放,不会悬空。
        给出过视图的 buffer 析构时不进缓存:不然它被 malloc 再发出去,视图就和别人的数据重叠了。
        """
        self._viewed = True
        synchronize()
        return self._host(dtype, shape)

    def _host(self, dtype, shape):
        """view() 的内部版本,不打「给出过视图」的标记:memcpy 里拷完就丢的临时视图用它。"""
        dtype = _check_dtype(dtype)
        shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        need = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if need > self.nbytes:
            raise ValueError(f"视图要 {need} 字节,这块 buffer 只有 {self.nbytes} 字节")
        return _metal.host_view(self._alive(), dtype, shape)


def malloc(nbytes):
    """对应 cudaMalloc(&ptr, nbytes)。分配 storageModeShared 的 MTLBuffer,CPU 和 GPU 共用。
    先从缓存里拿同样字节数的(里面是上一个用户留下的旧数据,它排队中的 kernel 可能还在读写,GPU 上按提交顺序排在你前面);
    缓存里没有才新分配(全 0)。cudaMalloc 也不清零(文档:"The memory is not cleared"),kernel 不能指望输出 buffer 一开始是 0。"""
    global _cached_bytes
    nbytes = operator.index(nbytes)   # 只收整数:1.5 不会被悄悄截成 1
    if nbytes <= 0:
        raise ValueError(f"nbytes 必须是正数,收到 {nbytes}")
    if _cache.get(nbytes):
        _cached_bytes -= nbytes
        return DeviceBuffer(_cache[nbytes].pop(), nbytes)
    mtl_buffer = _device.newBufferWithLength_options_(nbytes, _metal.RESOURCE_STORAGE_MODE_SHARED)
    if mtl_buffer is None:
        raise MemoryError(f"GPU 分配 {nbytes} 字节失败")
    return DeviceBuffer(mtl_buffer, nbytes)


def free(buf):
    """对应 cudaFree(ptr)。之后再用这个 DeviceBuffer 会报错。底层内存真的还掉,不进缓存。

    和 CUDA 不同,这里只是放掉运行时手里的引用。还在排队的 kernel 不受影响(command buffer
    自己 retain 了用到的 buffer),活着的 view() 也不受影响;最后一个引用消失时才真正释放。
    """
    buf._alive()
    buf._mtl = None


def empty_cache():
    """把缓存里的 buffer 全部还掉。对应 torch.cuda.empty_cache()(文档:"Calling empty_cache() releases all unused cached
    memory from PyTorch");CUDA 运行时里最接近的是给 cudaMallocAsync 的内存池调 cudaMemPoolTrimTo(文档:"Tries to release
    memory back to the OS")。cudaMalloc 自己不缓存,PyTorch 的缓存分配器在框架那一层(文档:"PyTorch uses a caching memory
    allocator to speed up memory allocations");放在这一层,是因为只有 DeviceBuffer 的析构能确定地知道「没人用了」。

    为什么缓存(2026-12-04,M5 Max 实测):kernel 往刚分配的 buffer 里写,新内存交给 GPU 只有约 50 GB/s(100 MB 一块,新的
    2.3 ms,复用的 0.35 ms);上下文 256、宽 384、6 层的小 GPT 每步要分配约 14 GB。代价:缓存里的 buffer 可能还被排队中的
    kernel 读写着,再发出去之后新的读写排在它们后面(tracked 资源,和 SGD 原地更新靠的是同一条)。结果是对的,但本来能在
    GPU 上重叠的 kernel 被串成一条:CartPole 整体因此慢 13%,所以超过 CACHE_BLOCK_LIMIT 的单块不缓存,它就不慢了;用 naive
    矩阵乘训练小 GPT 仍慢 5% 到 9%(用 mpp、half 时快 1.1 到 2.7 倍)。总上限 CACHE_LIMIT 取 GPU 建议工作集的四分之一(本机
    7.0 GiB),那个小 GPT 用 half 训练时缓存的峰值是 7.1 GiB。
    """
    global _cached_bytes
    _cache.clear()
    _cached_bytes = 0


def memcpy_htod(dst, src):
    """对应 cudaMemcpy(dst, src, src.nbytes, cudaMemcpyHostToDevice)。

    cudaMemcpy 不带 stream 参数,进的是默认 stream(CUDA Programming Guide「Asynchronous
    Execution」),排在之前 launch 的 kernel 后面;Runtime API 文档「API synchronization behavior」
    还写明,从 pageable 主机内存往 device 拷之前先做一次 stream 同步。所以这里也先 synchronize()
    (连同攒着还没提交的 launch)再拷,否则还没跑或还在跑的 kernel 会读到新数据。
    """
    src = _host_array(src)
    _check_fits(src.nbytes, dst)
    synchronize()
    dst._host(np.uint8, src.nbytes)[:] = src.reshape(-1).view(np.uint8)


def memcpy_dtoh(dst, src):
    """对应 cudaMemcpy(dst, src, dst.nbytes, cudaMemcpyDeviceToHost)。

    同样排在默认 stream 里之前的 kernel 后面;「API synchronization behavior」说 device 到 host 的拷贝
    "returns only once the copy has completed"。所以这里先 synchronize()(连同攒着还没提交的 launch),再拷。
    """
    if not (isinstance(dst, np.ndarray) and dst.flags.c_contiguous and dst.flags.writeable):
        raise TypeError("dst 要是一个 C 连续、可写的 numpy 数组")
    _check_dtype(dst.dtype)
    _check_fits(dst.nbytes, src)
    synchronize()
    dst.reshape(-1).view(np.uint8)[:] = src._host(np.uint8, dst.nbytes)


def _check_dtype(dtype):
    """白名单:kernel 用的 float32 / int32 / uint32,half 输入的矩阵乘用的 float16,
    加上装原始字节(如 MNIST)用的 uint8。"""
    dtype = np.dtype(dtype)
    if dtype in (np.float32, np.float16, np.int32, np.uint32, np.uint8):
        return dtype
    if dtype in (np.float64, np.complex128):
        raise TypeError(f"{dtype} 是 64 位浮点,Apple GPU 没有 fp64,整个项目用 float32。先 .astype(np.float32)。")
    hint = "np.arange、np.array([1, 2]) 默认就是 int64,先 .astype(np.int32)。" if dtype == np.int64 else ""
    raise TypeError(f"不支持 {dtype},只收 float32 / float16 / int32 / uint32 / uint8。{hint}")


def _host_array(array):
    if not isinstance(array, np.ndarray):
        raise TypeError(f"要一个 numpy 数组,收到的是 {type(array).__name__}")
    _check_dtype(array.dtype)
    return np.ascontiguousarray(array)


def _check_fits(nbytes, buf):
    if nbytes > buf.nbytes:
        raise ValueError(f"要拷 {nbytes} 字节,但这块 DeviceBuffer 只有 {buf.nbytes} 字节")


# ---------------------------------------------------------------- 编译

LANGUAGE_VERSION_4_0 = _metal.LANGUAGE_VERSION_4_0   # 给下面的 language_version 参数用


def compile(source, name="<source>", language_version=None):
    """对应 NVRTC 运行时编译(nvrtcCompileProgram)再 cuModuleLoadData;离线的对应物是 nvcc。
    newLibraryWithSource 把 MSL 源码编成 GPU 代码,得到一个 MTLLibrary。

    浮点选项向 nvcc 的默认看齐:nvcc 不加 --use_fast_math 时只做乘加融合(--fmad=true),除法、
    开方按 IEEE 舍入,expf 这类函数用精确版。Metal 默认 mathMode = fast(可假设没有 NaN/Inf、
    可重新结合),函数用 metal::fast 版(本机实测 exp 误差到 60 ulp)。这里设成 safe(只许语句内
    乘加融合)加精确版函数,即 MSL 的 -fno-fast-math。仍对不上的地方不止一处:
    nvcc 默认保留非规格化数,MSL 规范 8.1 节说 Metal 在任何模式下都可能把它们冲成 0;两边数学函数的
    误差上限、乘加融合的时机也不保证相同(见 layer1_cuda_dialect.py 的「已知不保证」)。

    language_version 是 MSL 的语言版本(MTLCompileOptions.languageVersion)。None 表示不设,用 Metal
    的默认值:本机实测是 2.3(kernel 里的 __METAL_VERSION__ 是 230),项目的 kernel 都按它编。
    Metal 4 的 <metal_tensor> 和 MPP 头文件从语言版本 4.0 起才启用(低于 4.0 时 include 不报错,用到 mpp、tensor 时才报 undeclared identifier),matmul_mpp.metal 要传 LANGUAGE_VERSION_4_0。
    CUDA 没有完全对应的选项:NVRTC 的 --std 只选 C++ 方言(默认 c++17);wmma 这类功能能不能用,
    看的是 --gpu-architecture 和 CUDA 版本。MSL 的语言版本则决定了能用哪些 Metal 自己的类型和头文件。
    """
    options = _metal.MTLCompileOptions.new()
    options.setMathMode_(_metal.MATH_MODE_SAFE)
    options.setMathFloatingPointFunctions_(_metal.MATH_FUNCTIONS_PRECISE)
    if language_version is not None:
        options.setLanguageVersion_(language_version)
    library, error = _device.newLibraryWithSource_options_error_(source, options, None)
    if library is None:   # 只有警告时 error 也可能非空,所以以 library 为准
        raise CompileError(f"{name} 编译失败,Metal 编译器原文:\n{error.localizedDescription()}")
    return Module(library, name)


_KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layer1_kernels")
_modules = {}


def load_module(filename, language_version=None):
    """读 layer1_kernels/<filename> 的源码,compile() 后缓存,同一个文件、同一个语言版本只编译一次。
    CUDA 通常由 nvcc 在构建时编好;这里是运行时从源码编,所以对应的还是 compile() 那一套。
    """
    key = (filename, language_version)
    if key not in _modules:
        with open(os.path.join(_KERNEL_DIR, filename), encoding="utf-8") as f:
            _modules[key] = compile(f.read(), filename, language_version)
    return _modules[key]


def compile_cuda(source, name="<cuda>"):
    """对应 NVRTC:nvrtcCreateProgram 收下 CUDA C++ 源码字符串,nvrtcCompileProgram 在运行时编译,
    得到的 PTX 交给 cuModuleLoadData(NVRTC 文档第 1 节)。这里先用第 1 层的 layer1_cuda_dialect.translate()
    把受限的 CUDA 子集翻成 MSL,再走上面的 compile()。不是 nvcc,也不是 NVRTC:编译器是 Metal 的。

    超出子集抛 CudaDialectError(带行号);翻出来的 MSL 编不过抛 CompileError,报的行号仍是 CUDA 源码的行号。
    取 kernel 的一处不同:NVRTC 按 IA64 ABI 改写(mangle)__global__ 函数名,得写 extern "C",或用
    nvrtcAddNameExpression / nvrtcGetLoweredName 查出改写后的名字(文档第 8 节);Metal 按原名找,kernel("saxpy") 就行。
    """
    return compile(layer1_cuda_dialect.translate(source), name)


class Module:
    """编译好的一组 kernel(一个 MTLLibrary),相当于 CUDA 驱动 API 里的 CUmodule。"""

    def __init__(self, library, name):
        self._library, self.name, self._kernels = library, name, {}

    def kernel(self, name):
        """按名字取 kernel,对应 cuModuleGetFunction(&f, module, "name")。
        第一次取时建 compute pipeline state(GPU 能直接执行的形态),之后走缓存。
        """
        if name not in self._kernels:
            function = self._library.newFunctionWithName_(name)
            if function is None:
                have = ", ".join(sorted(str(n) for n in self._library.functionNames()))
                raise LookupError(f"{self.name} 里没有叫 {name!r} 的 kernel,有的是:{have}")
            pipeline, reflection, error = _device.newComputePipelineStateWithFunction_options_reflection_error_(
                function, _metal.PIPELINE_OPTION_BINDING_INFO, None, None)
            if pipeline is None:
                raise CompileError(f"{name} 建 pipeline 失败:{error.localizedDescription()}")
            self._kernels[name] = Kernel(name, pipeline, reflection)
        return self._kernels[name]


# ---------------------------------------------------------------- 发射与同步

_SCALAR_TYPES = {np.float32: _metal.DATA_TYPE_FLOAT, np.int32: _metal.DATA_TYPE_INT,
                 np.uint32: _metal.DATA_TYPE_UINT}
_SCALAR_KINDS = {want: kind for kind, want in _SCALAR_TYPES.items()}   # MTLDataType → 收哪种 numpy 标量
_MSL_TYPE_NAMES = {_metal.DATA_TYPE_FLOAT: "float", _metal.DATA_TYPE_INT: "int",
                   _metal.DATA_TYPE_UINT: "uint"}
_DIM_LIMIT = 2**32   # grid、block 每一维的上限(不含),见 _dim3


def _launch_batch_from_env():
    text = os.environ.get("OPENCUDA_LAUNCH_BATCH", "16")
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"环境变量 OPENCUDA_LAUNCH_BATCH 要是正整数,现在是 {text!r}")
    return n


LAUNCH_BATCH = _launch_batch_from_env()   # 一个 command buffer 最多攒几次 launch;改它用 set_launch_batch()
FLUSH_BYTES = 16 << 20   # 一次 launch 绑的 DeviceBuffer 合计不少于这么多字节,录完立刻 flush。依据见模块说明
ISOLATE_LARGE = False    # 上面这种大 launch 要不要单独占一个 command buffer;改它用 set_isolate_large()
_open = None      # 开着的 command buffer:已经录了 launch、还没 commit。没有时是 None
_encoder = None   # _open 的 compute encoder(默认的串行类型),还没 endEncoding
_encode = None    # _encoder 的四个方法(设 pipeline、setBuffer、setBytes、dispatch),_begin 时取好一次:PyObjC 每次取方法
                  # 约 0.1 µs,一次 launch 要取好几次(第 6 版,主机端开销)。和 _encoder 同生同灭
_names = []       # 录进 _open 的 kernel 名字,一次 launch 一个;flush 时写进 command buffer 的 label


class Kernel:
    """一个可以 launch 的 kernel,相当于 CUfunction,也就是主机端看到的 __global__ 函数。"""

    def __init__(self, name, pipeline, reflection):
        self.name, self._pipeline = name, pipeline
        self.max_threads_per_block = int(pipeline.maxTotalThreadsPerThreadgroup())
        # 反射信息:kernel 声明了哪些参数,各叫什么,元素是什么类型,kernel 会不会写它。
        bindings = list(reflection.bindings())
        others = [str(b.name()) for b in bindings if b.type() != _metal.BINDING_TYPE_BUFFER]
        if others:   # launch 只会绑 buffer,threadgroup 内存和 texture 留空就是越界访问
            raise CompileError(f"{name}:launch 只支持 [[buffer(i)]] 参数,{others} 不是。"
                               "共享内存请在 kernel 函数体里声明 threadgroup 数组(见 reduce_sum.metal)。")
        found = sorted((int(b.index()), str(b.name()), int(b.bufferDataType()),
                        int(b.access()) != _metal.BINDING_ACCESS_READ_ONLY, int(b.bufferDataSize())) for b in bindings)
        indices = [b[0] for b in found]
        if indices != list(range(len(found))):
            raise CompileError(f"{name}:[[buffer(i)]] 要从 0 开始连续编号,launch 的第 i 个参数"
                               f"绑到 buffer(i)。现在是 {indices}")
        self.params = [(pname, dtype, writable) for _, pname, dtype, writable, _ in found]
        # 按值传的结构体参数(constant S& s,kernel 不写):槽位 → 结构体的字节数。launch 收一个正好这么大的 numpy 数组,
        # 用 setBytes 当场抄进 command buffer(见 launch)。
        self._structs = {i: size for i, _, dtype, writable, size in found
                         if dtype == _metal.DATA_TYPE_STRUCT and not writable}
        # 标量参数的暂存区,每个槽位 4 个字节,跟着 kernel 走。launch 把标量写进自己那一格,setBytes 当场把这 4 个字节
        # 抄进 command buffer,所以下一次 launch 马上可以覆盖。_kinds[i] 是第 i 个参数直接收的 numpy 标量类型:
        # kernel 会写的槽位、元素不是 float / int / uint 的槽位是 None,只收 DeviceBuffer。
        self._kinds = [None if writable else _SCALAR_KINDS.get(dtype) for _, dtype, writable in self.params]
        self._scratch = np.zeros(max(1, len(self.params)), np.uint32)
        self._scratch_address = _metal.address_of(self._scratch)
        self._slots = [self._scratch[i:i + 1].view(kind) if kind is not None else None
                       for i, kind in enumerate(self._kinds)]

    def launch(self, grid, block, *args):
        """对应 kernel<<<grid, block>>>(args...)。

        grid 是 block 的个数(gridDim;Metal 叫 threadgroups per grid),block 是每个 block 的
        线程数(blockDim;threads per threadgroup)。都可以是 int 或最多 3 维的 tuple,
        原样交给 dispatchThreadgroups:threadsPerThreadgroup:。

        第 i 个参数绑到 [[buffer(i)]]:DeviceBuffer 用 setBuffer 传指针;np.float32 / np.int32 /
        np.uint32 标量写进这个 kernel 的暂存区,再用 setBytes 把这 4 个字节抄进 command buffer,
        就像 CUDA 把参数按值打包。按值传的结构体(kernel 里是 constant S& s)收一个字节数和结构体一样的 numpy 数组,
        同样 setBytes 整块抄进去(不到 4 KB,见 _struct_bytes;CUDA 里是 __global__ 函数按值收一个 struct)。
        反射分不出 constant uint& n 和 device const float* x,标量和指针传错位置只能查出一部分
        (类型不符、kernel 会写的槽位传了标量),和 CUDA 一样要自己对准。

        参数全部检查完才开始录:有一个不对就报错,这次什么都没录进去,之前攒着的和之后的 launch 都不受影响。

        和 <<<>>> 一样是异步的:录进开着的 command buffer 就返回,攒满 LAUNCH_BATCH 次、或这次绑的 buffer 合计
        不少于 FLUSH_BYTES 时才 commit(见模块说明的「攒着再交」、flush() 和 set_isolate_large())。返回的 Launch 可以用来计时,
        量到的是它所在的整个 command buffer。
        """
        grid = (grid, 1, 1) if type(grid) is int and 0 < grid < _DIM_LIMIT else _dim3(grid, "grid")
        block = (block, 1, 1) if type(block) is int and 0 < block < _DIM_LIMIT else _dim3(block, "block")
        threads = block[0] * block[1] * block[2]
        if threads > self.max_threads_per_block:
            raise ValueError(f"block 有 {threads} 个线程,超过了 {self.name} 的上限 maxTotalThreadsPerThreadgroup"
                             f" = {self.max_threads_per_block}(CUDA 里是 cudaFuncAttributes.maxThreadsPerBlock)")
        params, kinds, slots = self.params, self._kinds, self._slots
        if len(args) != len(params):
            names = ", ".join(param[0] for param in params)
            raise TypeError(f"{self.name} 声明了 {len(params)} 个参数({names}),launch 传了 {len(args)} 个")
        # 1. 检查参数,一个命令都不录。标量写进暂存区(只是主机内存,失败了也无妨);buffers[i] 是要 setBuffer 的
        #    MTLBuffer,标量的槽位是 None。按值传的结构体记进 inline,录的时候整块 setBytes。
        buffers, nbytes, inline = [], 0, None
        for index, arg in enumerate(args):
            if type(arg) is DeviceBuffer:
                mtl = arg._mtl
                if mtl is None:
                    arg._alive()   # 抛出 free 过的错误
                nbytes += arg.nbytes
            elif type(arg) is kinds[index]:
                slots[index][0] = arg
                mtl = None
            elif isinstance(arg, DeviceBuffer):   # 子类走慢一点的路
                mtl = arg._alive()
                nbytes += arg.nbytes
            elif index in self._structs:
                inline = (inline or []) + [(index, self._struct_bytes(arg, index))]
                mtl = None
            else:
                _reject_scalar(arg, *params[index])
            buffers.append(mtl)
        # 2. 大的(绑的 buffer 合计不少于 FLUSH_BYTES)录完立刻交;ISOLATE_LARGE 时还先把攒着的交出去,让它单独占一个。
        big = nbytes >= FLUSH_BYTES
        if big and ISOLATE_LARGE and _names:
            flush()
        # 3. 录进开着的 command buffer,没有就开一个。
        if _encoder is None:
            _begin()
        set_pipeline, set_buffer, set_bytes, dispatch = _encode
        base = self._scratch_address
        set_pipeline(self._pipeline)
        for index, mtl in enumerate(buffers):
            if mtl is not None:
                set_buffer(mtl, 0, index)
            else:
                set_bytes(base + 4 * index, 4, index)
        if inline:   # 按值传的结构体:整块抄进 command buffer(上面那 4 个字节被这里盖掉)
            for index, array in inline:
                set_bytes(_metal.address_of(array), array.nbytes, index)
        dispatch(grid, block)
        launch = Launch(_open)
        _names.append(self.name)
        if big or len(_names) >= LAUNCH_BATCH:
            flush()
        return launch

    def _struct_bytes(self, arg, index):
        """第 index 个参数是按值传的结构体(kernel 里是 constant S& s):收一个 C 连续的 float32 / int32 / uint32 numpy 数组,
        字节数必须正好等于结构体的大小(反射给的),内容由调用方按结构体的布局排好。返回这个数组,launch 录的时候用
        setBytes 当场把它整块抄进 command buffer,之后调用方可以随便改它。
        对应 CUDA 里 __global__ 函数按值收一个 struct:参数经常量内存传到设备上,CUDA Programming Guide 5.3:
        "Function parameters are passed to the device via constant memory and their total size is limited to 32,764 bytes."
        Metal 这边 setBytes 的文档:"This method only works for data smaller than 4 kilobytes that doesn't persist.",
        所以结构体不到 4096 字节才收。"""
        pname, size = self.params[index][0], self._structs[index]
        if not isinstance(arg, np.ndarray):
            raise TypeError(f"参数 {pname}(kernel 里是按值传的结构体,{size} 字节)要一个 numpy 数组,"
                            f"收到 {type(arg).__name__}")
        if arg.dtype not in (np.float32, np.int32, np.uint32) or not arg.flags.c_contiguous:
            raise TypeError(f"参数 {pname}(结构体)要 C 连续的 float32 / int32 / uint32 数组,收到 {arg.dtype}"
                            f"{'' if arg.flags.c_contiguous else '、不连续'}的数组")
        if arg.nbytes != size:
            raise ValueError(f"参数 {pname} 是 {size} 字节的结构体,收到的数组有 {arg.nbytes} 字节")
        if size >= 4096:
            raise ValueError(f"参数 {pname} 的结构体有 {size} 字节,setBytes 只收不到 4 KB 的数据,请改用 DeviceBuffer")
        return arg


def _reject_scalar(arg, pname, want, writable):
    """launch 不收的参数:按它错在哪儿抛 TypeError。合法的标量(类型和声明对上、kernel 不写这个槽位)launch 已经收了,
    走不到这里,所以这个函数总是抛错。"""
    want_name = _MSL_TYPE_NAMES.get(want, f"MTLDataType {want}")
    if isinstance(arg, np.ndarray):
        hint = "数组要先用 to_device() 变成 DeviceBuffer。"
    elif writable:   # setBytes 的那份拷贝 GPU 写了也拿不回来,而且只有 4 个字节,一写就出界
        hint = "kernel 会写这个参数(它是 device 指针),只能传 DeviceBuffer。"
    elif type(arg) in _SCALAR_TYPES:
        hint = "GPU 按声明的类型解释这几个字节,类型必须对上。"
    elif isinstance(arg, float):   # Python float 和 np.float64(它是 float 的子类)
        hint = "这是 64 位浮点。Apple GPU 没有 fp64,请写 np.float32(x)。"
    elif type(arg) in (int, bool):
        hint = ("Python int 没有固定位宽,而 C/MSL 的参数都有确定类型,运行时不替你猜。"
                "按 kernel 的声明写 np.uint32(n) 或 np.int32(n)。")
    else:
        hint = "只收 DeviceBuffer 和 np.float32 / np.int32 / np.uint32 标量。"
    raise TypeError(f"参数 {pname}(kernel 里是 {want_name})不收 {type(arg).__name__}:{hint}")


def _dim3(value, what):
    """int 或 1~3 个 int 的 tuple → (x, y, z),缺的维补 1,和 CUDA 的 dim3 一样。
    上限 2^32:MSL 里 [[threadgroup_position_in_grid]] 这些下标是 32 位 uint。
    两个、三个 Python int 的 tuple(第 3 层的矩阵乘都这样发)先走一条快路;别的(含不合法的)走下面的通用检查,报错原样。"""
    if type(value) is tuple:
        if len(value) == 3:
            x, y, z = value
            if type(x) is int and type(y) is int and type(z) is int and \
                    0 < x < _DIM_LIMIT and 0 < y < _DIM_LIMIT and 0 < z < _DIM_LIMIT:
                return value
        elif len(value) == 2:
            x, y = value
            if type(x) is int and type(y) is int and 0 < x < _DIM_LIMIT and 0 < y < _DIM_LIMIT:
                return (x, y, 1)
    dims = list(value) if isinstance(value, (tuple, list)) else [value]
    if not (1 <= len(dims) <= 3 and all(isinstance(d, (int, np.integer)) and 1 <= d < _DIM_LIMIT for d in dims)):
        raise ValueError(f"{what} 要是 1 到 2^32-1 的整数,或最多 3 个这样的整数组成的 tuple,收到 {value!r}。"
                         "算 block 个数要用整除 //,(n + 255) / 256 得到的是 float。")
    return tuple(int(d) for d in dims) + (1,) * (3 - len(dims))


def _begin():
    """开一个新的 command buffer 和它的 compute encoder(默认的串行类型:dispatch 按录入顺序一个接一个执行)。
    queue 里没结束的 command buffer 已有 64 个时,commandBuffer() 在这里阻塞,等 GPU 做完一个。"""
    global _open, _encoder, _encode
    with _metal.autorelease_pool():
        command_buffer = _queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        _encode = (encoder.setComputePipelineState_, encoder.setBuffer_offset_atIndex_, encoder.setBytes_length_atIndex_,
                   encoder.dispatchThreadgroups_threadsPerThreadgroup_)
        _encoder, _open = encoder, command_buffer


def flush():
    """把开着的 command buffer 交给 GPU:endEncoding、把这一批的 kernel 名字写进 label(出错时报出来)、commit,
    立刻返回,不等它跑完。没有开着的就什么都不做。

    launch 攒满 LAUNCH_BATCH 次、绑的 buffer 合计不少于 FLUSH_BYTES 时自动调(set_isolate_large(True) 时,录这种大 launch 之前也调一次);synchronize()(连同经过它的
    memcpy_*、view()、to_device、to_host)和 Launch.gpu_times() 也会先调它。想让 GPU 早点开始算(比如主机接下来要忙一阵、
    暂时不读结果)可以手动调。CUDA 的公开 API 里查不到对应的调用(见模块说明的「攒着再交」)。
    """
    global _open, _encoder, _encode
    if _encoder is None:
        return
    command_buffer, encoder, label = _open, _encoder, ", ".join(_names)
    _open = _encoder = _encode = None
    _names.clear()
    with _metal.autorelease_pool():
        encoder.endEncoding()   # 没 endEncoding 的 encoder 一被释放,Metal 直接 abort 整个进程
        command_buffer.setLabel_(label)
        command_buffer.commit()
    _reap()
    _in_flight.append(command_buffer)


def set_isolate_large(flag):
    """绑的 buffer 合计不少于 FLUSH_BYTES 的 launch 要不要单独占一个 command buffer,返回之前的值。改之前先 flush()。
    False(默认):它录进开着的 command buffer,连同之前攒着的一起立刻提交。True:先把攒着的提交,它自己再单独提交。
    哪个快看负载,也看 kernel 的组成,实测数字见模块说明的「攒着再交」:CartPole 的反向 True 慢 30% 到 45%;小 GPT 的中、大配置
    起初 True 快 4% 左右,反向做了几处合并之后 True 不再快(大配置反而慢 2.5%)。
    CUDA 运行时没有对应的调用。
    """
    global ISOLATE_LARGE
    flush()
    previous, ISOLATE_LARGE = ISOLATE_LARGE, bool(flag)
    return previous


def set_launch_batch(n):
    """一个 command buffer 最多攒几次 launch,返回之前的值。改之前先 flush(),已经攒着的按旧规矩交出去。

    n = 1 时每次 launch 一个 command buffer、录完立刻 commit:要精确量单次 launch,或者要看几次 launch 在 GPU 上
    有没有重叠时用(bench/matmul_ladder.py 就是)。默认值 16,环境变量 OPENCUDA_LAUNCH_BATCH 可以改(在 import
    之前设)。CUDA 运行时没有对应的调用。
    """
    global LAUNCH_BATCH
    n = operator.index(n)
    if n < 1:
        raise ValueError(f"launch batch 要是正整数,收到 {n}")
    flush()
    previous, LAUNCH_BATCH = LAUNCH_BATCH, n
    return previous


class Launch:
    """一次 launch 的回执,用来计时。

    CUDA 的做法是 kernel 前后各 cudaEventRecord 一次,再 cudaEventSynchronize(stop)、
    cudaEventElapsedTime(&ms, start, stop)。Metal 的 command buffer 自带 GPU 开始和结束的时间戳
    (GPUStartTime / GPUEndTime),这里读的是这次 launch 所在的那个 command buffer 的。攒着交的时候,同一个
    command buffer 里还有同一批的其他 launch(最多 LAUNCH_BATCH 次),量到的是整批;要量单次 launch,或者要看几次
    launch 在 GPU 上有没有重叠,先 set_launch_batch(1),一个 command buffer 就只装这一次 dispatch。
    """

    def __init__(self, command_buffer):
        self._command_buffer = command_buffer

    def elapsed_ms(self):
        """等这次 launch 跑完,返回它所在的 command buffer 在 GPU 上花的毫秒数。"""
        start, end = self.gpu_times()
        return (end - start) * 1e3

    def gpu_times(self):
        """等这次 launch 跑完,返回它所在的 command buffer 在 GPU 上开始、结束的时刻(秒,主机时钟)。还没提交的先 flush()。
        CUDA 没有直接对应的调用:cudaEventElapsedTime 只给两个 event 之间的差,要比较几次 launch 的时间区间,
        得让每个 event 都和同一个参照 event 求差。bench/ 用这两个时刻看几次 launch 有没有重叠。"""
        cb = self._command_buffer
        if cb is _open:
            flush()
        cb.waitUntilCompleted()
        if cb.status() == _metal.STATUS_ERROR:
            synchronize()   # 还没报过的错在这里报并清账,免得下次 synchronize 再报一遍
            raise KernelError(_describe(cb))
        return cb.GPUStartTime(), cb.GPUEndTime()


def synchronize():
    """对应 cudaDeviceSynchronize():先 flush(),把攒着的 launch 交出去,再等所有已提交的 kernel 跑完。
    和 CUDA 一样,异步 launch 出的错到这一步才报:有 command buffer 以 error 结束就抛 KernelError,
    消息里带那个 command buffer 装了哪些 kernel。

    和 CUDA 不同,这里报过就清账,之后的 launch 照常提交。CUDA 里 kernel 非法访存
    (cudaErrorIllegalAddress)这类错是 sticky 的,之后所有 CUDA 调用都返回同一个错,只能重启进程。
    Metal 也不是无条件放行:进程反复让 GPU 超时或卡死,会被吊销访问(MTLCommandBufferErrorAccessRevoked)。
    """
    flush()
    for cb in _in_flight:
        cb.waitUntilCompleted()
    for cb in _in_flight:   # 都等完了,整张表一个个查完再清空,出错的一个不漏
        if cb.status() == _metal.STATUS_ERROR:
            _errors.append(_describe(cb))
    _in_flight.clear()
    if _errors:
        message = "\n".join(_errors)
        _errors.clear()
        raise KernelError(f"有 kernel 在 GPU 上出错:\n{message}")


def _reap():
    """从在途表的表头起,把已结束的 command buffer 摘掉,出错的记进 _errors;碰到第一个还没结束的就停。
    每次 flush 都调,只看表头,不随在途的个数变慢(以前每次 launch 扫全表,在途多时一次 5 到 8 µs)。
    同一个 queue 上的 command buffer 按 commit 顺序开始,没按这个顺序结束的,要等它前面的都结束了才摘;
    在那之前它留在表里,出了错也到那时(或 synchronize())才记下。没结束的最多 64 个(queue 的上限,
    见 test_launch_blocks_at_64_in_flight),synchronize() 会把整张表清空。
    """
    while _in_flight:
        status = _in_flight[0].status()
        if status == _metal.STATUS_ERROR:
            _errors.append(_describe(_in_flight[0]))
        elif status != _metal.STATUS_COMPLETED:
            break
        del _in_flight[0]


def _describe(cb):
    """出错的 command buffer 的说明:Metal 给的错误详情,加上这个 command buffer 里的 kernel(flush 时写进 label)。"""
    error = cb.error()
    text = str(error.localizedDescription()) if error is not None else "(Metal 没给错误详情)"
    label = cb.label()
    return f"{text}[这个 command buffer 里的 kernel:{label}]" if label else text


@atexit.register
def _flush_at_exit():
    """进程退出时还开着的 encoder 要先 endEncoding 并提交:没 endEncoding 的 encoder 一被释放,Metal 直接 abort
    整个进程。只提交,不等它跑完,和以前「launch 完不 synchronize 就退出」一样。"""
    flush()


# ---------------------------------------------------------------- 便利层
# 下面两个函数只是把 malloc / memcpy 拼在一起,CUDA 运行时里没有对应的调用。

def to_device(array):
    """malloc + memcpy_htod:把 numpy 数组拷进一块新的 DeviceBuffer。"""
    array = _host_array(array)
    buf = malloc(array.nbytes)
    memcpy_htod(buf, array)
    return buf


def to_host(buf, dtype, shape):
    """np.empty + memcpy_dtoh:先等 GPU 跑完,再拷出一个新的主机数组(拷贝,不是视图)。"""
    out = np.empty(shape, dtype=_check_dtype(dtype))
    memcpy_dtoh(out, buf)
    return out
