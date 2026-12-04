"""第 2 层:运行时,对应 CUDA 的 libcudart。

CUDA 主机端的四件事 —— cudaMalloc 申请显存、cudaMemcpy 搬数据、kernel<<<grid, block>>>(...)
发射、cudaDeviceSynchronize 等它跑完 —— 这里用 Metal 各做一个最小版。和 CUDA 有三点不同:

* 统一内存。CPU 和 GPU 共用物理内存,storageModeShared 的 MTLBuffer 两边看到的是同一批字节,
  所以 memcpy 只是主机上的普通拷贝,不走 PCIe。剩下的问题只有一个:要不要先等 GPU。
* 命令先录再交。CUDA 一句 <<<>>> 就进了 stream;Metal 要从 command queue 拿一个
  command buffer,用 compute encoder 录下 pipeline、每个槽位的 buffer、threadgroup 个数,
  再 commit。这里每次 launch 用一个 command buffer,只装一次 dispatch。
* 顺序的来源。唯一的 MTLCommandQueue 充当默认 stream。CUDA 同一 stream 里的操作按入队顺序
  一个接一个执行(Programming Guide 2.5.2),不管碰不碰同一块内存。Metal 对同一 queue 只保证
  按 commit 顺序「开始」(MTLCommandBuffer.commit 文档),碰不同 buffer 的两次 launch 可以在
  GPU 上重叠。后一个 kernel 能读到前一个写完的结果,靠的是 hazard tracking:直接从 device 建的
  buffer 默认开着,有命令写它时,后面用到它的命令要等写完才跑(MTLHazardTrackingMode 文档;
  只管 setBuffer 直接绑定的 buffer,只对 MTLCommandQueue 生效)。结果和 CUDA 一样,计时可能重叠。
"""
import operator
import os

import numpy as np

from . import _metal, layer1_cuda_dialect


class CompileError(RuntimeError):
    """MSL 源码编译失败,对应 nvcc / NVRTC 报错。消息里带 Metal 编译器的原文。"""


class KernelError(RuntimeError):
    """已提交的 kernel 在 GPU 上以错误结束,对应 cudaDeviceSynchronize 返回的错误码。"""


_device = _metal.default_device()
_queue = _device.newCommandQueue()   # 唯一的默认 stream
_in_flight = []   # 已 commit、还没确认结束的 command buffer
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

        取视图时先 synchronize()(这块内存可能刚从缓存里拿出来,上一个用户排队中的 kernel 还在读写它)。之后再 launch 的 kernel
        视图**不会**等:没跑完时读到旧值或半新半旧,写会和它抢同一块内存;先 synchronize(),或改用 memcpy_dtoh / to_host。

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
    再拷,否则还在跑的 kernel 会读到新数据。
    """
    src = _host_array(src)
    _check_fits(src.nbytes, dst)
    synchronize()
    dst._host(np.uint8, src.nbytes)[:] = src.reshape(-1).view(np.uint8)


def memcpy_dtoh(dst, src):
    """对应 cudaMemcpy(dst, src, dst.nbytes, cudaMemcpyDeviceToHost)。

    同样排在默认 stream 里之前的 kernel 后面;「API synchronization behavior」说 device 到 host 的拷贝
    "returns only once the copy has completed"。所以这里先 synchronize(),再拷。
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
_MSL_TYPE_NAMES = {_metal.DATA_TYPE_FLOAT: "float", _metal.DATA_TYPE_INT: "int",
                   _metal.DATA_TYPE_UINT: "uint"}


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
                        int(b.access()) != _metal.BINDING_ACCESS_READ_ONLY) for b in bindings)
        indices = [b[0] for b in found]
        if indices != list(range(len(found))):
            raise CompileError(f"{name}:[[buffer(i)]] 要从 0 开始连续编号,launch 的第 i 个参数"
                               f"绑到 buffer(i)。现在是 {indices}")
        self.params = [(pname, dtype, writable) for _, pname, dtype, writable in found]

    def launch(self, grid, block, *args):
        """对应 kernel<<<grid, block>>>(args...)。

        grid 是 block 的个数(gridDim;Metal 叫 threadgroups per grid),block 是每个 block 的
        线程数(blockDim;threads per threadgroup)。都可以是 int 或最多 3 维的 tuple,
        原样交给 dispatchThreadgroups:threadsPerThreadgroup:。

        第 i 个参数绑到 [[buffer(i)]]:DeviceBuffer 用 setBuffer 传指针;np.float32 / np.int32 /
        np.uint32 标量用 setBytes 把字节抄进 command buffer,就像 CUDA 把参数按值打包。
        反射分不出 constant uint& n 和 device const float* x,标量和指针传错位置只能查出一部分
        (类型不符、kernel 会写的槽位传了标量),和 CUDA 一样要自己对准。

        和 <<<>>> 一样是异步的:录好、commit,立刻返回。返回的 Launch 可以用来计时。
        """
        grid, block = _dim3(grid, "grid"), _dim3(block, "block")
        threads = block[0] * block[1] * block[2]
        if threads > self.max_threads_per_block:
            raise ValueError(f"block 有 {threads} 个线程,超过了 {self.name} 的上限 maxTotalThreadsPerThreadgroup"
                             f" = {self.max_threads_per_block}(CUDA 里是 cudaFuncAttributes.maxThreadsPerBlock)")
        bindings = self._bind(args)   # 参数全部检查完,再开始录命令
        with _metal.autorelease_pool():
            command_buffer = _queue.commandBuffer()
            encoder = command_buffer.computeCommandEncoder()
            try:
                encoder.setComputePipelineState_(self._pipeline)
                for index, (mtl_buffer, scalar) in enumerate(bindings):
                    if mtl_buffer is not None:
                        encoder.setBuffer_offset_atIndex_(mtl_buffer, 0, index)
                    else:
                        encoder.setBytes_length_atIndex_(_metal.address_of(scalar), scalar.nbytes, index)
                encoder.dispatchThreadgroups_threadsPerThreadgroup_(grid, block)
            finally:   # 没 endEncoding 的 encoder 一被释放,Metal 直接 abort 整个进程
                encoder.endEncoding()
            command_buffer.commit()
        _reap()
        _in_flight.append(command_buffer)
        return Launch(command_buffer)

    def _bind(self, args):
        if len(args) != len(self.params):
            names = ", ".join(param[0] for param in self.params)
            raise TypeError(f"{self.name} 声明了 {len(self.params)} 个参数({names}),launch 传了 {len(args)} 个")
        return [(arg._alive(), None) if isinstance(arg, DeviceBuffer) else (None, _scalar(arg, *param))
                for arg, param in zip(args, self.params)]


def _scalar(arg, pname, want, writable):
    """检查一个标量参数,转成 0 维数组(setBytes 要的是它的地址)。"""
    want_name = _MSL_TYPE_NAMES.get(want, f"MTLDataType {want}")
    if isinstance(arg, np.ndarray):
        hint = "数组要先用 to_device() 变成 DeviceBuffer。"
    elif writable:   # setBytes 的那份拷贝 GPU 写了也拿不回来,而且只有 4 个字节,一写就出界
        hint = "kernel 会写这个参数(它是 device 指针),只能传 DeviceBuffer。"
    elif type(arg) in _SCALAR_TYPES:
        if _SCALAR_TYPES[type(arg)] == want:
            return np.array(arg)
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
    上限 2^32:MSL 里 [[threadgroup_position_in_grid]] 这些下标是 32 位 uint。"""
    dims = list(value) if isinstance(value, (tuple, list)) else [value]
    if not (1 <= len(dims) <= 3 and all(isinstance(d, (int, np.integer)) and 1 <= d < 2**32 for d in dims)):
        raise ValueError(f"{what} 要是 1 到 2^32-1 的整数,或最多 3 个这样的整数组成的 tuple,收到 {value!r}。"
                         "算 block 个数要用整除 //,(n + 255) / 256 得到的是 float。")
    return tuple(int(d) for d in dims) + (1,) * (3 - len(dims))


class Launch:
    """一次 launch 的回执,用来计时。

    CUDA 的做法是 kernel 前后各 cudaEventRecord 一次,再 cudaEventSynchronize(stop)、
    cudaEventElapsedTime(&ms, start, stop)。Metal 的 command buffer 自带 GPU 开始和结束的时间戳
    (GPUStartTime / GPUEndTime),而这里一次 launch 正好一个 command buffer。
    """

    def __init__(self, command_buffer):
        self._command_buffer = command_buffer

    def elapsed_ms(self):
        """等这次 launch 跑完,返回它在 GPU 上花的毫秒数。"""
        start, end = self.gpu_times()
        return (end - start) * 1e3

    def gpu_times(self):
        """等这次 launch 跑完,返回 GPU 开始、结束的时刻(秒,主机时钟)。CUDA 没有直接对应的调用:
        cudaEventElapsedTime 只给两个 event 之间的差,要比较几次 launch 的时间区间,得让每个 event 都和同一个
        参照 event 求差。bench/ 用这两个时刻看几次 launch 有没有重叠。"""
        cb = self._command_buffer
        cb.waitUntilCompleted()
        if cb.status() == _metal.STATUS_ERROR:
            synchronize()   # 还没报过的错在这里报并清账,免得下次 synchronize 再报一遍
            raise KernelError(_describe(cb))
        return cb.GPUStartTime(), cb.GPUEndTime()


def synchronize():
    """对应 cudaDeviceSynchronize():等所有已提交的 kernel 跑完。和 CUDA 一样,异步 launch
    出的错到这一步才报:有 command buffer 以 error 结束就抛 KernelError。

    和 CUDA 不同,这里报过就清账,之后的 launch 照常提交。CUDA 里 kernel 非法访存
    (cudaErrorIllegalAddress)这类错是 sticky 的,之后所有 CUDA 调用都返回同一个错,只能重启进程。
    Metal 也不是无条件放行:进程反复让 GPU 超时或卡死,会被吊销访问(MTLCommandBufferErrorAccessRevoked)。
    """
    for cb in _in_flight:
        cb.waitUntilCompleted()
    _reap()
    if _errors:
        message = "\n".join(_errors)
        _errors.clear()
        raise KernelError(f"有 kernel 在 GPU 上出错:\n{message}")


def _reap():
    """把已结束的 command buffer 移出在途列表,出错的记进 _errors。每次 launch 都调,所以列表
    只装没跑完的,不会无限增长(Metal 本身也限制一个 queue 最多 64 个未完成的 command buffer)。
    """
    running = []
    for cb in _in_flight:
        status = cb.status()
        if status == _metal.STATUS_ERROR:
            _errors.append(_describe(cb))
        elif status != _metal.STATUS_COMPLETED:
            running.append(cb)
    _in_flight[:] = running


def _describe(cb):
    error = cb.error()
    return str(error.localizedDescription()) if error is not None else "(Metal 没给错误详情)"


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
