"""管道代码:让 Python 够到 Metal API。不属于四层,其他文件都不直接碰 Objective-C。

选的路:只用 pyobjc-core(``import objc``),不装 pyobjc-framework-Metal。

pyobjc-core 能在运行时加载任何系统 framework,并靠 Objective-C runtime 里的类型
编码自动猜出方法签名。Metal 的大部分调用这样就能直接用,第 2 层里写的
``device.newBufferWithLength_options_(n, 0)`` 就是 ``[device newBufferWithLength:n options:0]``。
猜不对的只有几处,在这里手工补「元数据」(官方 framework 包本来就是干这个的):

1. ``NSError **`` 出参。不登记的话 PyObjC 把它当普通指针传 NULL,编译错误原文就丢了。
   登记成 out 参数之后,调用返回 ``(结果, error)`` 元组。
2. 实例方法 ``-new...`` 返回的是已经 retain 过的对象(调用者拥有)。本机的 pyobjc-core 11.1
   只对 alloc/copy/mutableCopy 和类方法 ``+new...`` 知道这一点(12.2.3 起修了,见其 changelog
   issue 690。这份登记声明的是同一件事,升级后应当无害,但没在新版本上实测;升级后先跑
   test_malloc_free_does_not_leak)。不登记的话每个 MTLBuffer 多 retain 一次,free 之后显存
   永远不还。实测:malloc/free 1 MB 两百次,漏了 200 MB。
3. ``void *``。这个其实不用补,但要知道:PyObjC 把 ``void *`` 当无符号整数,也就是地址
   (changelog 1.4 版起参数如此,返回值实测也一样)。所以 ``-[MTLBuffer contents]`` 直接返回 int,
   ``setBytes:length:atIndex:`` 也收 int 地址。
   地址转 numpy 零拷贝视图用 ``__array_interface__``,不需要 ctypes。

``MTLSize`` 按值传参不用补:PyObjC 从类型编码 ``{?=QQQ}`` 认出结构体,传 3 元组就行。
首选走通了,所以没写退路 ctypes + libobjc。那条路每个调用都要手写 objc_msgSend 的签名,
读起来比 Metal 本身还难懂。
"""
import objc
import numpy as np

# Metal.framework 不在 PyObjC 自带的包里,手工加载。MTLCreateSystemDefaultDevice 是 C 函数,
# 头文件标了 NS_RETURNS_RETAINED,所以登记 already_retained。
_fns = {}
_bundle = objc.loadBundle("Metal", _fns, bundle_path="/System/Library/Frameworks/Metal.framework")
objc.loadBundleFunctions(_bundle, _fns, [
    ("MTLCreateSystemDefaultDevice", b"@", "", {"retval": {"already_retained": True}}),
])

_NEW = {"already_retained": True}      # 坑 2:new 开头的实例方法,返回值已 retain
_OUT = {"type_modifier": objc._C_OUT}  # 坑 1:NSError ** 是出参
# 参数下标从 0 数起,0 和 1 是隐藏的 self 和 _cmd,所以第一个显式参数是 2。
_METADATA = {
    b"newCommandQueue": {"retval": _NEW},
    b"newBufferWithLength:options:": {"retval": _NEW},
    b"newFunctionWithName:": {"retval": _NEW},
    b"newLibraryWithSource:options:error:": {"retval": _NEW, "arguments": {4: _OUT}},
    b"newComputePipelineStateWithFunction:options:reflection:error:":
        {"retval": _NEW, "arguments": {4: _OUT, 5: _OUT}},
}
# Metal 对象是私有类(如 AGXG17XFamilyBuffer)实现的协议,登记在 NSObject 上,子类都能查到。
# 不登记在具体类上:开了 Metal API 校验(MTL_DEBUG_LAYER=1)时类会换成 MTLDebugDevice 之类。
# 对别的类也不会登错:按 Cocoa 命名约定,任何 new 开头的方法都返回调用者拥有的对象。
for _sel, _meta in _METADATA.items():
    objc.registerMetaDataForSelector(b"NSObject", _sel, _meta)

MTLCompileOptions = objc.lookUpClass("MTLCompileOptions")
autorelease_pool = objc.autorelease_pool   # 收走 commandBuffer 等 autorelease 对象

# 头文件(MTLResource.h、MTLLibrary.h、MTLDevice.h、MTLArgument.h、MTLDataType.h、
# MTLCommandBuffer.h)里的常量,PyObjC 没有 framework 包就拿不到,照抄数值。
# 资源选项只设存储模式,其余位是 0:默认 CPU 缓存模式、默认 hazard tracking(buffer 的默认
# 是 tracked,第 2 层的执行顺序靠它)。
RESOURCE_STORAGE_MODE_SHARED = 0       # MTLStorageModeShared << MTLResourceStorageModeShift
MATH_MODE_SAFE = 0                     # MTLMathModeSafe
MATH_FUNCTIONS_PRECISE = 1             # MTLMathFloatingPointFunctionsPrecise
PIPELINE_OPTION_BINDING_INFO = 1 << 0  # MTLPipelineOptionBindingInfo
BINDING_TYPE_BUFFER = 0                # MTLBindingTypeBuffer
BINDING_ACCESS_READ_ONLY = 0           # MTLBindingAccessReadOnly
DATA_TYPE_STRUCT, DATA_TYPE_FLOAT, DATA_TYPE_INT, DATA_TYPE_UINT = 1, 3, 29, 33
STATUS_COMPLETED, STATUS_ERROR = 4, 5  # MTLCommandBufferStatus
LANGUAGE_VERSION_4_0 = (4 << 16) + 0   # MTLLanguageVersion4_0


def default_device():
    """MTLCreateSystemDefaultDevice():拿到这台 Mac 的 GPU。"""
    device = _fns["MTLCreateSystemDefaultDevice"]()
    if device is None:
        raise RuntimeError("没有找到支持 Metal 的 GPU")
    return device


class _HostView:
    """给 numpy 的中间人:``__array_interface__`` 告诉 numpy 数据在哪个地址、什么形状。

    numpy 把这个对象存进数组的 ``.base``,于是视图活着,``owner``(MTLBuffer)就活着。
    """

    def __init__(self, owner, address, dtype, shape):
        self.owner = owner
        self.__array_interface__ = {"version": 3, "shape": tuple(shape),
                                    "typestr": np.dtype(dtype).str, "data": (address, False)}


def host_view(mtl_buffer, dtype, shape):
    """把 MTLBuffer 的 contents 指针包成 numpy 数组,不拷贝。"""
    return np.asarray(_HostView(mtl_buffer, mtl_buffer.contents(), dtype, shape))


def address_of(array):
    """numpy 数组数据的地址(int),给收 ``void *`` 的方法用。调用期间调用方要拿住数组。"""
    return array.__array_interface__["data"][0]
