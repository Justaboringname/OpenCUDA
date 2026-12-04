"""直接用 CUDA 的写法写 kernel,运行时翻成 MSL,在 Apple GPU 上跑。

opencuda/layer1_kernels/ 里的 kernel 是用 MSL(Metal Shading Language)手写的,每个 .metal 文件顶部放了等价的 CUDA 写法。
这个示例反过来:写 CUDA,交给 opencuda/layer1_cuda_dialect.py 翻成 MSL,再由第 2 层编译、发射。
垫片只认一小块 CUDA 子集(开头的 docstring 就是子集的说明书),要看的是两边具体差在哪几个字上。
它不是让 CUDA 程序跑在 Mac 上的兼容层;翻出来的代码是 Metal 编译器编的,不是 nvcc。

运行:python3 examples/cuda_dialect.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 让脚本找到 opencuda 包
from opencuda import layer2_runtime as rt
from opencuda.layer1_cuda_dialect import CudaDialectError, translate

# 1. CUDA 源码,和写在 .cu 文件里的一样:两个 __global__ kernel,一个 __device__ 函数。
#    block_sum_of_squares 让每个 block 求自己那 256 个数的平方和:先把数放进共享内存,
#    再每轮把后一半加到前一半上。这个循环要求 blockDim.x 是 2 的幂,任意 block 的写法见 reduce_sum.metal。
CUDA_SOURCE = """\
__global__ void saxpy(unsigned int n, float a, const float* x, float* y)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

__device__ float square(float v)
{
    return v * v;
}

__global__ void block_sum_of_squares(unsigned int n, const float* x, float* partial)
{
    __shared__ float s[256];                         // 本 block 的线程共用,block 结束就没了
    unsigned int t = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + t;
    s[t] = i < n ? square(x[i]) : 0.0f;              // 越界的线程填 0,不能提前 return
    __syncthreads();                                 // 全组都写完,才能读别人的槽位
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) s[t] += s[t + stride];
        __syncthreads();                             // 屏障在 if 外面,每个线程都要走到
    }
    if (t == 0) partial[blockIdx.x] = s[0];
}"""

# 2. 翻译,逐行对照。垫片保证输出和输入逐行对齐,所以可以一行对一行地比。
#    CUDA 里没有这一步:nvcc 直接认 CUDA C++。
msl = translate(CUDA_SOURCE)
header, body = msl.split("#line 1\n")
print("翻译器在开头加了三行。第二行只引入规则 6、8 要用的几个 metal 名字,不写 using namespace metal,")
print("免得 MSL 标准库里的同名函数顶替你写的 __device__ 函数;#line 1 让 Metal 编译器报错时用 CUDA 源码的行号:")
for line in (header + "#line 1").split("\n"):
    print("  + " + line)
print("\n逐行对照,- 是 CUDA,+ 是翻出来的 MSL,没改的行只印一次:\n")
cuda_lines, msl_lines = CUDA_SOURCE.split("\n"), body.split("\n")
assert len(cuda_lines) == len(msl_lines)
changed = 0
for c, m in zip(cuda_lines, msl_lines):
    if c == m:
        print("    " + c)
    else:
        print("  - " + c)
        print("  + " + m)
        changed += 1
print(f"\n{len(cuda_lines)} 行里改了 {changed} 行,改的只有这几样:")
print("  __global__ → kernel;参数补地址空间和 [[buffer(i)]] 槽位;用到的 threadIdx、blockIdx、blockDim")
print("  变成带属性的 uint3 参数(函数体里一个字不用改);__device__ 去掉;__shared__ → threadgroup;")
print("  __syncthreads() → threadgroup_barrier(...)。")

# 3. 编译。CUDA 里运行时编译源码字符串的是 NVRTC:
#    CUDA: nvrtcCreateProgram(&prog, src, ...); nvrtcCompileProgram(prog, ...); nvrtcGetPTX(...);
#          cuModuleLoadData(&module, ptx); cuModuleGetFunction(&f, module, "saxpy");
#    NVRTC 会改写(mangle)kernel 名,得写 extern "C",或用 nvrtcAddNameExpression / nvrtcGetLoweredName
#    查出改写后的名字;Metal 按原名取。
module = rt.compile_cuda(CUDA_SOURCE, "cuda_dialect")
saxpy = module.kernel("saxpy")
sum_sq = module.kernel("block_sum_of_squares")

# 4. 跑 saxpy,n 故意不是 256 的倍数。和手写的 MSL 版 saxpy.metal 喂同样的输入,结果应该逐位相同:
#    两边是同一串运算,只是写法不同。
n, block = 1_000_003, 256
grid = (n + block - 1) // block
rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, n).astype(np.float32)
y = rng.uniform(-1, 1, n).astype(np.float32)
a = np.float32(1.7)
d_x, d_y, d_y2 = rt.to_device(x), rt.to_device(y), rt.to_device(y)
saxpy.launch(grid, block, np.uint32(n), a, d_x, d_y)                   # CUDA: saxpy<<<grid, 256>>>(n, a, d_x, d_y);
rt.load_module("saxpy.metal").kernel("saxpy").launch(grid, block, np.uint32(n), a, d_x, d_y2)
from_cuda, from_msl = rt.to_host(d_y, np.float32, n), rt.to_host(d_y2, np.float32, n)
print(f"\nsaxpy:n = {n},grid = {grid},block = {block}")
print(f"  和手写的 MSL saxpy(saxpy.metal)逐位相同:{np.array_equal(from_cuda.view(np.uint32), from_msl.view(np.uint32))}")
print(f"  和 numpy 的最大误差:{float(np.max(np.abs(from_cuda - (a * x + y)))):.3g}"
      "(GPU 编译器可以把 a*x + y 融合成一次 FMA、只舍入一次,numpy 先乘后加,见 examples/saxpy.py)")
assert np.array_equal(from_cuda, from_msl)
assert np.allclose(from_cuda, a * x + y, rtol=1e-6, atol=1e-6)

# 5. 跑共享内存加屏障的那个。每个 block 写一个部分和,和 numpy(float64)逐个比。
#    这里只是对拍:numpy 不参与 GPU 那边的计算。
d_partial = rt.malloc(4 * grid)
sum_sq.launch(grid, block, np.uint32(n), d_x, d_partial)              # CUDA: block_sum_of_squares<<<grid, 256>>>(...);
partial = rt.to_host(d_partial, np.float32, grid)
want = np.add.reduceat(x.astype(np.float64) ** 2, np.arange(0, n, block))
rel = float(np.max(np.abs(partial - want) / want))
print(f"\nblock_sum_of_squares:{grid} 个部分和,和 numpy 的最大相对误差 {rel:.2g}")
print(f"  最后一个 block 只管 {n - (grid - 1) * block} 个数,越界的线程填了 0:GPU {partial[-1]:.6f},numpy {want[-1]:.6f}")
assert np.allclose(partial, want, rtol=1e-5)

# 6. 超出子集的写法会报错,指出哪一行、哪个写法。这一条尤其要紧:0.1 不带 f,在 CUDA 里是 double,
#    表达式按 fp64 算;MSL 没有 double,Metal 编译器会一声不吭地把它当成 float。垫片不让它悄悄过去。
try:
    translate("__global__ void scale(float* y)\n{\n    y[threadIdx.x] *= 0.1;\n}")
except CudaDialectError as error:
    print(f"\n超出子集时的报错:\n{error}")

rt.free(d_x)
rt.free(d_y)
rt.free(d_y2)
rt.free(d_partial)
print("\n对拍通过。注意:这只说明翻出来的代码在 Metal 上算对了,它没有被 nvcc 编译过;两边数学函数的误差上限、")
print("非规格化数的处理不同,不保证和 nvcc 编出来的逐位相同(见垫片开头的「已知不保证」)。")
