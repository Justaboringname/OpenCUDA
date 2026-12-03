# 第 1 层:kernel(CUDA C++ ↔ Metal Shading Language)

这个目录里每个 `.metal` 文件顶部都放了等价的 CUDA 写法。下面是读这些文件要用到的对照表。
MSL 的属性名核对过 Metal Shading Language Specification 4.1(2026-06-04 版)表 5.8 和 6.10.1 节,
CUDA 一侧核对过 CUDA Programming Guide 的 C++ Language Extensions 一章。
注意编译时用的语言版本不是 4.1:第 2 层 `compile()` 不设版本时用 Metal 的默认值,本机实测是 2.3
(`__METAL_VERSION__` 为 230),这里的文件都按它编译通过;只有 `matmul_mpp.metal` 要 Metal 4 的
`<metal_tensor>` 和 MPP,第 3 层按 4.0 编它。

| CUDA | MSL | 备注 |
|---|---|---|
| `__global__ void f(...)` | `kernel void f(...)` | |
| `float* p`(参数) | `device float* p [[buffer(i)]]` | 指针要写地址空间。槽位 i 由主机端绑定 |
| 按值传的标量参数 | `constant float& a [[buffer(i)]]` | 主机端用 `setBytes` 把值抄进去 |
| `threadIdx` | `[[thread_position_in_threadgroup]]` | 带属性的参数,类型 `uint` / `uint2` / `uint3` |
| 一维 block 的 `threadIdx.x`,或线性编号 `threadIdx.y * blockDim.x + threadIdx.x` | `[[thread_index_in_threadgroup]]` | 永远是标量。规范 5.2.3.6 节给的公式是 ly·Sx + lx。见下方说明 3 |
| `blockIdx` | `[[threadgroup_position_in_grid]]` | |
| `blockDim` | `[[threads_per_threadgroup]]` | 见下方说明 1 |
| `gridDim` | `[[threadgroups_per_grid]]` | |
| `blockIdx * blockDim + threadIdx` | `[[thread_position_in_grid]]` | CUDA 里要自己算,MSL 有现成的 |
| `__shared__ float s[256];` | `threadgroup float s[256];` | 在 kernel 函数体里声明,本组线程共享,组结束就没了 |
| kernel 里的局部数组 `float acc[8];` | `float acc[8];` | thread 地址空间,每个线程一份(规范 4.3 节),编译器尽量放进寄存器 |
| `#define TILE 32`(编译期常量) | `constant constexpr uint TILE = 32;` | `#define` 两边都能用。文件作用域的变量必须放 `constant` 地址空间(规范第 4 章开头),漏写编译报错 |
| `__syncthreads()` | `threadgroup_barrier(mem_flags::mem_threadgroup)` | 见下方说明 2 |
| warp,`warpSize`(32) | SIMD-group,`[[threads_per_simdgroup]]` | 本机 M5 Max 上也是 32。见下方说明 4 |
| `kernel<<<grid, block>>>(args)` | `dispatchThreadgroups:threadsPerThreadgroup:` | 在第 2 层 `Kernel.launch` 里 |
| `__device__ float f(...)` | 普通的 C++ 函数 | 在 GPU 上执行、由 kernel 或其他 GPU 函数调用的辅助函数,MSL 里不用修饰;指针参数照样写地址空间,引用写 `thread float&`(见 `softmax_xent.metal`) |
| `expf`、`logf`、`fmaxf` | `exp`、`log`、`fmax` | MSL 靠重载区分类型,不带 `f` 后缀。MSL 另有 `max`,但规范只对 `fmax` 写明「一个参数是 NaN 就返回另一个」,和 `fmaxf` 一致,所以用 `fmax`。精确版还是快速版看编译选项,见第 2 层 `compile()` |
| warp 编号 `threadIdx.x / 32`、lane 编号 `threadIdx.x % 32` | `[[simdgroup_index_in_threadgroup]]`、`[[thread_index_in_simdgroup]]` | 见 `matmul_simdgroup.metal` |
| `__half`、`__float2half(x)` | `half`、`half(x)` | 都是舍入到最近、一样近取偶;本机实测 `float_to_half` 和 numpy 的 `astype(np.float16)` 逐位相同 |
| `nvcuda::wmma`:`fragment`、`fill_fragment`、`load_matrix_sync`、`mma_sync`、`store_matrix_sync` | `simdgroup_float8x8`、`make_filled_simdgroup_matrix`、`simdgroup_load`、`simdgroup_multiply_accumulate`、`simdgroup_store` | 一个 warp / SIMD-group 合起来算一个小矩阵的乘加。见下方说明 5 |
| kernel 里调用的块级 GEMM:cuBLASDx | Metal 4 的 `mpp::tensor_ops::matmul2d` | 不是主机端的 `cublasSgemm`(Apple 这边对应 MPS 的 `MPSMatrixMultiplication`)。见下方说明 6 |

1. `[[threads_per_threadgroup]]` 给的是**这个组实际的**线程数。用 `dispatchThreads` 发射时,
   网格边上的组可能比指定的小,完全对应 CUDA `blockDim` 的是 `[[dispatch_threads_per_threadgroup]]`。
   本项目只用 `dispatchThreadgroups`,每个组都是满的,两者相等。
2. `__syncthreads()` 同时保证本 block 对全局内存和共享内存的写入互相可见,严格的等价物是
   `threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)`。归约只在 threadgroup 内存里交换数据,
   所以只写 `mem_threadgroup`。两边的规矩相同:如果屏障写在条件分支里,组内所有线程都得走进这个分支。
3. 位置类属性(`thread_position_in_grid`、`thread_position_in_threadgroup`、`threads_per_threadgroup`、
   `threadgroup_position_in_grid` 等)要么都声明成标量,要么都是分量数相同的向量(分量数要一致写在规范 5.2.3.6 节末尾的 Notes 里;标量和向量不能混用这一条规范没明写,是编译器的报错写明的)。
   一维 block 配二维 grid 时,写 `uint tid [[thread_position_in_threadgroup]]` 加 `uint2 [[threadgroup_position_in_grid]]`
   会编译失败("expecting input declarations with either all scalar types or all vector types with the same number
   of elements")。`[[thread_index_in_threadgroup]]` 不受这条限制,`matmul_reg1d.metal` 用的就是它。
4. 一个 block 怎样分成 SIMD-group,规范只说由实现决定(5.2.3.6 节,"implementation-defined fashion")。
   本机实测 16×16、32×32、12×5、8×4 的 block 都按线性编号 ly·Sx + lx 每 32 个一组,和 CUDA 一样
   (CUDA Programming Guide 3.2.2.2 节:每个 warp 由编号连续递增的线程组成,第一个 warp 含 0 号线程)。
   矩阵乘的访存要不要「合并」,就看同一组的 32 个线程读的地址挨得多近,见 `matmul_uncoalesced.metal`。
5. 名字一一对得上,硬件和精度对不上。wmma 走 Tensor Core(编程指南 5.4.11 节:"C++ warp matrix operations
   leverage Tensor Cores"),没有 float × float:half 输入是 16×16×16 等三种形状,float 输入只能走 tf32
   (只有 16×16×8,要先用 `__float_to_tf32` 转)。`simdgroup_float8x8` 是真的 float,只有 8×8×8;Apple 的
   技术讲座 "Accelerate your machine learning workloads with the M5 and A19 GPUs" 的演示里,simdgroup_matrix
   写的版本 "neural accelerator utilization is 0%",在 ALU 上算。
6. matmul2d 是一个 threadgroup 的线程在 kernel 里合作调用的块级 GEMM,和 cuBLASDx 是同一类东西(cuBLASDx 文档:
   "perform selected linear algebra functions known from cuBLAS inside your CUDA kernel")。按 MPP 编程指南,
   它是给 M5 的 Neural Accelerator 准备的接口;本项目看不到它实际用没用上加速器,只能从吞吐间接推断,
   见 `matmul_mpp.metal`。它的 SIMD-group 个数写在类型里(`execution_simdgroups<4>`),发射的线程数对不上是
   未定义行为,第 3 层固定按 128 个线程发射。

本项目自己的约定:参数顺序是尺寸在前、标量其次、指针最后(和 cuBLAS 一样尺寸先行),`[[buffer(i)]]` 从 0 开始
按声明顺序编号,`launch` 的第 i 个参数绑到 `buffer(i)`。每个 kernel 都检查越界,因为 grid × block 常常多于元素数。

## CUDA 方言垫片

`opencuda/layer1_cuda_dialect.py` 把上表的大部分行机械地执行一遍:一小块 CUDA C++ 子集 → MSL,再由第 2 层的
`compile_cuda()` 编译(CUDA 一侧的对应物是运行时编译的 NVRTC)。子集是什么、每条规则对应表里哪一行,写在那个文件开头;
超出子集的写法报 `CudaDialectError`,带行号。不在子集里的是 warp / SIMD-group、wmma、cuBLASDx、`__half` 这几行。
它和手写的 kernel 有三处写法不同:`threadIdx` 这四个内置变量变成同名的 `uint3` 参数,函数体不用改,下标照 CUDA 的写法
自己算,不用 `[[thread_position_in_grid]]`、`[[thread_index_in_threadgroup]]` 这类 MSL 才有的现成属性;`__syncthreads()`
翻成说明 2 里的严格等价写法 `mem_flags::mem_device | mem_flags::mem_threadgroup`;开头不写 `using namespace metal`,
只用 `using` 引入要用的几个名字,免得 MSL 标准库里 CUDA 没有的同名函数(`sign`、`clamp`……)在重载决议里顶替用户写的函数。

垫片最要紧的承诺是不悄悄翻错:Metal 编得过、意思却和 CUDA 不同的写法要报错。这类写法比想象的多:不带 `f` 的小数常量
(包括十六进制的 `0x1p-3`)、`max`、`sizeof(threadIdx)`(CUDA 12 字节,MSL 16 字节),还有能绕过逐词检查的
`##` 拼接、行尾 `\` 续行和三连符 `??/`(本机 Metal 编译器会替换三连符,CUDA 不支持)。清单和「已知不保证」的几条
(数学函数的误差上限、非规格化数、C++ 未定义行为)写在 `layer1_cuda_dialect.py` 开头。

各文件顶部的「等价的 CUDA 写法」因此不再只是靠读:`tests/test_cuda_dialect.py` 把它们从注释里抽出来,经垫片翻译后在 GPU
上跑,和同名的手写 kernel 喂同样的输入、逐位比较全部 buffer;发射参数取自注释里的 `<<<>>>` 那一行,那一行本身也另有检查。
例外写在测试的跳过表里:`matmul_simdgroup.metal`(wmma 示意,half 输入,和 float 版本来就不等价)和 `matmul_mpp.metal`
(cuBLASDx 示意,不是完整的 kernel)。这仍然不等于被 nvcc 编译过:翻出来的代码是 Metal 编译器编的。
