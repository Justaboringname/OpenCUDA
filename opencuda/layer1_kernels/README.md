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
| `expf`、`logf`、`fmaxf`、`sinf`、`cosf` | `exp`、`log`、`fmax`、`sin`、`cos` | MSL 靠重载区分类型,不带 `f` 后缀(垫片认的八个数学函数见 `layer1_cuda_dialect.py` 的规则 8)。MSL 另有 `max`,但规范只对 `fmax` 写明「一个参数是 NaN 就返回另一个」,和 `fmaxf` 一致,所以用 `fmax`。精确版还是快速版看编译选项,见第 2 层 `compile()` |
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

## GPT 用到的 kernel

上表是逐个语法点的对照;GPT 用到的 kernel 对应的是库函数,下面照 `attention.metal`、`layernorm.metal`、`adamw.metal`
的开头和 `opencuda/layer3_transformer.py` 的 docstring 列出(2026-12 对着官方文档核过)。标了「推出来的」两处,是从文档的定义
推出来的,文档里没有这句原话。

| 本仓库的 kernel | CUDA 一侧 | PyTorch |
|---|---|---|
| 批量矩阵乘 `bmm`(`attention.metal`) | `cublasSgemmStridedBatched`。行主序要把 A、B 对调、m、n 对调,转置标志跟着各自的矩阵走,写法见第 3 层 `bmm` 的 docstring | `torch.bmm(a, b)`,转置写成 `b.transpose(1, 2)` |
| 换轴 `permute0213`(`attention.metal`),拆头、并头用 | cuBLAS 没有对应的函数。cuDNN 里最接近的是 `cudnnTransformTensor`:输入的描述符按换过的轴写步长,拷出来就是换轴(推出来的);它从 cuDNN 9.0 起标成了 deprecated | `x.permute(0, 2, 1, 3).contiguous()` |
| 带因果掩码的按行 softmax:`causal_softmax_forward`、`causal_softmax_backward`(`attention.metal`) | 前向没有一个 cuDNN 调用直接对应:`cudnnSoftmaxForward` 只算 softmax,没有掩码,它的 alpha 乘在结果上,不缩放输入。反向对应 `cudnnSoftmaxBackward`,取 alpha = scale、beta = 0(推出来的);掩码不用另给,被遮住的格子 y 正好是 0 | `(x * scale).masked_fill(mask, float("-inf")).softmax(-1)`;`F.scaled_dot_product_attention(q, k, v, is_causal=True)` 把 QKᵀ、缩放、掩码、softmax、乘 V 合成一次调用 |
| LayerNorm:`layernorm_forward`、`layernorm_backward`(`layernorm.metal`) | cuBLAS 没有对应。cuDNN 旧 API 的 `cudnnNormalizationForwardTraining` 只有逐激活、逐通道两种模式(batch norm 的做法),也没有直接对应 | 前向 `torch.native_layer_norm(x, (cols,), gamma, beta, 1e-5)`,同样返回 (y, mean, rstd);反向是 aten 算子 `native_layer_norm_backward`,要写 `torch.ops.aten.native_layer_norm_backward` |
| AdamW 的一步 `adamw`(`adamw.metal`) | cuBLAS、cuDNN 里没有优化器 | `torch.optim.AdamW` 的 `step()` |

写法上和前面的 kernel 一样,只多了两处:`bmm` 用三维 grid,第三维(z)管第几组,CUDA 写 `dim3(gx, gy, batch)`、
MSL 用 `uint3 [[thread_position_in_grid]]` 的 `.z`;`causal_softmax` 和 LayerNorm 一个线程管一整行,T、C 上千时该换成
一行一个 block、在 block 内归约。LayerNorm 的 dγ、dβ 不在 kernel 里累加(所有线程都要往同一格加,会有数据竞争),
反向只写出每格的 dy·x̂,由第 3 层交给 `bias.metal` 的 `column_sum` 按列加。

## 强化学习用到的 kernel

CartPole 上的 REINFORCE 用到两个文件:`cartpole.metal` 是环境,`reinforce.metal` 管抽动作、折扣回报、减基线和带权交叉熵。
cuBLAS、cuDNN 里没有环境、抽样、回报这些东西,所以下表多数行没有对应的 CUDA 库函数,写的是 PyTorch 或 Gymnasium 里做同一件事
的写法。下面照 `cartpole.metal`、`reinforce.metal` 的开头和 `opencuda/layer3_rl.py` 的 docstring 列出。

| 本仓库的 kernel | CUDA 一侧 | PyTorch / Gymnasium |
|---|---|---|
| 环境走一步 `cartpole_step`(`cartpole.metal`) | 没有对应的库函数 | Gymnasium 的 `env.step(action)`,一次一个环境,在 CPU 上用 float64 算;它另有 `CartPoleVectorEnv`,用 numpy 一次走一批,也在 CPU 上 |
| 按 softmax 抽动作 `sample_actions`(`reinforce.metal`) | 没有直接对应的库函数 | `torch.distributions.Categorical(logits=logits).sample()`。随机数由主机生成后拷上来,PyTorch 用自己的生成器,所以抽到的动作不会逐个相同,只是分布相同 |
| 取 logits 最大的动作 `greedy_actions`(`reinforce.metal`),评估时用 | cuBLAS 的 `cublasIsamax` 找的是绝对值最大的,不是一回事 | `logits.argmax(dim=1)`(文档说有多个最大值时返回第一个;这里一样大也取编号小的) |
| 折扣回报 `discounted_returns`(`reinforce.metal`) | 没有对应的库函数 | PyTorch 也没有;常见写法是在 CPU 上对一局的奖励倒着循环 |
| 减基线 `center_returns`(`reinforce.metal`) | 没有直接对应的库函数 | PyTorch 的常见写法(pytorch/examples 的 reinforce.py)是一局一局在 CPU 上减均值、除以标准差,见 `opencuda/layer4_rl.py` 里 `reinforce_loss` 的 docstring |
| 带权交叉熵 `weighted_xent_forward`、`weighted_xent_backward`(`reinforce.metal`) | cuDNN 没有对应的调用(理由同 `layer3_blas.softmax_cross_entropy`) | `F.cross_entropy(logits, labels, reduction='none') * weights * scale`。`F.cross_entropy` 自己的 `weight` 参数是按类别的权重,不是按行的,对不上 |

写法上和前面的 kernel 一样,都是一维 grid:`cartpole.metal` 一个线程管一个环境;`reinforce.metal` 里除了 `center_returns`
一个线程管一列(一个时间步 t),都是一个线程管一行(一个环境或一个样本),在行内自己循环。数据按环境排,`[n, steps]` 的表里
第 i 个环境第 t 步在 k = i·steps + t。环境和策略都放在 GPU 上、一整批 rollout 中间不回主机,是 NVIDIA Isaac Gym 的思路
(Makoviychuk 等 2021,arXiv:2108.10470);它的物理仿真在 GPU 上怎么分线程,这里没查。

`cartpole_step` 的式子、常数、积分顺序和结束条件照 Gymnasium CartPole-v1 的源码逐项核对过,但本机没装 Gymnasium,没和它的
输出对拍;这里用 float32,Gymnasium 用 float64,轨迹会慢慢分开。另一处不同是不自动重置:结束了的环境停着不动、奖励记 0,
整批环境可以一起走满 steps 步。它的 CUDA 写法用到 `sinf`、`cosf`,垫片的规则 8 因此加了这两个函数。`center_returns`
先减去这一列的最大值再求平均,是为了舍入:直接求和再除,float32 的误差在回报全一样时(所有局都走满)会变成本该是 0 的
优势里的噪声;先减最大值,这时优势逐位是 0。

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
