<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" width="100%" alt="Open CUDA,一个基于 Metal 的教学项目:在 Apple GPU 上把 CUDA 的四层各做一个极小版,从上到下连通,能训练 MNIST。四层和它们在 CUDA 里的名字:4 框架,PyTorch;3 库,cuBLAS;2 运行时,libcudart;1 kernel,__global__ 函数。">
</picture>

<br>

[![License: MIT](https://img.shields.io/badge/license-MIT-788c5d?style=flat-square)](LICENSE)
![Python 3.9](https://img.shields.io/badge/python-3.9-788c5d?style=flat-square)
![Dependencies: numpy, pyobjc-core](https://img.shields.io/badge/deps-numpy%20%C2%B7%20pyobjc--core-788c5d?style=flat-square)
![Tested on M5 Max, macOS 27.2.1](https://img.shields.io/badge/tested%20on-M5%20Max%20%C2%B7%20macOS%2027.2.1-788c5d?style=flat-square)
![Teaching project: CUDA ↔ Metal](https://img.shields.io/badge/teaching%20project-CUDA%20%E2%86%94%20Metal-d97757?style=flat-square)

[English](README.md) · **简体中文**

**在 Apple GPU 上把 CUDA 的四层各做一个极小版,从上到下连通,能训练 MNIST。**

</div>

Open CUDA 在 Apple GPU 上用 Metal 把 CUDA 技术栈的四层(kernel、运行时、库、框架)各做了一个极小版,连起来以后能在 MNIST 上训练一个小网络。在 M5 Max 上 1 个 epoch(把训练集完整过一遍)约 1 秒,测试集准确率 96.12%。读者是没写过 GPU kernel 的人:每个 kernel 文件都把等价的 CUDA 写法放在 Metal 代码旁边,运行时的每个函数都写明它对应 CUDA 的哪个调用。

代码里的注释、docstring 和程序输出都是中文。

## 这是什么,不是什么

这是一个教学项目:读它,是为了看清 GPU 技术栈的每一层在干什么。它不是让 CUDA 程序跑在 Mac 上的工具。

- **是什么。** 约 2,400 行 Python 和 Metal Shading Language(MSL,写 Metal kernel 用的语言,基于 C++),含注释,不含测试、示例和基准测试。每一层只做到训练一个两层网络所需的程度,代码是写来从上往下读的。
- **不是什么。** 它不是兼容层。想让现成的 CUDA 代码在 Mac 上跑,去看 [CuMetal](https://github.com/Lulzx/cuda-metal)(把受支持的 CUDA C++ 和 PTX 编译成 Metal kernel)和 [mvcc](https://github.com/doximity/mvcc)(一个兼容 nvcc 的编译器,加一套建在 Metal 4 上的 CUDA 运行时)。第四课的垫片只翻译一小块刻意划定的 CUDA 子集,目的是说明两边的差距有多薄,不是拿来跑真实程序。
- **名字。** *Open* 的意思是「打开来看」,像拆开一台机器看里面的零件:四层每层只做极小的一片,但这一片从上到下是通的。它不是「开源版 CUDA」的意思。Python 包名是 `opencuda`。
- **商标。** CUDA 是 NVIDIA Corporation 的商标,名字里用它只是为了说明这个项目教的是什么。本项目和 NVIDIA、Apple 都没有关系,也没有得到它们的认可。

## 四层是什么(大白话版)

GPU 程序分两部分:一部分在 GPU 上跑,另一部分在 CPU 上跑、指挥 GPU 干活。CUDA 的技术栈分四层。本仓库每层各做一个小版本,每一层只调用紧挨着的下一层。

| 层 | 大白话 | CUDA 里叫什么 | 本仓库里是 |
|:--|:--|:--|:--|
| **1 kernel** | 在 GPU 上跑的函数。GPU 一次启动成千上万份拷贝,每一份叫一个*线程*,线程按自己的编号挑出自己负责的那个元素。 | CUDA C++ 里的 `__global__` 函数 | `opencuda/layer1_kernels/*.metal`,以及 CUDA 方言垫片 `opencuda/layer1_cuda_dialect.py`(第四课) |
| **2 运行时** | CPU 这边的几个调用:申请 GPU 内存、把数据拷进拷出、发射 kernel、等它跑完。 | libcudart:`cudaMalloc`、`cudaMemcpy`、`kernel<<<grid, block>>>(...)`、`cudaDeviceSynchronize` | `opencuda/layer2_runtime.py` |
| **3 库** | 用 kernel 搭好的现成运算,上面几层不用再想线程的事:矩阵乘、加法、ReLU、求和、softmax 交叉熵。 | cuBLAS(线性代数)、cuDNN(神经网络算子) | `opencuda/layer3_blas.py` |
| **4 框架** | 会记住自己是怎么算出来的 Tensor,所以 `loss.backward()` 能找到每个梯度;上面再加网络层和优化器。 | PyTorch | `opencuda/layer4_autograd.py`、`opencuda/layer4_nn.py` |

`opencuda/_metal.py` 是管道代码,不算一层:只有它直接碰 Objective-C(通过 pyobjc-core),替别的文件够到 Metal API。

下文会用到的几个词:

- **线程、block、grid。** 发射一次 kernel 会启动一个 *grid*,grid 由若干 *block* 组成。block 是一组线程,组内可以共用一块很快的片上内存,也可以互相等待。Metal 把 block 叫 *threadgroup*。
- **warp、SIMD-group。** block 里一起执行指令的 32 个线程。CUDA 叫 warp,Metal 叫 SIMD-group。测试用的 M5 Max 上也是 32 个。
- **全局内存、共享内存。** 全局内存是每个线程都能访问的大块 GPU 内存(Metal 里是 `device` 地址空间)。共享内存是每个 block 独有的一小块片上内存(Metal 里是 `threadgroup`)。Apple 芯片上 CPU 和 GPU 用同一块物理内存(*统一内存*),所以「把数据拷到 GPU」只是一次普通的内存拷贝。

代码守的几条规矩:

- 每一层只调下一层:4 → 3 → 2 → 1。
- 计算路径上不用 MLX、MPS(Metal Performance Shaders)、Accelerate、PyTorch。numpy 只在 CPU 上装数据,以及在测试里当参照。
- 全程 float32,因为 Apple GPU 没有 64 位浮点。输入是 float64 时会报错并说明原因。

## 快速开始

需要一台 Mac、装了 numpy 和 pyobjc-core 的 Python,第二课还要 MNIST 数据。所有东西都只在一台机器上测过,所以除了 Metal 4 那一条,下面写的是测过什么,不是已知的最低要求。

- **Mac。** 只在一台 Apple 芯片的 Mac 上测过:M5 Max(`Mac17,14`)、macOS 27.2.1。别的 Mac 没试过。
- **阶梯的最后两级要 Metal 4。** 第三课的第 6、7 级按 Metal Shading Language 4.0 编译,要 macOS 26.0 或更新:[Apple 的文档](https://developer.apple.com/documentation/metal/mtllanguageversion/version4_0)写的是从 macOS 26.0 起才有,macOS SDK 的头文件 `MTLLibrary.h` 也把 `MTLLanguageVersion4_0` 标成 `API_AVAILABLE(macos(26.0))`。更老的系统没测过。
- **Python 3.9。** 用 3.9.13 测试;代码按 3.9 兼容来写。更新的 Python 没测过。
- **包。** numpy(测试用的是 2.0.2)和 pyobjc-core(测试用的是 11.1,即 `import objc`)。不需要 `pyobjc-framework-Metal` 的 Metal 绑定:`_metal.py` 自己加载 Metal.framework。跑测试要 pytest。MLX 可选:有一个测试拿它当第二份梯度参照,没装就跳过;基准测试能 import 到它时会多画一条 MLX 参照线。

```sh
python3 -m pip install numpy pyobjc-core pytest
```

`_metal.py` 手工登记了哪些 Metal 方法返回的对象已经 retain 过,这份登记是照 pyobjc-core 11.1 写的。升级 pyobjc-core 之后,先跑内存泄漏测试:

```sh
python3 -m pytest tests/test_runtime.py -q -k test_malloc_free_does_not_leak
```

然后是四课和测试:

```sh
python3 examples/01_saxpy.py
python3 -I examples/02_mnist_mlp.py
python3 bench/matmul_ladder.py --quick
python3 examples/04_cuda_dialect.py
python3 -m pytest tests -q
```

没有 `examples/03`:第三课是 `bench/matmul_ladder.py`。`--quick` 会写 `bench/results/matmul_ladder_quick.json`,替换仓库里的那一份;阶梯图不用这个文件。

### 第二课要的 MNIST

把 MNIST 的四个文件放进 `data/mnist/`(`data/` 不进 git)。来源是 PyTorch 的 torchvision 用的镜像:

| 文件 | MD5(torchvision 公布的值) |
|:--|:--|
| [train-images-idx3-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz) | `f68b3c2dcbeaaa9fbdd348bbdeb94873` |
| [train-labels-idx1-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz) | `d53e105ee54ea40749a09fcbcd1e9432` |
| [t10k-images-idx3-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz) | `9fb629c4189551a2d022fa330f9573f3` |
| [t10k-labels-idx1-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz) | `ec29112dd5afa0611ce80d1b7f02629c` |

```sh
md5 data/mnist/*.gz
```

**第二课为什么加 `-I`。** 这些文件是从网上下载的。`-I`(隔离模式)让 Python 启动时不把脚本所在的目录放进 import 路径、不理会 `PYTHON*` 环境变量、不加载用户级 site-packages。这样读下载文件的那个进程能 import 的只剩标准库、装好的包,以及脚本为了找到 `opencuda` 自己加进去的仓库根目录。读文件的代码本身只用 `gzip` 和 `np.frombuffer`:不用 pickle,没有能执行代码的环节。副作用一个:用 `pip install --user` 装的包,加了 `-I` 就找不到。

## 第一课 · SAXPY:一个 kernel,一次发射

SAXPY 对一百万个 float 算 `y = a·x + y`。读完这一课,你会知道一个 kernel 用 CUDA 和 MSL 各写成什么样、每个线程怎么找到自己的元素、运行时的几个基本调用各干什么。

先读 `opencuda/layer1_kernels/saxpy.metal`,再从头到尾读 `examples/01_saxpy.py`。脚本的每一步旁边都用注释写了 CUDA 版本。

<table>
<tr><th>CUDA(<code>examples/04_cuda_dialect.py</code>)</th><th>MSL(<code>opencuda/layer1_kernels/saxpy.metal</code>)</th></tr>
<tr><td valign="top">

```cpp
__global__ void saxpy(unsigned int n, float a, const float* x, float* y)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}
```

</td><td valign="top">

```cpp
kernel void saxpy(constant uint&      n         [[buffer(0)]],
                  constant float&     a         [[buffer(1)]],
                  device const float* x         [[buffer(2)]],
                  device float*       y         [[buffer(3)]],
                  uint                block_idx [[threadgroup_position_in_grid]],    // blockIdx.x
                  uint                block_dim [[threads_per_threadgroup]],         // blockDim.x
                  uint                thread_idx [[thread_position_in_threadgroup]]) // threadIdx.x
{
    uint i = block_idx * block_dim + thread_idx;   // 就是 [[thread_position_in_grid]],下一个文件直接用它
    if (i < n) y[i] = a * x[i] + y[i];
}
```

</td></tr>
</table>

CUDA 那一栏取自第四课的源码字符串;`saxpy.metal` 开头的注释里是同一个 kernel。两边的函数体一模一样。不同的地方,照那段注释的说明:

1. `__global__` 换成 `kernel`。
2. 每个指针都要写明地址空间。`device` 就是 CUDA 的全局内存。`n`、`a` 这类标量写成 `constant` 引用,CPU 这边用 `setBytes` 把值抄进去。每个参数有一个编号的槽位 `[[buffer(i)]]`,CPU 按槽位绑定参数。
3. `threadIdx`、`blockIdx`、`blockDim` 不是全局变量,而是带属性的参数,用到哪个才声明哪个。算下标那一行的注释说,`block_idx * block_dim + thread_idx` 在 MSL 里有现成的属性 `[[thread_position_in_grid]]`,后面的 kernel 直接用它。

`if (i < n)` 是因为 grid 按整块向上取整:最后一个 block 可能有线程落在数组末尾之外,它们什么都不做。

CPU 这边的发射(`examples/01_saxpy.py`):

```python
#    CUDA: saxpy<<<(n + 255) / 256, 256>>>(n, a, d_x, d_y);
block = 256
grid = (n + block - 1) // block
launch = saxpy.launch(grid, block, np.uint32(n), a, d_x, d_y)
```

标量参数带着类型(`np.uint32(n)`,`a` 是 `np.float32`),因为 C 的参数有固定的位宽;直接传 Python 的 `int` 或 `float` 会被拒绝,并说明原因。

| CUDA | 本仓库的第 2 层(`from opencuda import layer2_runtime as rt`) | 说明 |
|:--|:--|:--|
| `cudaGetDeviceProperties(&prop, 0)`,再取 `prop.name` | `rt.device_name()` | |
| `cudaMalloc(&d_x, nbytes)` | `d_x = rt.malloc(nbytes)` | 一块 shared 存储模式的 Metal buffer,CPU 和 GPU 都能访问 |
| `cudaMemcpy(d_x, x, nbytes, cudaMemcpyHostToDevice)` | `rt.memcpy_htod(d_x, x)` | 先等之前的 kernel 跑完,再做普通拷贝 |
| `cudaMemcpy(y, d_y, nbytes, cudaMemcpyDeviceToHost)` | `rt.memcpy_dtoh(y, d_y)` | 先等 GPU,再拷贝 |
| `saxpy<<<grid, block>>>(n, a, d_x, d_y)` | `saxpy.launch(grid, block, np.uint32(n), a, d_x, d_y)` | 和 `<<<>>>` 一样是异步的,返回一个 `Launch` |
| `cudaDeviceSynchronize()` | `rt.synchronize()` | kernel 出的错在这里报 |
| `cudaEventElapsedTime(&ms, start, stop)` | `launch.elapsed_ms()` | 用这次发射在 GPU 上的开始、结束时间戳算 |
| `cudaFree(d_x)` | `rt.free(d_x)` | |
| nvcc 或 NVRTC,再 `cuModuleGetFunction` | `rt.load_module("saxpy.metal").kernel("saxpy")` | 运行时从源码编译 |

输出:

```text
设备: Apple M5 Max
n = 1048576,grid = 4096 个 block,block = 256 个线程
和 numpy 的最大误差:0
GPU 耗时:0.166 ms
对拍通过
```

GPU 耗时每次都不一样:只发射了一次,GPU 可能还没升频。正经的计时在第三课。和 numpy 的误差正好是 0,原因值得一说:GPU 编译器可以把 `a * x[i] + y[i]` 融合成一次 FMA(fused multiply-add,乘和加做完只舍入一次),numpy 则是乘完舍入一次、加完再舍入一次。这里 `a` 是 2,乘 2 不产生舍入,两种算法的结果逐位相同。把 `a` 换成 1.7,误差就在 1e-7 左右。

这一层和 CUDA 不一样的地方(每一条都写在 `layer2_runtime.py` 的 docstring 里):

- **统一内存。** `memcpy_htod` 只是统一内存里的一次普通拷贝,不走 PCIe(CPU 和独立显卡之间的总线)。它照样先等之前的 kernel 跑完,和 `cudaMemcpy` 在默认 stream 上的行为一样(stream 是 CUDA 里按顺序执行的一条 GPU 任务队列)。
- **先录再交。** CUDA 一句 `<<<>>>` 就进了 stream。Metal 要从 queue 拿一个 command buffer,把 pipeline、buffer、threadgroup 个数录进去,再 commit。本仓库每次发射用一个 command buffer,里面只有一次 dispatch。
- **顺序。** CUDA 同一个 stream 里的操作一个接一个执行。Metal 的 queue 只保证 command buffer 按 commit 的顺序*开始*。后一个 kernel 能读到前一个写完的结果,靠的是 buffer 上的 hazard tracking:Metal 记下哪个命令要写哪块 buffer,后面用到这块 buffer 的命令要等它写完才跑。所以结果和 CUDA 一样,但互不相干的几次发射在计时上可能重叠。
- **报错。** `rt.synchronize()` 报出出错的 kernel 之后就清账。CUDA 里非法访存这类错是 sticky 的:之后所有 CUDA 调用都返回同一个错,只能重启进程。
- **浮点。** Metal 默认按 fast math 编译,允许编译器为了快而不守 IEEE 754 的规矩。本仓库改成 safe 模式加精确版数学函数,向 nvcc 的默认看齐。这样也不能保证和 nvcc 编出来的结果逐位相同,原因不止一处:两边的编译器可能把不同的乘加融合成 FMA;数学函数的误差上限不同(以 ULP 计,即最后一位上的单位);非规格化数(最贴近 0 的那些极小的数)和舍入方式的规定也不同,比如 Metal Shading Language 规范允许把非规格化数冲成 0。第四课的垫片在 docstring 的「已知不保证」里列了这几条。

## 第二课 · MNIST:一个训练步怎样穿过四层

一个 784 → 128 → 10 的网络学认手写数字,前向、反向、参数更新全在 GPU 上。读完这一课,你会知道一个训练步里每一层各干了什么,以及 autograd 到底在做什么。

```sh
python3 -I examples/02_mnist_mlp.py
```

```text
训练样本 60000,测试样本 10000,batch 64,lr 0.1,epochs 1
epoch 1:平均 loss 0.2636,训练 1.0 秒(60363 样本/秒)
测试集准确率:96.12%(9612 / 10000)
```

- **结果。** 在 M5 Max 上 1 个 epoch 训练约 1 秒,测试集准确率 96.12%。秒数每次略有不同。
- **输入的标准化。** 输入做了和 [PyTorch 官方 MNIST 示例](https://github.com/pytorch/examples/blob/main/mnist/main.py)相同的标准化 `Normalize((0.1307,), (0.3081,))`:减去训练集像素的均值,再除以标准差。只除以 255、不做这一步时,同样的运行是 92.86%。说清楚先后:这一步是看到 92.86% 之后才加的。
- **参数。** `--epochs`(默认 1)、`--limit N`(只用前 N 个训练样本)、`--lr`(默认 0.1)、`--data`(默认 `data/mnist`)。

训练循环读起来几乎就是 PyTorch。左边每一行都出自 `examples/02_mnist_mlp.py`,右边是文件里写在它旁边的 PyTorch 写法:

| 步骤 | 本仓库 | PyTorch |
|:--|:--|:--|
| 模型 | `model = MLP([784, 128, 10], seed=0)` | `model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).to("cuda")` |
| 优化器 | `opt = SGD(model.parameters(), lr=args.lr)` | `opt = torch.optim.SGD(model.parameters(), lr=0.1)` |
| batch 拷上 GPU | `x = Tensor.from_numpy(train_x[idx])` | `x, y = x.to("cuda"), y.to("cuda")` |
| 前向 | `loss = cross_entropy(model(x), y)` | `loss = F.cross_entropy(model(x), y)` |
| 反向 | `loss.backward()` | `opt.zero_grad(); loss.backward()` |
| 更新 | `opt.step()` | `opt.step()` |
| 取回 loss | `losses.append(loss.item())` | `running_loss += loss.item()` |

这几行底下,一个训练步里发生的事:

| 层 | 一个训练步里干什么 | 文件 |
|:--|:--|:--|
| 4 框架 | 每个运算(矩阵乘、加 bias、ReLU、交叉熵)在 GPU 上算出结果,同时在结果上记两样东西:输入是谁,以及一个把结果的梯度换算成输入梯度的小函数。连起来就是计算图。`backward()` 给这张图排序(用显式的栈,不用递归),倒着走一遍,给每个参数一个新的 `.grad`。然后 `SGD.step()` 原地更新每个参数:`p ← p − lr·grad`。 | `layer4_autograd.py`、`layer4_nn.py` |
| 3 库 | 每次调用挑好 kernel、算好 grid、发射。矩阵乘默认用 `naive` 后端。反向传播时,`transpose` 先显式做出转置矩阵,再交给同一个矩阵乘。参数更新是每个参数一次 `saxpy`。 | `layer3_blas.py` |
| 2 运行时 | 每次发射一个 command buffer。顺序靠 hazard tracking:更新某个权重之前,要等所有读这个权重的 kernel 跑完。`item()` 会等之前提交的所有 kernel 跑完。 | `layer2_runtime.py` |
| 1 kernel | `matmul_naive.metal`、`bias.metal`、`elementwise.metal`(ReLU、它的反向,以及反向传播起步时填 1 的 fill)、`softmax_xent.metal`、`reduce_sum.metal`、`transpose.metal`、`saxpy.metal` 里的 kernel。 | `layer1_kernels/` |

和 PyTorch 故意不同的地方(每一条都写在对应的代码旁边):

- **`.grad` 是替换,不是累加。** `backward()` 每次生成新的梯度,`SGD.step()` 用完就把 `.grad` 设成 `None`,所以没有 `zero_grad()`。合起来相当于 PyTorch 的 `zero_grad(set_to_none=True)`、`backward()`、`step()`,区别是 PyTorch 在 step 之后 `.grad` 还在。
- **一张图只能 backward 一次。** `backward()` 边走边拆图,内存立刻回收。没有 `retain_graph`。
- **原地更新没有版本检查。** 建好图之后、`backward()` 之前调用 `step()`,梯度会悄悄按改过的权重算,不报错。
- **`relu(NaN)` 是 0**,和 CUDA 的 `fmaxf` 一样;`torch.relu(NaN)` 仍是 NaN。所以 NaN 可能藏在网络中间;脚本会检查 loss 是否有限。
- **`Linear` 的权重按 `[in, out]` 存**,是 PyTorch `[out, in]` 的转置,前向直接算 `x @ W`。
- **标签是 `uint32`**(PyTorch 用 int64)。标签越界时 loss 是 NaN,这一行的梯度也是 NaN。

## 第三课 · 矩阵乘的性能阶梯

同一个矩阵乘写成八种,在 M5 Max 上 N = 2048 时从 1,107 GFLOP/s(第 1 级)涨到 32,581(第 7 级)。读完这一课,你会知道哪些想法让 GPU kernel 变快,以及 CUDA 圈的哪些经验在 Apple GPU 上管用、哪些不管用。

**GFLOP/s** 是每秒十亿次浮点运算。两个 N×N 矩阵相乘要做 N³ 次乘加,一次乘加算两次运算,所以 GFLOP/s = 2·N³ ÷ 时间。每一级只比上一级多一个想法。第 0 到 4 级照 siboehm 的 [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM) 的顺序(他的 kernel 1 到 5);第 5 到 7 级用的是 Apple 自己的矩阵函数和矩阵库,他的文章里没有。每一级的讲解和等价的 CUDA 写法在各自的 `opencuda/layer1_kernels/matmul_*.metal` 开头,各级登记在 `opencuda/layer3_blas.py` 的 `MATMUL_BACKENDS` 里。训练仍然用第 1 级。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ladder-dark.svg">
  <img src="assets/ladder-light.svg" width="100%" alt="横向条形图:Apple M5 Max GPU 上的矩阵乘,八种写法。C = A·B,N = 2048 的 float32 方阵,单位 GFLOP/s,每根条用同一种计时(连续提交 20 次、最后等一次,墙钟时间除以 20),×N 是相对第 1 级的倍数。反例,第 0 级 uncoalesced:657,×0.6。第 1 级 naive:1,107,基准。第 2 级 smem:2,504,×2.3。第 3 级 reg1d:3,923,×3.5。第 4 级 reg2d:6,168,×5.6。第 5 级 simdgroup:8,112,×7.3。第 6 级 mpp:12,306,×11.1。第 7 级 mpp_half:32,581,×29.4;它先在 GPU 上把 A、B 舍入成 half,时间含这次转换,它用上了 Neural Accelerator 是从吞吐推断的,没有观测到。参照点,不算阶梯的一级:同一块 GPU 上的 MLX 11,884,×10.7;CPU 上的 numpy 2,489,×2.2。">
</picture>

### 数字

下面每个数都取自 `assets/build/ladder_summary.json`,也就是画这张图的那个文件,用的是其中 `batch_wall_ms` 这种计时。数越大越快。

| 级 | 后端 | 这一级多出来的想法 | N = 2048 时的 GFLOP/s | 最慢–最快的一批 | × naive |
|:-:|:--|:--|--:|--:|--:|
| 0 | `uncoalesced` | 和第 1 级只差线程的排法:相邻的线程读相隔很远的内存。故意写坏的反例,不是起点。 | 657 | 645–667 | 0.6 |
| 1 | `naive` | 一个线程算一个输出元素;相邻的线程读相邻的内存。 | 1,107 | 1,107–1,108 | 1.0 |
| 2 | `smem` | 每个 block 先把 32×32 的块搬进很快的片上内存,全组共用。 | 2,504 | 2,504–2,505 | 2.3 |
| 3 | `reg1d` | 每个线程算 8 个输出,读进来的每个数用 8 次。 | 3,923 | 3,907–3,934 | 3.5 |
| 4 | `reg2d` | 每个线程算 4×4 一小块输出。 | 6,168 | 6,159–6,175 | 5.6 |
| 5 | `simdgroup` | 32 个线程合起来调用一次 8×8 的矩阵乘加(CUDA 里是 wmma)。 | 8,112 | 8,032–8,176 | 7.3 |
| 6 | `mpp` | Metal 4 的 `matmul2d`:kernel 只说算 C 的哪一块,其余交给库。 | 12,306 | 12,291–12,320 | 11.1 |
| 7 | `mpp_half` | 第 6 级,但 A、B 先转成 half,时间含转换。 | 32,581 | 32,083–32,898 | 29.4 |
| 参照 | MLX(GPU) | 同一块 GPU 上 MLX 0.29.3 的 `mx.matmul` | 11,884 | 10,960–12,121 | 10.7 |
| 参照 | numpy(CPU) | numpy 2.0.2 的 `np.matmul`,在 CPU 上经 Apple Accelerate | 2,489 | 2,485–2,494 | 2.2 |

怎么测的:

- **机器。** Apple M5 Max(`Mac17,14`),macOS 27.2.1,Python 3.9.13,2026-12-03 测。两次运行前后读到的 GPU 利用率都是 0%。
- **数据。** A、B、C 在内存里都是 float32。第 7 级在 GPU 上把 A、B 舍入成 half,时间含这次转换。
- **计时。** 连续提交 20 次、最后等一次,墙钟时间除以 20。对八级来说,这个数比它们的 GPU 时间(基准测试的主指标)低 0.1%–2.7%。
- **采样。** 每个数是 6 批的中位数:完整运行 2 遍 × 每遍 3 批,每个点先预热 0.3 秒。numpy 是同步的,它的值是每遍 20 次计时调用的平均,一共 2 个值。
- **参照点。** MLX 和 numpy 是用同样方法计时的别的软件,不算阶梯的一级。MLX 一批里的 20 次互不依赖,在 GPU 上可能重叠;阶梯的 20 次都写同一个 C,一个接一个跑。所以别把这张图读成「mpp 比 MLX 快」:换成每次调完就等的计时,顺序就反过来,mpp 是 10,953,MLX 是 10,602。

各个尺寸,同样的计时(GFLOP/s,中位数):

| 级 | N = 256 | 512 | 1024 | 2048 | 4096 |
|:--|--:|--:|--:|--:|--:|
| 0 `uncoalesced` | 408 | 606 | 729 | 657 | 跳过 |
| 1 `naive` | 630 | 913 | 1,097 | 1,107 | 跳过 |
| 2 `smem` | 1,124 | 2,163 | 2,351 | 2,504 | 2,510 |
| 3 `reg1d` | 884 | 2,930 | 3,718 | 3,923 | 3,946 |
| 4 `reg2d` | 726 | 2,954 | 5,503 | 6,168 | 6,280 |
| 5 `simdgroup` | 503 | 2,091 | 7,944 | 8,112 | 8,528 |
| 6 `mpp` | 1,178 | 7,428 | 11,036 | 12,306 | 12,531 |
| 7 `mpp_half` | 467 | 3,740 | 28,394 | 32,581 | 39,098 |
| MLX(GPU) | 2,411 | 8,328 | 11,300 | 11,884 | 11,933 |
| numpy(CPU) | 1,267 | 1,500 | 2,573 | 2,489 | 2,461 |

「跳过」是基准测试按上一个尺寸估计单次要超过 100 毫秒,就没跑。小尺寸测到的更多是 Python 而不是 GPU:Python 提交一次要几十微秒,比 GPU 在 N = 256 时算一次还久,GPU 在两次之间闲着。每次要提交三次发射的 `mpp_half` 在 N = 256 时反而比 `naive` 慢,就是这么来的:基准测试量到它在这个尺寸的每一批里,GPU 有八成以上的时间闲着。

### 每一级改了什么

**第 0 级和第 1 级**只差两行。`matmul_naive.metal` 里 x 管列:

```cpp
    uint col = gid.x;
    uint row = gid.y;
```

`matmul_uncoalesced.metal` 里 x 管行:

```cpp
    uint row = gid.x;
    uint col = gid.y;
```

一个 SIMD-group 的 32 个线程在 x 方向上是连号的,它们一起发出读内存的指令。x 管列时,它们读 B 里相邻的数、写 C 里相邻的位置。x 管行时,它们读的是 A 的不同行,地址相隔 K 个 float。算术完全一样,速度只有 0.6 倍。

**第 2 级**(`matmul_smem.metal`)让线程不再一遍遍从全局内存读同样的数。一个 32×32 的 block 先把 A 的一块 32×32、B 的一块 32×32 搬进共享内存,每个线程搬两个数,然后每个线程从这两块里做 32 次乘加:

```cpp
    for (uint k0 = 0; k0 < K; k0 += TILE) {
        As[tid.y][tid.x] = (row < M && k0 + tid.x < K) ? A[row * K + k0 + tid.x] : 0.0f;
        Bs[tid.y][tid.x] = (k0 + tid.y < K && col < N) ? B[(k0 + tid.y) * N + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);   // __syncthreads();
        for (uint k = 0; k < TILE; ++k)
            acc += As[tid.y][k] * Bs[k][tid.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
```

第一道屏障保证开始读的时候整块都搬完了;第二道保证别人还在读的时候,没有线程把下一块搬进来覆盖掉。出界的位置搬 0 进来,所以内层循环不用判断边界。

**第 3、4 级**(`reg1d`、`reg2d`)把部分和放在寄存器里。一个线程先算 8 个输出,再到算 4×4 一块,从共享内存读进来的每个数都能用好几次。

**第 5 级**(`simdgroup`)让整个 SIMD-group 合起来对 8×8 矩阵调用 `simdgroup_multiply_accumulate`,名字上对应 CUDA 的 `wmma`。

**第 6 级**(`mpp`)把整块交给 Metal 4 的 `mpp::tensor_ops::matmul2d`。kernel 只说这个 threadgroup 算 C 的哪一块(`matmul_mpp.metal`):

```cpp
    // 整个矩阵包成张量,形状写 (列数, 行数)
    tensor<device T,     dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device T,     dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(N, K));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    // 算 TM × TN 的一块;K 从张量形状里读;A、B 都不转置
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, false);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;
    int row0 = int(bid.y) * TM, col0 = int(bid.x) * TN;   // 本组 C 块的左上角
    auto a = tA.slice(0, row0);       // A 的第 row0 行起、全部 K 列
    auto b = tB.slice(col0, 0);       // B 的全部 K 行、第 col0 列起
    auto c = tC.slice(col0, row0);
    op.run(a, b, c);                  // 本组 128 个线程都要走到这里
```

**第 7 级**(`mpp_half`)先在 GPU 上把 A、B 转成 half,再用 half 输入、float 输出跑同样的 `matmul2d`。half 的有效数字只有 11 位(相对舍入误差约 5×10⁻⁴),结果的误差也在这个量级(相对 |A|·|B| 而言)。误差界的推导在 `tests/test_matmul_ladder.py` 开头的 docstring 里。

### 自己跑

```sh
python3 bench/matmul_ladder.py --quick
python3 bench/matmul_ladder.py --sizes 2048 --backends naive,mpp,mpp_half --out bench/results/mine.json
python3 -m pytest tests/test_matmul_ladder.py -q
```

- **`--quick`** 跑 256 到 1024,几秒钟。不加它就跑 256 到 4096,约 40 秒,结果写进 `bench/results/matmul_ladder.json`。这个文件是阶梯图的两个数据源之一,想保留仓库里的数据就加 `--out`。
- **参数。** `--sizes`、`--backends`、`--iters` 可以只测一部分;`--max-ms`(默认 100)是跳过的门槛。
- **先关掉别的用 GPU 的程序。** 游戏、另一个基准测试也会拖慢 GPU 时间。基准测试开跑前会打印 GPU 利用率;不是 0 就说明有别的程序在用 GPU。
- **打印什么。** 三张表:GPU 时间(主指标)、每次调完就等的墙钟、每批的墙钟。计时方法和它的局限写在 `bench/matmul_ladder.py` 开头。

### Apple GPU 和 NVIDIA 不一样的地方

第 2 到 4 级按 CUDA 圈的顺序照搬过来,N 从 512 起每一级都比上一级快(N = 512 时只快一点点:第 4 级比第 3 级快不到 1%)。下面是 CUDA 的经验没能原样照搬、或者原因还没查明的地方。每一条都出自各 `.metal` 文件的开头和 `bench/matmul_ladder.py` 的 docstring。

- **不合并访存的代价小得多。** siboehm 的文章里,把线程排法改对让 kernel 在 A6000 上快了约 6 倍。这里按 GPU 时间,`naive` 只比 `uncoalesced` 快 1.5 到 1.7 倍(N = 256 到 2048)。block 从 32×32 换成 16×16 时,差距缩到 0–8%(在一个不在仓库里的探索脚本里测的)。**原因没查明:** Apple 没有公开 GPU 怎样合并访存,也没有公开各级缓存的大小。
- **每个线程算 8×8 反而更慢。** siboehm 的二维分块让每个线程算 8×8 个输出,也就是 64 个累加器。在这里它比第 3 级还慢。同是 256 个线程,每线程 16、32、36 个累加器时速度差不多,48、56、64 个时掉到 4×4 的六分之一到四分之一(N = 2048 和 4096)。这期间 pipeline 报的每组最大线程数一直是 1024。所以第 4 级用 4×4。**原因没查明:** 常见的解释是寄存器不够用,但没有工具证实,Apple 也没公开每个 GPU 核的寄存器数。
- **`simdgroup_matrix` 和 `wmma` 只是名字对得上。** 名字一一对应(`simdgroup_float8x8` ↔ `wmma::fragment`、`simdgroup_multiply_accumulate` ↔ `mma_sync` 等),硬件和精度对不上。`wmma` 走 Tensor Core(NVIDIA GPU 里专做矩阵乘的单元),没有 float × float:float 输入只能按 tf32 算,这种格式的范围和 float 一样,精度更低。`simdgroup_float8x8` 是真的 float,而且只有 8×8×8。Apple 技术讲座 [*Accelerate your machine learning workloads with the M5 and A19 GPUs*](https://developer.apple.com/videos/play/tech-talks/111432/) 说,M5 的 GPU 每个核里都有一个 Neural Accelerator,和 ALU(普通的算术单元)并列;讲座的一个演示里,simdgroup_matrix 写的 kernel 的 Neural Accelerator 利用率是 0%:它在 ALU 上算。
- **第 5 级的循环必须展开。** 不完全展开循环,`simdgroup` kernel 慢了一个数量级。推测是 8×8 矩阵的数组在下标不是编译期常量时被放到了寄存器以外。**没有证实:** Metal 不给寄存器和溢出的统计。
- **`matmul2d` 对应的是 cuBLASDx,不是 `cublasSgemm`。** 它是一个 block 的线程在 kernel 里合作调用的块级矩阵乘。主机端一句算完整个矩阵乘的 `cublasSgemm`,在 Apple 这边对应 MPS 的 `MPSMatrixMultiplication`。
- **Neural Accelerator:推断,没有观测到。** float 输入时,`mpp` 的吞吐和普通 float FMA 指令差不多(约 12 对 11 TFLOP/s),看不出加速。half 输入时,只算乘法那个 kernel 约 45 TFLOP/s,half FMA 约 21(N = 2048 和 4096;和上面的表不同,这里不含两次转换),快了大约一倍,由此推断它用上了 M5 的 Neural Accelerator。这两组对比都来自一个不在仓库里的微基准,它未必摸到了峰值;系统也没有接口报告加速器有没有被用上。
- **计时上的怪现象,原因没查明。** 每次调用各写各的 C 时,第 0 到 4 级的 command buffer 在 GPU 上会重叠,`simdgroup` 和 `mpp` 的不会。开发时在 N = 256 逐次调用计时,不同轮次差过 4 倍多;复核时没有再出现。

## 第四课 · CUDA 方言垫片

`opencuda/layer1_cuda_dialect.py` 把一小块 CUDA C++ 子集翻成 MSL,再由运行时编译:只要不出这个子集,kernel 就可以用 CUDA 写,在 Apple GPU 上跑。读完这一课,你会知道 CUDA kernel 和 MSL kernel 之间真正要改的字有多少,以及垫片为什么宁可拒绝某些写法,也不悄悄翻。

```sh
python3 examples/04_cuda_dialect.py
```

示例翻译两个 `__global__` kernel 和一个 `__device__` 函数,逐行对照打印出来,24 行里改了 6 行。下面是输出开头的节选,去掉了最前面两行(讲开头那三行的中文说明),也去掉了第一个 kernel 之后的部分。`+` 是翻出来的 MSL,`-` 是被替换掉的 CUDA:

```text
  + #include <metal_stdlib>
  + using metal::exp; using metal::log; using metal::sqrt; using metal::fabs; using metal::fmax; using metal::fmin; using metal::threadgroup_barrier; using metal::mem_flags;
  + #line 1

逐行对照,- 是 CUDA,+ 是翻出来的 MSL,没改的行只印一次:

  - __global__ void saxpy(unsigned int n, float a, const float* x, float* y)
  + kernel void saxpy(constant unsigned int& n [[buffer(0)]], constant float& a [[buffer(1)]], device const float* x [[buffer(2)]], device float* y [[buffer(3)]], uint3 threadIdx [[thread_position_in_threadgroup]], uint3 blockIdx [[threadgroup_position_in_grid]], uint3 blockDim [[threads_per_threadgroup]])
    {
        unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = a * x[i] + y[i];
    }
```

最前面三行是垫片给每份译文加的开头:

- `#include <metal_stdlib>`,MSL 的标准库。
- 一串 `using`,只引入译文自己要用的名字:下面的规则会写出的六个数学函数和屏障。这里故意不写 `using namespace metal`。写了的话,MSL 标准库里 CUDA 没有的函数(`sign`、`clamp`……)会和用户写的同名 `__device__` 函数一起参加重载决议,参数类型更贴近的那个胜出,代码的意思就悄悄变了。
- `#line 1`,让 Metal 编译器报错时用 CUDA 源码的行号。

kernel 本身,函数体一个字没改。`threadIdx`、`blockIdx`、`blockDim` 变成同名的 `uint3` 参数,所以 `threadIdx.x` 照样能用。示例接着拿翻出来的 `saxpy` 和第一课手写的 MSL `saxpy` 跑同样的输入,两边的结果逐位相同。

**翻译什么。** 规则列在 `layer1_cuda_dialect.py` 开头,每条都对应 `opencuda/layer1_kernels/README.md` 里 CUDA ↔ MSL 对照表的一行:

- `__global__` → `kernel`。指针参数补 `device` 和 `[[buffer(i)]]` 槽位,标量参数变成 `constant` 引用。
- `threadIdx`、`blockIdx`、`blockDim`、`gridDim` 变成带属性的 `uint3` 参数,用到哪个才加哪个。
- `__shared__` → `threadgroup`,只许写在 `__global__` 函数体里。`__syncthreads()` → `threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)`,即严格的等价写法。
- `__device__` 函数变成普通函数。它不能直接用 `threadIdx` 这四个:MSL 里它们只是 kernel 的参数,要由 kernel 传进去。
- 指向 `float`、`int`、`unsigned` 的指针,不管出现在哪里(参数、局部变量、强制转换、`#define`),一律补 `device`;指向它们的引用补 `thread`。也就是说,这些指针都当成指向全局内存:指向 `__shared__` 数组或局部数组的指针、绑在全局内存上的引用,Metal 编译时报类型错。别的类型的指针,当参数时垫片拒绝,写在别处时原样不动,Metal 会报它缺地址空间(explicit address space)。
- `expf`、`logf`、`sqrtf`、`fabsf`、`fmaxf`、`fminf` 去掉 `f`。能用的数学函数只有这六个:因为没写 `using namespace metal`,别的(`powf`、`floor`、`isnan`、`abs`……)Metal 都报 undeclared identifier。参数是整数时,MSL 的 float 和 half 两个版本匹配得一样好,Metal 报 ambiguous,要先转成 `float`。
- `#define` 和局部数组原样保留;`#define` 里的内容照样按上面几条改写。
- 参数只能是 `float`、`int`、`unsigned int`、`unsigned` 或指向它们的指针,`__device__` 函数还可以用引用;返回值只能是 `void` 或这几种标量。注释、空格、换行原样保留,所以译文和原文逐行对齐。

**拒绝什么。** 抛 `CudaDialectError`,带行号和那一行的原文。最要紧的是第一组:Metal 照样编得过、意思却变了的写法。

- 不带 `f` 的小数常量,比如 `0.1`、`1e-3`、十六进制的 `0x1p-3`:它在 CUDA 里是 double,按 fp64 算;MSL 没有 double,会悄悄当成 float。
- `max`、`min`:对 float,CUDA 的意思就是 `fmaxf`、`fminf`,而 MSL 的 `max`、`min` 对 NaN 怎么处理没有规定。
- `volatile`,它通常配合依赖 warp 步调一致的老写法。
- `sizeof`、`alignof`:`uint3` 这类三分量向量(包括 `threadIdx`)在 CUDA 里大小 12、对齐 4,在 MSL 里都是 16。
- `assert`:测试机上 Metal 把它编成空操作,而 CUDA 里断言失败会中止 kernel。

第二组是会让上面那些检查看漏、或者会把垫片自己写出的字换掉的写法:

- `#define` 里的 `#` 和 `##`,以及二合字母 `%:`、`<%`、`%>`。`ma##x` 就是 `max`。
- `??/` 这类三连符。测试机上的 Metal 编译器会替换它们,CUDA 不支持;注释末尾的 `??/` 还会让 Metal 把下一行也当成注释。
- 用反斜杠把两行接成一行,除非是在 `#define` 里、反斜杠前面有空格。反斜杠后面跟空格或 `\r` 的也拒绝,所以 Windows 换行的文件不能这样续行。注释里行尾的反斜杠也拒绝。
- 宏或函数拿译文自己要用的名字当名字:六个数学函数名(`exp`、`log`……)、`threadgroup_barrier`、`uint3`、`buffer`,以及四个属性名(`thread_position_in_threadgroup` 等)。比如 `#define log(msg)` 会把 `logf` 译成的 `log` 也换掉。

还拒绝:

- Metal 会报错、但报得让人摸不着头脑的:`warpSize`;拿 MSL 的关键字当名字(`device`、`thread`、`half`、`vertex`……)。
- 子集以外的写法:`double`、`printf`、字符串、模板、类、`using` 这类 C++ 写法;`extern`(动态共享内存);`#define` 以外的预处理指令(如 `#include <mma.h>`);子集以外的双下划线关键字(`__constant__`、`__restrict__`、`__shfl_sync`……);主机端代码(`<<<>>>` 发射是第 2 层 `Kernel.launch` 的事)。

两张单子上都没有的写法(原子操作、texture……)原样交给 Metal 编译器,编不过就报 `CompileError`。

```python
translate("__global__ void scale(float* y)\n{\n    y[threadIdx.x] *= 0.1;\n}")
```

```text
第 3 行:小数常量 0.1 在 CUDA 里是 double,按 fp64 算;MSL 没有 double,会悄悄当成 float。请写成 0.1f
    y[threadIdx.x] *= 0.1;
```

**为什么宁可拒绝,也不猜。** 编得过、意思却变了的翻译,算出来的数看着像那么回事,没人会发现。点名哪一行的拒绝,只花你一分钟。所以垫片拒绝那些它知道 Metal 会换个意思照收的写法,其余的交给 Metal 编译器。即使翻译编过了,也不保证和 nvcc 编出来的结果逐位相同:垫片的 docstring 列了几项「已知不保证」(浮点上的差异、C++ 未定义的行为、`long` 的大小、用户给 CUDA 数学函数名加的重载)。

**验证了什么,没验证什么。** 每个 kernel 文件开头的注释里都有等价的 CUDA 写法。`tests/test_cuda_dialect.py` 现在把这些片段抽出来(11 个文件里的 17 个 kernel),翻译、编译、在 GPU 上跑,和同名的手写 MSL kernel 喂同样的输入,逐位比较全部 buffer:

- 用了几组不整除 block 大小的尺寸,一维的 kernel 另用 96 个线程的 block 再跑一遍;
- 每个片段里 `<<<grid, block>>>` 那一行另有检查;
- 两个文件故意跳过:`matmul_simdgroup.metal`(它的 CUDA 写法是 half 输入的 `wmma` 示意,和 float 的 kernel 本来就不等价)和 `matmul_mpp.metal`(cuBLASDx 的示意,不是完整的 kernel)。

这些 CUDA 写法**从没被 nvcc 编译过**,也没在 NVIDIA GPU 上跑过。测试只说明 CUDA 写法和 MSL 写法都经 Metal 编译器编译时算的是同一件事,仅此而已。`compile_cuda()` 在 CUDA 那边的对应物是 NVRTC(NVIDIA 在运行时编译 CUDA 源码的库);这里用的编译器是 Metal 的。

## 诚实的局限

引用本仓库的任何数字之前,先看这一节。

- **Neural Accelerator 只是推断,从没观测到。** 说 `mpp_half` 用上了 M5 的 Neural Accelerator,依据只有它的吞吐和一个不在仓库里的 half FMA 微基准的对比。测试机上的 `MTLDevice.counterSets` 只有时间戳,系统也没有接口报告加速器有没有被用上。把它当成一个有一次测量支撑的猜测。
- **`matmul2d` 会静默算错。** [aditvenk/mpp-bad-examples](https://github.com/aditvenk/mpp-bad-examples) 报告:tile(一组线程交给 `matmul2d` 算的那一块 C)有一边到 256 或 512 时,某些 SIMD-group 个数下结果全错甚至是 NaN,不报任何错。在测试机(M5 Max)上照它的写法复现过。本仓库只用 64×64 的 tile 配 4 个 SIMD-group,落在报告认为正确的范围里(两边都不超过 128),复核时反复跑了五千多次没出过错。不过报告没测过本仓库这种调用写法。
- **全部数字只来自一台机器。** M5 Max,macOS 27.2.1,Python 3.9.13,numpy 2.0.2,pyobjc-core 11.1,MLX 0.29.3。别的芯片和系统没测过。GPU 频率随温度和负载变,Metal 不让应用锁频。
- **小尺寸测的是开销。** N = 256 时 Python 提交一次比 GPU 算一次还久,数字以提交开销为主,说明不了 kernel 的快慢。
- **CUDA 一侧没在 NVIDIA 硬件上跑过。** 本仓库里的 CUDA 写法都没被 nvcc 编译过,也没在 NVIDIA GPU 上跑过。`wmma` 和 cuBLASDx 的示意根本没编译过。

## 仓库结构

| 路径 | 是什么 |
|:--|:--|
| `opencuda/layer1_kernels/*.metal` | 第 1 层:13 个 kernel 文件。每个文件开头写了想法、等价的 CUDA 写法和坑。 |
| `opencuda/layer1_kernels/README.md` | 对照表:CUDA 的内置变量、地址空间、屏障和 MSL 里的名字并排,带出处 |
| `opencuda/layer1_cuda_dialect.py` | 第 1 层:CUDA 方言垫片(第四课) |
| `opencuda/layer2_runtime.py` | 第 2 层:运行时 |
| `opencuda/layer3_blas.py` | 第 3 层:库,含 `MATMUL_BACKENDS` |
| `opencuda/layer4_autograd.py`、`opencuda/layer4_nn.py` | 第 4 层:`Tensor` 和 autograd;`Linear`、`MLP`、`SGD` |
| `opencuda/_metal.py` | 管道代码:经 pyobjc-core 够到 Metal API |
| `examples/01_saxpy.py`、`examples/02_mnist_mlp.py`、`examples/04_cuda_dialect.py` | 第一、二、四课 |
| `bench/matmul_ladder.py` | 第三课:基准测试 |
| `bench/results/` | 基准测试的原始输出;两次完整运行是阶梯图的数据源 |
| `assets/` | README 的图;由 `assets/build/gen.py` 生成 |
| `tests/` | pytest 测试 |
| `data/mnist/` | 你放 MNIST 的地方(不进 git) |

## 测试

每个 kernel 都和 numpy 对拍(喂同样的输入,比较两边的结果),每一层另有自己的测试。

```sh
python3 -m pytest tests -q
MTL_DEBUG_LAYER=1 python3 -m pytest tests -q
```

在测试机上,两条都报告 568 passed。第二条打开 Metal 的 API 校验层,便宜地再查一遍运行时对 Metal 的用法。

- **`test_kernels.py`** 每个 kernel 和 numpy 对拍,包括元素数不整除 block 的尺寸,以及 block 不是 2 的幂的情况。输出 buffer 后面带一段哨兵尾巴,kernel 越界写了就能抓到。
- **`test_runtime.py`** 测错误路径、异步语义和内存。内存测试同时看 GPU 内存和还活着的 buffer 个数。
- **`test_blas.py`** 测第 3 层的接口。
- **`test_matmul_ladder.py`** 每一级和 numpy(float64)对拍。
- **`test_autograd.py`** 梯度和一份 numpy 手写的版本对拍,装了 MLX 的话再和 MLX 对拍;还测计算图的生命周期、内存,以及一次简短的训练。
- **`test_cuda_dialect.py`** 测垫片:每条翻译规则、文件开头的 CUDA 写法在 GPU 上跑、每一种拒绝。

## 重新生成图

四张 SVG 和 `ladder_summary.json` 都是生成的,不是手画的:

```sh
python3 assets/build/gen.py
```

只用标准库。它读 `bench/results/` 里的两次完整运行,写出 `assets/hero-{dark,light}.svg`、`assets/ladder-{dark,light}.svg` 和 `assets/build/ladder_summary.json`;再跑一遍,文件逐字节相同。图里的文字不分 README 的语言,都是英文;项目名是脚本开头的一个常量。

想用自己机器的数据画阶梯图,就把两次运行都换掉再生成:

```sh
python3 bench/matmul_ladder.py
python3 bench/matmul_ladder.py --out bench/results/matmul_ladder_run2.json
python3 assets/build/gen.py
```

两次运行的机器或设置不一致时,脚本会拒绝。本 README 里的表是从 `ladder_summary.json` 抄过来的,也要跟着改。

## 致谢和参考

- **siboehm** 的 [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog*](https://siboehm.com/articles/22/CUDA-MMM),代码在 [*Fast CUDA SGEMM from Scratch*](https://github.com/siboehm/SGEMM_CUDA)。第 0 到 4 级照他的 kernel 1 到 5。
- **Apple** 的 [Metal Performance Primitives Programming Guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)(PDF)、技术讲座 [*Accelerate your machine learning workloads with the M5 and A19 GPUs*](https://developer.apple.com/videos/play/tech-talks/111432/),以及 [Metal Shading Language Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)(PDF)。代码里用到它们的地方都写了出处。
- **[aditvenk/mpp-bad-examples](https://github.com/aditvenk/mpp-bad-examples)**,`matmul2d` 静默算错的复现。本仓库把 tile 控制在 128 以内,就是因为它。
- **[MLX](https://github.com/ml-explore/mlx)**,测试里的第二份梯度参照、基准测试里的参照线。本仓库对照的 fast math 设置也是查它的源码确认的。
- **[llama.cpp 的 ggml-metal](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal)**,实际在用的一大套手写 Metal kernel,读懂这里之后值得接着读。
- **NVIDIA** 的 [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) 和 [cuBLASDx 文档](https://docs.nvidia.com/cuda/cublasdx/),对照里 CUDA 那一侧的出处。
- **[CuMetal](https://github.com/Lulzx/cuda-metal)** 和 **[mvcc](https://github.com/doximity/mvcc)**,想真的在 Mac 上跑 CUDA 代码时用它们。

## 许可证

[MIT](LICENSE)
