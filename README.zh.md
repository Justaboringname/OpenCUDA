<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" width="100%" alt="OpenCUDA,在 Apple Silicon 上从头写的一套类似 CUDA 的东西,建在 Metal 上:在自己的 Mac 上做预训练和强化学习。四层和它们在 CUDA 里的名字:4 框架,PyTorch;3 库,cuBLAS;2 运行时,libcudart;1 kernel,__global__ 函数。">
</picture>

<br>

[![License: MIT](https://img.shields.io/badge/license-MIT-788c5d?style=flat-square)](LICENSE)
![Python 3.9](https://img.shields.io/badge/python-3.9-788c5d?style=flat-square)
![Dependencies: numpy, pyobjc-core](https://img.shields.io/badge/deps-numpy%20%C2%B7%20pyobjc--core-788c5d?style=flat-square)
![Tested on M5 Max, macOS 27.2.1](https://img.shields.io/badge/tested%20on-M5%20Max%20%C2%B7%20macOS%2027.2.1-788c5d?style=flat-square)
![CUDA-like stack for Apple silicon](https://img.shields.io/badge/CUDA--like%20stack-for%20Apple%20silicon-d97757?style=flat-square)
![Written by Claude Mythos 5.2](https://img.shields.io/badge/written%20by-Claude%20Mythos%205.2-788c5d?style=flat-square)

[English](README.md) · **简体中文**

**在 Apple Silicon 上从头写的一套类似 CUDA 的东西:在自己的 Mac 上做预训练和强化学习。**

</div>

OpenCUDA 是在 Apple Silicon 上从头自己写的一套做 AI 预训练和强化学习的基础设施,类似于 CUDA,开源。它和 CUDA 技术栈一样分四层(kernel、运行时、库、框架),建在 Metal 上。在 M5 Max 上,它约 1 秒把一个 MNIST 分类器训练到 96.12%,约 8 秒预训练出一个字符级 GPT,约 12 秒教会一个策略网络玩 CartPole(4,096 个环境在 GPU 上并行仿真)。

这个项目是 Claude Mythos 5.2 写的,见[这是谁写的](#这是谁写的)。

代码里的注释、docstring 和程序输出都是中文。

## 能做什么

- **训练 MNIST 分类器。** 一个 784 → 128 → 10 的网络,1 个 epoch 约 1 秒,测试集准确率 96.12%;前向、反向、参数更新全在 GPU 上。见[训练一个 MNIST 分类器](#训练一个-mnist-分类器)。
- **预训练一个小 GPT。** 一个 624,081 个参数的字符级 GPT,在 256 万字符的柏拉图和亚里士多德上训练 3,000 步,用 7.2 秒,验证集 loss 1.2206 nat;只看前 3 个字符的计数表是 1.5704。训练默认用混合精度:矩阵乘的两个输入转成 half,用 Metal 4 的 `matmul2d` 乘,其余照旧是 float32。见[预训练一个小 GPT](#预训练一个小-gpt) 和[训练速度](#训练速度)。
- **环境也在 GPU 上的强化学习。** 4,096 个 CartPole 环境在 GPU 上并行仿真,策略网络用 REINFORCE 学。种子 0 时,第 30 次更新平均每局步数首次超过 475(Gymnasium 给 CartPole-v1 登记的奖励门槛);60 次更新约 12 秒,之后每步取概率最大的动作,在 4,096 局全新的测试里全部撑满 500 步;种子 1、2 分别在第 39、36 次更新过 475。见[强化学习](#强化学习4096-个-cartpole-环境)。
- **自己写 kernel,** 用 Metal Shading Language 写,或者用一小块 CUDA C++ 子集写、由垫片翻成 MSL。见[写一个 kernel](#写一个-kernelsaxpy) 和[用 CUDA C++ 写 kernel](#用-cuda-c-写-kernel方言垫片)。
- **矩阵乘最高 32,581 GFLOP/s。** 同一个矩阵乘写成八种,从最朴素的 1,107 GFLOP/s 到 Metal 4 的 `matmul2d` 在半精度输入上的 32,581(N = 2048,M5 Max)。最快的那一种用上了 M5 的 Neural Accelerator,这是从吞吐推断的,没有观测到。见[性能](#性能矩阵乘的八种写法)。

## 它是什么,不能做什么

它是 Apple Silicon 上的一套开源 GPU 计算栈,按 CUDA 的层次组织,带着在 GPU 上预训练小模型和做强化学习所需的东西。它是从头写的独立实现:和 NVIDIA 的 CUDA 没有共用代码,不能运行现成的 CUDA 二进制。

- **是什么。** 用 Metal Shading Language(MSL,写 Metal kernel 用的语言,基于 C++)写的 kernel、建在 Metal API 上的运行时、几个运算库,以及带 autograd、网络层和优化器的框架;在这之上,是一个小 GPT、一个在 GPU 上跑的、给强化学习用的 CartPole 环境,以及让矩阵乘用上 half 的混合精度。含注释,不含测试、示例和基准测试,核心四层约 2,760 行 Python 和 MSL,GPT 部分约 980 行,强化学习部分约 570 行,混合精度部分约 2,610 行。这些足够在 GPU 上端到端训练三个模型:MNIST 上的两层网络、一个小 GPT 和一个 CartPole 策略。每个 kernel 文件都把等价的 CUDA 写法放在 Metal 代码旁边,运行时的每个函数都写明它对应 CUDA 的哪个调用,所以懂 CUDA 的人读起来很顺;代码是写来从上往下读的。
- **不能做什么。** 它不能运行现成的 CUDA 程序:既不能跑 CUDA 二进制,也不能跑没改过的 CUDA 项目(比如 PyTorch 的 CUDA 后端)。CUDA 方言垫片只翻译一小块刻意划定的 CUDA C++ 子集,目的是说明两边的差距有多薄,不是拿来跑真实程序。想让现成的 CUDA 代码在 Mac 上跑,去看 [CuMetal](https://github.com/Lulzx/cuda-metal)(把受支持的 CUDA C++ 和 PTX 编译成 Metal kernel)和 [mvcc](https://github.com/doximity/mvcc)(一个兼容 nvcc 的编译器,加一套建在 Metal 4 上的 CUDA 运行时)。OpenCUDA 也是有意做小的:运算只有一小撮,只有 float32,只用一块 GPU。
- **名字。** *Open* 就是开源(open source):从 kernel 往上的整套东西都在这个仓库里,MIT 许可证。Python 包名是 `opencuda`。
- **商标。** CUDA 是 NVIDIA Corporation 的商标,名字里用它只是为了说明这个项目对照的是哪一套技术栈。本项目和 NVIDIA、Apple 都没有关系,也没有得到它们的认可。

## 快速开始

需要一台 Mac、装了 numpy 和 pyobjc-core 的 Python;MNIST 示例还要 MNIST 数据,GPT 还要一份用来训练的文本(可以不给:不给时用本机的 zsh 手册)。所有东西都只在一台机器上测过,所以除了 Metal 4 那一条,下面写的是测过什么,不是已知的最低要求。

- **Mac。** 只在一台 Apple 芯片的 Mac 上测过:M5 Max(`Mac17,14`)、macOS 27.2.1。别的 Mac 没试过。
- **最快的两种矩阵乘和 GPT 示例默认的训练要 Metal 4。** [矩阵乘基准测试](#性能矩阵乘的八种写法)的第 6、7 级,以及 GPT 示例训练默认用的混合精度矩阵乘(`--matmul half`),都按 Metal Shading Language 4.0 编译,要 macOS 26.0 或更新:[Apple 的文档](https://developer.apple.com/documentation/metal/mtllanguageversion/version4_0)写的是从 macOS 26.0 起才有,macOS SDK 的头文件 `MTLLibrary.h` 也把 `MTLLanguageVersion4_0` 标成 `API_AVAILABLE(macos(26.0))`。更老的系统没测过;在那上面训练 GPT 要加 `--matmul naive`。
- **Python 3.9。** 用 3.9.13 测试;代码按 3.9 兼容来写。更新的 Python 没测过。
- **包。** numpy(测试用的是 2.0.2)和 pyobjc-core(测试用的是 11.1,即 `import objc`)。不需要 `pyobjc-framework-Metal` 的 Metal 绑定:`_metal.py` 自己加载 Metal.framework。跑测试要 pytest。MLX 可选:拿它当参照的测试,没装就跳过(MNIST 网络的梯度一个;GPT 好几个,其中包括整个模型那一项;强化学习两个,其中包括整个一次更新那一项;混合精度一个,即整个 GPT 在 half 下的那一项);基准测试能 import 到它时会多画一条 MLX 参照线。

```sh
python3 -m pip install numpy pyobjc-core pytest
python3 -m pytest tests -q
```

`_metal.py` 手工登记了哪些 Metal 方法返回的对象已经 retain 过,这份登记是照 pyobjc-core 11.1 写的。升级 pyobjc-core 之后,先跑内存泄漏测试:

```sh
python3 -m pytest tests/test_runtime.py -q -k test_malloc_free_does_not_leak
```

### 跑示例

用时都是在上面那台 M5 Max 上测的。

| 示例 | 命令 | 用时 | 得到什么 |
|:--|:--|:--|:--|
| [写一个 kernel:SAXPY](#写一个-kernelsaxpy) | `python3 examples/saxpy.py` | 约 0.2 秒 | 对一百万个 float 算 `y = a·x + y`,和 numpy 对拍 |
| [训练一个 MNIST 分类器](#训练一个-mnist-分类器) | `python3 -I examples/mnist_mlp.py` | 训练约 1 秒 | 1 个 epoch 后测试集准确率 96.12% |
| [预训练一个小 GPT](#预训练一个小-gpt) | `python3 -I examples/tiny_gpt.py --text data/philosophy.txt` | 训练约 7 秒 | 验证集 loss 1.2206 nat,外加生成的 500 个字符 |
| [强化学习](#强化学习4096-个-cartpole-环境) | `python3 -I examples/cartpole.py` | 约 12 秒 | 一个能把 CartPole 撑满 500 步的策略 |
| [用 CUDA C++ 写 kernel](#用-cuda-c-写-kernel方言垫片) | `python3 examples/cuda_dialect.py` | 约 0.2 秒 | CUDA 逐行翻成 MSL,运行,再和手写的 MSL 比 |
| [画 Mandelbrot 集](#画-mandelbrot-集) | `python3 -B examples/mandelbrot.py` | 不到 1 秒 | `examples/out/` 里两张 1920×1280 的 PNG |
| [造词模型](#造词模型) | `python3 -B examples/words.py` | 约 1 分钟 | 造出来的 30 个词 |
| [矩阵乘基准测试](#性能矩阵乘的八种写法) | `python3 bench/matmul_ladder.py --quick` | 几秒钟 | 八种写法在 N = 256 到 1024 时的 GFLOP/s |

`-I`(隔离模式)的解释见 [MNIST 数据](#mnist-数据);`-B` 只是让 Python 不写 `.pyc` 文件。`examples/out/` 不进 git。

### MNIST 数据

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

**MNIST 示例为什么加 `-I`。** 这些文件是从网上下载的。`-I`(隔离模式)让 Python 启动时不把脚本所在的目录放进 import 路径、不理会 `PYTHON*` 环境变量、不加载用户级 site-packages。这样读下载文件的那个进程能 import 的只剩标准库、装好的包,以及脚本为了找到 `opencuda` 自己加进去的仓库根目录。读文件的代码本身只用 `gzip` 和 `np.frombuffer`:不用 pickle,没有能执行代码的环节。副作用一个:用 `pip install --user` 装的包,加了 `-I` 就找不到。

### GPT 用的文本

仓库里不带训练用的文本。有两条路:

- **离线。** 不给 `--text`,直接运行 `examples/tiny_gpt.py`。它先找 `data/tinyshakespeare.txt`;找不到,就把本机的 zsh 手册(`man zshall | col -b`)存成 `data/zsh_manual.txt`,拿它来训练。
- **复现下面 GPT 的数字。** 从 MIT 的 [Internet Classics Archive](https://classics.mit.edu/) 下载柏拉图和亚里士多德的五个公版英译本,再用 `examples/prepare_philosophy.py` 整理:

```sh
mkdir -p data/philosophy_raw
curl -L -o data/philosophy_raw/plato_republic.txt https://classics.mit.edu/Plato/republic.mb.txt
curl -L -o data/philosophy_raw/plato_laws.txt https://classics.mit.edu/Plato/laws.mb.txt
curl -L -o data/philosophy_raw/aristotle_nicomachaen.txt https://classics.mit.edu/Aristotle/nicomachaen.mb.txt
curl -L -o data/philosophy_raw/aristotle_metaphysics.txt https://classics.mit.edu/Aristotle/metaphysics.mb.txt
curl -L -o data/philosophy_raw/aristotle_poetics.txt https://classics.mit.edu/Aristotle/poetics.mb.txt
python3 -I examples/prepare_philosophy.py data/philosophy_raw data/philosophy.txt
python3 -I examples/tiny_gpt.py --text data/philosophy.txt
```

- **得到什么。** 2026-12-03 时,五个文件依次是 680,821、764,021、467,402、619,107、82,726 字节。整理后的文本有 2,563,790 个字符,其中不同的字符 81 种。
- **整理脚本做了什么。** 去掉网站加的页眉和末尾的版权声明,以及《理想国》前面译者 Jowett 自己写的导言,只留作品正文;去掉卷与卷之间的横线,把连续的空行压成一个。然后先放每部作品的前 90%,再放每部作品的最后 10%。`tiny_gpt.py` 把文件最后 10% 留作验证集,所以验证集大致是五部作品各自的最后 10%,而不是只落在最后一部作品的结尾。
- **译者和版权。** 《理想国》《法律篇》是 Jowett 译的,《尼各马可伦理学》《形而上学》是 W. D. Ross 译的,《诗学》是 S. H. Butcher 译的。五个译本都是 1908 年或更早出版的,在美国属于公有领域。网站对自己的排版声明了版权,所以这份文本不进仓库(`data/` 不进 git)。
- **为什么又加 `-I`。** 两个脚本读的都是下载来的文件,原因和 MNIST 示例一样。

## 架构

### 四层

GPU 程序分两部分:一部分在 GPU 上跑,另一部分在 CPU 上跑、指挥 GPU 干活。CUDA 的技术栈分四层。本仓库每层都自己写了一版,每一层只调用紧挨着的下一层。GPT、强化学习、混合精度三部分是单独的文件,建在同样的四层上。

| 层 | 大白话 | CUDA 里叫什么 | 本仓库里是 |
|:--|:--|:--|:--|
| **1 kernel** | 在 GPU 上跑的函数。GPU 一次启动成千上万份拷贝,每一份叫一个*线程*,线程按自己的编号挑出自己负责的那个元素。 | CUDA C++ 里的 `__global__` 函数 | `opencuda/layer1_kernels/*.metal`(20 个文件),以及 CUDA 方言垫片 `opencuda/layer1_cuda_dialect.py` |
| **2 运行时** | CPU 这边的几个调用:申请 GPU 内存(用完的留在缓存里,下次直接拿)、把数据拷进拷出、发射 kernel、等它跑完。 | libcudart:`cudaMalloc`、`cudaMemcpy`、`kernel<<<grid, block>>>(...)`、`cudaDeviceSynchronize` | `opencuda/layer2_runtime.py` |
| **3 库** | 用 kernel 搭好的现成运算,上面几层不用再想线程的事:矩阵乘、加法、ReLU、求和、softmax 交叉熵;GPT 还有批量矩阵乘、因果 softmax、LayerNorm 和 AdamW 的一步更新;强化学习还有 CartPole 走一步、按策略抽动作、算回报和带权交叉熵;混合精度还有 half 输入的矩阵乘,以及写出之前就加好 bias、残差、过完 ReLU 的 `Linear`。 | cuBLAS(线性代数)、cuDNN(神经网络算子) | `opencuda/layer3_blas.py`;GPT:`opencuda/layer3_transformer.py`;强化学习:`opencuda/layer3_rl.py`;混合精度:`opencuda/layer3_half.py` |
| **4 框架** | 会记住自己是怎么算出来的 Tensor,所以 `loss.backward()` 能找到每个梯度;上面再加网络层和优化器。 | PyTorch | `opencuda/layer4_autograd.py`、`opencuda/layer4_nn.py`;GPT:`opencuda/layer4_transformer.py`;强化学习:`opencuda/layer4_rl.py`;矩阵乘后端的开关和混合精度:`opencuda/layer4_half.py` |

`opencuda/_metal.py` 是管道代码,不算一层:只有它直接碰 Objective-C(通过 pyobjc-core),替别的文件够到 Metal API。

下文会用到的几个词:

- **线程、block、grid。** 发射一次 kernel 会启动一个 *grid*,grid 由若干 *block* 组成。block 是一组线程,组内可以共用一块很快的片上内存,也可以互相等待。Metal 把 block 叫 *threadgroup*。
- **warp、SIMD-group。** block 里一起执行指令的 32 个线程。CUDA 叫 warp,Metal 叫 SIMD-group。测试用的 M5 Max 上也是 32 个。
- **全局内存、共享内存。** 全局内存是每个线程都能访问的大块 GPU 内存(Metal 里是 `device` 地址空间)。共享内存是每个 block 独有的一小块片上内存(Metal 里是 `threadgroup`)。Apple 芯片上 CPU 和 GPU 用同一块物理内存(*统一内存*),所以「把数据拷到 GPU」只是一次普通的内存拷贝。

### 代码守的规矩

- 每一层只调下一层:4 → 3 → 2 → 1。
- 计算路径上不用 MLX、MPS(Metal Performance Shaders)、Accelerate、PyTorch。numpy 只在 CPU 上装数据,以及在测试里当参照;GPT 示例里它还算计数表参照,并从 GPU 返回的打分里抽出生成的每个字符,强化学习示例里它生成要拷上 GPU 的随机数。
- Tensor、参数和梯度全程 float32,因为 Apple GPU 没有 64 位浮点。输入是 float64 时会报错并说明原因。唯一用到更低精度的是混合精度:矩阵乘的两个输入在 GPU 上临时转成 half,乘完仍输出 float32(见[训练速度](#训练速度))。

## 示例

### 写一个 kernel:SAXPY

SAXPY 用一个 kernel、一次发射,对一百万个 float 算 `y = a·x + y`。kernel 在 `opencuda/layer1_kernels/saxpy.metal`;`examples/saxpy.py` 的每一步旁边都用注释写了 CUDA 版本。

<table>
<tr><th>CUDA(<code>examples/cuda_dialect.py</code>)</th><th>MSL(<code>opencuda/layer1_kernels/saxpy.metal</code>)</th></tr>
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
    uint i = block_idx * block_dim + thread_idx;   // 就是 [[thread_position_in_grid]],别的 kernel 直接用它
    if (i < n) y[i] = a * x[i] + y[i];
}
```

</td></tr>
</table>

CUDA 那一栏取自 `examples/cuda_dialect.py` 里的源码字符串;`saxpy.metal` 开头的注释里是同一个 kernel。两边的函数体一模一样。不同的地方,照那段注释的说明:

1. `__global__` 换成 `kernel`。
2. 每个指针都要写明地址空间。`device` 就是 CUDA 的全局内存。`n`、`a` 这类标量写成 `constant` 引用,CPU 这边用 `setBytes` 把值抄进去;按值传的结构体(`constant S& s`,一次更新几个参数的 AdamW 用它)也一样整块抄进去,不到 4 KB 才行。每个参数有一个编号的槽位 `[[buffer(i)]]`,CPU 按槽位绑定参数。
3. `threadIdx`、`blockIdx`、`blockDim` 不是全局变量,而是带属性的参数,用到哪个才声明哪个。算下标那一行的注释说,`block_idx * block_dim + thread_idx` 在 MSL 里有现成的属性 `[[thread_position_in_grid]]`,别的 kernel 直接用它。

`if (i < n)` 是因为 grid 按整块向上取整:最后一个 block 可能有线程落在数组末尾之外,它们什么都不做。

CPU 这边的发射(`examples/saxpy.py`):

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
| `cudaMalloc(&d_x, nbytes)` | `d_x = rt.malloc(nbytes)` | 一块 shared 存储模式的 Metal buffer,CPU 和 GPU 都能访问。先从缓存里拿同样字节数的,里面是旧数据 |
| `cudaMemcpy(d_x, x, nbytes, cudaMemcpyHostToDevice)` | `rt.memcpy_htod(d_x, x)` | 先等之前的 kernel 跑完,再做普通拷贝 |
| `cudaMemcpy(y, d_y, nbytes, cudaMemcpyDeviceToHost)` | `rt.memcpy_dtoh(y, d_y)` | 先等 GPU,再拷贝 |
| `saxpy<<<grid, block>>>(n, a, d_x, d_y)` | `saxpy.launch(grid, block, np.uint32(n), a, d_x, d_y)` | 和 `<<<>>>` 一样是异步的:录进开着的 command buffer 就返回,攒着一起提交;返回一个 `Launch` |
| `cudaDeviceSynchronize()` | `rt.synchronize()` | 先把攒着的发射提交,再等;kernel 出的错在这里报 |
| `cudaEventElapsedTime(&ms, start, stop)` | `launch.elapsed_ms()` | 用这次发射所在 command buffer 在 GPU 上的开始、结束时间戳算:攒批时是整批,量单次发射先 `rt.set_launch_batch(1)` |
| `cudaFree(d_x)` | `rt.free(d_x)` | 真的还掉,不进缓存 |
| `cudaMemPoolTrimTo`(用在 `cudaMallocAsync` 的内存池上) | `rt.empty_cache()` | 把缓存里没人用的 buffer 全部还掉;PyTorch 里是 `torch.cuda.empty_cache()` |
| nvcc 或 NVRTC,再 `cuModuleGetFunction` | `rt.load_module("saxpy.metal").kernel("saxpy")` | 运行时从源码编译 |

输出:

```text
设备: Apple M5 Max
n = 1048576,grid = 4096 个 block,block = 256 个线程
和 numpy 的最大误差:0
GPU 耗时:0.166 ms
对拍通过
```

GPU 耗时每次都不一样:只发射了一次,GPU 可能还没升频。正经的计时见[矩阵乘基准测试](#性能矩阵乘的八种写法)。和 numpy 的误差正好是 0,原因值得一说:GPU 编译器可以把 `a * x[i] + y[i]` 融合成一次 FMA(fused multiply-add,乘和加做完只舍入一次),numpy 则是乘完舍入一次、加完再舍入一次。这里 `a` 是 2,乘 2 不产生舍入,两种算法的结果逐位相同。把 `a` 换成 1.7,误差就在 1e-7 左右。

运行时这一层和 CUDA 不一样的地方(每一条都写在 `layer2_runtime.py` 的 docstring 里):

- **统一内存。** `memcpy_htod` 只是统一内存里的一次普通拷贝,不走 PCIe(CPU 和独立显卡之间的总线)。它照样先等之前的 kernel 跑完,和 `cudaMemcpy` 在默认 stream 上的行为一样(stream 是 CUDA 里按顺序执行的一条 GPU 任务队列)。
- **先录再交。** CUDA 一句 `<<<>>>` 就进了 stream。Metal 要从 queue 拿一个 command buffer,把 pipeline、buffer、threadgroup 个数录进去,再 commit。本仓库一直开着一个 command buffer,每次发射往里录一次 dispatch 就返回,攒满 16 次才 commit;一次发射绑定的 buffer 合计到 16 MB 时录完立刻 commit,这样大 kernel 之间仍能在 GPU 上重叠(`rt.set_isolate_large(True)` 让它不和前面攒着的小 kernel 同在一个 command buffer;哪种快看负载,默认不开);主机要等结果时(`synchronize()`、`memcpy_*`、`view()`)也先把攒着的 commit。每次发射都新建一个 command buffer 再 commit,主机开销大到训练小模型时 GPU 有一半时间在等。`rt.set_launch_batch(1)`(或环境变量 `OPENCUDA_LAUNCH_BATCH=1`)回到每次发射一个 command buffer。CUDA 的公开 API 里没有这种自动攒批;它一次交一串 kernel 的做法是 CUDA Graph,要先显式录成图。
- **顺序。** CUDA 同一个 stream 里的操作一个接一个执行。同一个 command buffer 里的 dispatch 也按录入的顺序一个接一个执行(encoder 是默认的串行类型)。不同的 command buffer 之间,Metal 的 queue 只保证它们按 commit 的顺序*开始*。后一个 kernel 能读到前一个写完的结果,靠的是 buffer 上的 hazard tracking:Metal 记下哪个命令要写哪块 buffer,后面用到这块 buffer 的命令要等它写完才跑。所以结果和 CUDA 一样,但互不相干的几次发射在计时上可能重叠。
- **报错。** `rt.synchronize()` 报出出错的 kernel 之后就清账。报错时列出出错的 command buffer 里有哪些 kernel,攒批时分不出是其中哪一个。CUDA 里非法访存这类错是 sticky 的:之后所有 CUDA 调用都返回同一个错,只能重启进程。
- **浮点。** Metal 默认按 fast math 编译,允许编译器为了快而不守 IEEE 754 的规矩。本仓库改成 safe 模式加精确版数学函数,向 nvcc 的默认看齐。这样也不能保证和 nvcc 编出来的结果逐位相同,原因不止一处:两边的编译器可能把不同的乘加融合成 FMA;数学函数的误差上限不同(以 ULP 计,即最后一位上的单位);非规格化数(最贴近 0 的那些极小的数)和舍入方式的规定也不同,比如 Metal Shading Language 规范允许把非规格化数冲成 0。CUDA 方言垫片在 docstring 的「已知不保证」里列了这几条。
- **缓存分配器。** `cudaMalloc` 自己不缓存;PyTorch 的缓存分配器在框架那一层。本仓库放在第 2 层,因为只有 `DeviceBuffer` 的析构能确定地知道「没人用了」:一块 `DeviceBuffer` 在 Python 里最后一个引用消失时,底层的 Metal buffer 进缓存,下次 `malloc` 同样的字节数时直接拿去用;显式的 `free()` 真的还掉。`empty_cache()` 把缓存全部还掉,对应 `torch.cuda.empty_cache()`;CUDA 运行时里最接近的是给 `cudaMallocAsync` 的内存池调 `cudaMemPoolTrimTo`。`memory_allocated()` 包含缓存,相当于 `torch.cuda.memory_reserved()`。为什么要缓存:每个运算的输出都是一块新 `malloc` 的 buffer,而 kernel 往新分配的内存里写只有约 50 GB/s(100 MB 一块,新的 2.3 毫秒,复用的 0.35 毫秒);没有缓存时,GPT 用 half 训练在最大的那个配置上只比用 float32 的 `mpp` 快 7% 到 10%,在小一些的配置上还不如它。
- **回收的内存里是旧数据,也可能还有人在用。** `cudaMalloc` 也不清零(文档原话 "The memory is not cleared"),所以每个 kernel 都把输出整块写满,不指望它一开始是 0。回收的 buffer 可能还被排队中的 kernel 读写着:GPU 上,新的读写排在它们后面(同一个 command buffer 里按录入顺序执行,不同 command buffer 之间靠 hazard tracking),结果是对的;主机上,`view()` 先 `synchronize()` 再给出视图,给出过视图的 buffer 不进缓存。代价是本来能在 GPU 上重叠的 kernel 被串成一条:所以超过 256 MB 的单块不缓存(否则 CartPole 慢 13%),用 `naive` 矩阵乘训练 GPT 仍慢 5% 到 9%。缓存的总量上限是 GPU 建议工作集的四分之一(测试机上是 7.0 GiB)。缓存不淘汰用不到的大小,分配失败时也不会先清掉缓存再试一次。

### 训练一个 MNIST 分类器

一个 784 → 128 → 10 的网络学认手写数字,前向、反向、参数更新全在 GPU 上。这一节讲一个训练步里每一层各干了什么,以及 autograd 到底在做什么。

```sh
python3 -I examples/mnist_mlp.py
```

```text
训练样本 60000,测试样本 10000,batch 64,lr 0.1,epochs 1
epoch 1:平均 loss 0.2636,训练 0.5 秒(119349 样本/秒)
测试集准确率:96.12%(9612 / 10000)
```

- **结果。** 在 M5 Max 上 1 个 epoch(把训练集完整过一遍)训练约 1 秒,测试集准确率 96.12%。秒数每次略有不同。
- **输入的标准化。** 输入做了和 [PyTorch 官方 MNIST 示例](https://github.com/pytorch/examples/blob/main/mnist/main.py)相同的标准化 `Normalize((0.1307,), (0.3081,))`:减去训练集像素的均值,再除以标准差。只除以 255、不做这一步时,同样的运行是 92.86%。说清楚先后:这一步是看到 92.86% 之后才加的。
- **参数。** `--epochs`(默认 1)、`--limit N`(只用前 N 个训练样本)、`--lr`(默认 0.1)、`--data`(默认 `data/mnist`)。

训练循环读起来几乎就是 PyTorch。左边每一行都出自 `examples/mnist_mlp.py`,右边是文件里写在它旁边的 PyTorch 写法:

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
| 2 运行时 | 发射攒进一个 command buffer,16 次一交。同一个 command buffer 里按录入顺序执行;command buffer 之间的顺序靠 hazard tracking:更新某个权重之前,要等所有读这个权重的 kernel 跑完。`item()` 会等之前提交的所有 kernel 跑完。 | `layer2_runtime.py` |
| 1 kernel | `matmul_naive.metal`、`bias.metal`、`elementwise.metal`(ReLU、它的反向,以及反向传播起步时填 1 的 fill)、`softmax_xent.metal`、`reduce_sum.metal`、`transpose.metal`、`saxpy.metal` 里的 kernel。 | `layer1_kernels/` |

和 PyTorch 故意不同的地方(每一条都写在对应的代码旁边):

- **`.grad` 是替换,不是累加。** `backward()` 每次生成新的梯度,`SGD.step()` 用完就把 `.grad` 设成 `None`,所以没有 `zero_grad()`。合起来相当于 PyTorch 的 `zero_grad(set_to_none=True)`、`backward()`、`step()`,区别是 PyTorch 在 step 之后 `.grad` 还在。
- **一张图只能 backward 一次。** `backward()` 边走边拆图,内存立刻回收。没有 `retain_graph`。
- **原地更新没有版本检查。** 建好图之后、`backward()` 之前调用 `step()`,梯度会悄悄按改过的权重算,不报错。
- **`relu(NaN)` 是 0**,和 CUDA 的 `fmaxf` 一样;`torch.relu(NaN)` 仍是 NaN。所以 NaN 可能藏在网络中间;脚本会检查 loss 是否有限。
- **`Linear` 的权重按 `[in, out]` 存**,是 PyTorch `[out, in]` 的转置,前向直接算 `x @ W`。
- **标签是 `uint32`**(PyTorch 用 int64)。标签越界时 loss 是 NaN,这一行的梯度也是 NaN。

### 预训练一个小 GPT

一个字符级的 GPT 学着一个字符一个字符地往下续写英文。这里的 GPT 指 GPT-2 那种只有解码器的 transformer,缩小了很多倍:模型读进一段文字,在每个位置上给「下一个字符可能是什么」打分。和 MNIST 分类器一样,前向、反向、参数更新全在 GPU 上,一路穿过同样的四层。这一节讲 transformer 比 MNIST 网络多要哪些运算、注意力怎样拆成几个普通的 kernel、AdamW 在 GPU 上做了什么,以及训练靠什么快起来。

```sh
python3 -I examples/tiny_gpt.py --text data/philosophy.txt
```

`data/philosophy.txt` 怎么来,见 [GPT 用的文本](#gpt-用的文本)。代码在 `examples/tiny_gpt.py`(训练脚本)、`opencuda/layer4_transformer.py`(模型)、`opencuda/layer3_transformer.py`(它底下的库函数),以及三个 kernel 文件 `attention.metal`、`layernorm.metal`、`adamw.metal`,每个 kernel 的讲解在这些文件的开头。

训练完,权重存进 `examples/out/tiny_gpt.npz`(默认配置约 2.5 MB;`--save` 换地方,每次训练都会覆盖它)。之后不用再训练,读回来接着你给的开头往下写,生成 500 个字符约一秒:

```sh
python3 -I examples/tiny_gpt.py --load examples/out/tiny_gpt.npz --prompt "What is justice?"
```

读回来的权重和训练结束时逐位相同:同一个种子下,它写出的文字和训练完直接生成的一字不差。模型是接着往下写,不是回答问题;它只认训练文本里出现过的字符(这份文本是 81 个),`--prompt` 里有别的字符就报错。文件里是模型的形状、字符表和全部参数,不含优化器的状态。

这一节会用到的几个词:

- **字符级。** 模型的词表就是文本里出现过的字符,这份语料是 81 个。每个字符在模型眼里是 0 到 80 的一个编号,模型对下一个字符输出 81 个打分(*logits*)。
- **loss 的单位 nat。** loss 是下一个字符的交叉熵,用自然对数算,所以单位是 nat。在 81 个字符里均匀乱猜是 ln 81 = 4.3944。越低越好。
- **注意力。** 每个位置把它前面各个位置的信息加权平均起来,权重是从数据里算出来的。*因果*是说一个位置只看得到自己和更早的位置,所以模型偷看不到它要猜的那个字符。*头*是并排做的几份互不相干的注意力,每份只管向量的一段。
- **LayerNorm。** 把每个位置的向量缩放成均值 0、方差 1,再乘上学出来的 γ、加上学出来的 β。
- **AdamW。** 一种优化器:每个参数记两个滑动平均(梯度的,和梯度平方的),用它们调整每一步的步长,并且每一步把权重缩小一点(*weight decay*,权重衰减)。公式在 `adamw.metal` 开头。

#### 模型和训练循环

默认配置:上下文 64 个字符、宽度 128、4 个头、3 层,每层里的 MLP 宽 512,参数 624,081 个。batch 64。AdamW,学习率峰值 0.003:前 100 步线性升温,之后按余弦降到峰值的十分之一;weight decay 0.01。训练 3,000 步。

左边每一行都出自 `examples/tiny_gpt.py`,右边是 PyTorch 的等价写法,文件里有注释的就照注释:

| 步骤 | 本仓库 | PyTorch |
|:--|:--|:--|
| 模型 | `model = GPT(V, T, width=args.width, heads=args.heads, layers=args.layers, seed=0)` | `model = GPT(...).to("cuda")` |
| 优化器 | `opt = AdamW(model.parameters(), lr=args.lr)` | `opt = torch.optim.AdamW(model.parameters(), lr=...)` |
| 前向 | `loss = cross_entropy(model(x), Tensor.from_numpy(y))` | `F.cross_entropy(model(x).view(-1, V), y.view(-1))` |
| 反向 | `loss.backward()` | `opt.zero_grad(); loss.backward()` |
| 更新 | `opt.step()` | `opt.step()` |
| 下一个字符 | `logits = model(np.array([ids[-T:]])).numpy()[-1].astype(np.float64) / args.temperature`,再在主机上用 numpy 做 softmax、抽样 | `logits = model(idx)[:, -1, :] / temperature`;`idx_next = torch.multinomial(F.softmax(logits, -1), 1)` |

模型本身,`layer4_transformer.py` 里的 `GPT.__call__`:

```python
x = one_hot(idx, self.vocab) @ self.token_table             # [B·T × C]
x = add_position(x, self.position_table, batch)
for block in self.blocks:
    x = block(x, batch)
return self.head(self.ln_f(x))
```

每个块是 pre-LN,和 GPT-2 一样:先 `x = x + 注意力(LN1(x))`,再 `x = x + MLP(LN2(x))`,MLP 是 Linear(C, 4C) → ReLU → Linear(4C, C)。

- **参数。** `--text`、`--steps`(默认 3000)、`--lr`(峰值,默认 3e-3)、`--batch`、`--context`、`--width`、`--heads`、`--layers`、`--eval-every`(默认 500)、`--chars`(最后生成多少个字符,默认 500)、`--temperature`(默认 0.8)、`--seed`(生成时抽样的种子,默认 3)、`--prompt`(生成从这段文字接着写,不给就从一个换行开始)、`--save`(训练完权重存到哪,默认 `examples/out/tiny_gpt.npz`,给空字符串就不存)、`--load`(不训练,读存下的权重直接生成)、`--matmul`(训练用的矩阵乘后端,默认 `half`,见[训练速度](#训练速度);也可以选矩阵乘基准测试里的后端,比如全程 float32 的 `naive`、`mpp`;`half` 和 `mpp` 要 macOS 26 以上)。
- **`--matmul` 只管训练。** 它管训练和训练中的评估;最后的生成一律用 `naive`。生成一次只算一条序列,时间花在发射 kernel 的次数上,half 多出来的转换反而让它变慢(混合精度刚接上时量的:2,000 个字符,half 要 6.7 秒,`naive` 4.5 秒;之后两边都快了,没有重量)。生成不看 `--matmul`,所以不管训练用哪个后端,读回权重生成的文字都和训练完直接生成的逐字节相同。
- **验证集怎么切。** 文本的前 90% 训练、后 10% 验证,按连续的一段切,不打乱。

#### 注意力拆成普通的 kernel

PyTorch 一句 `F.scaled_dot_product_attention(q, k, v, is_causal=True)` 就做完多头因果注意力。这里拆开写(`layer4_transformer.py` 里的 `Block.attention`):

```python
q, k, v = (split_heads(f(h), batch, self.heads) for f in (self.query, self.key, self.value))
scores = bmm(q, k, transpose_b=True)                       # (B·H, T, T)
weights = causal_softmax(scores, 1.0 / math.sqrt(q.shape[2]))
return self.proj(merge_heads(bmm(weights, v), batch))      # (B·H, T, D) → [B·T × C]
```

激活一律是二维的 `[B·T × C]`:B 个序列,每个 T 个位置,每个位置 C 个数。只有在注意力内部才是 `(B·H, T, D)`,每个序列的每个头一组,D = C / H。一步一步看:

1. 三个 `Linear`(和 MNIST 网络用的是同样的矩阵乘和加 bias 的 kernel)算出 query q、key k、value v。
2. `split_heads` 用 `permute0213` kernel 把 `[B][T][H][D]` 排成 `[B][H][T][D]`,即交换四维里中间的两维。
3. `bmm(q, k, transpose_b=True)` 一次发射就把 B·H 组的 T×T 打分表全算完。转置不复制数据:kernel 只是换个步长读 k。
4. `causal_softmax` 把打分乘以 1/√D,把每一行变成加起来等于 1 的权重,只算到这一行自己的位置为止;其余的格子写精确的 0。
5. `bmm(weights, v)` 按权重混合 value,`merge_heads` 用同一个 `permute0213` 把各个头并排放回去,最后一个 `Linear` 做投影。

上面是 float32 后端的做法。混合精度(`--matmul half`,GPT 示例训练的默认)时,这一整段在计算图里合成一个运算;下面「几块中间量只存 half」那几个开关关着时,算的数和上面一步步做逐位相同,开着(默认)时反向里多两处舍入成 half。做法见下面「混合精度」里「注意力合成一个运算」那一条。

#### GPT 部分加了什么

7 个 kernel,放在 3 个文件里;第 3 层、第 4 层各一个文件;这 5 个文件共 731 行(后来加的 `adamw_multi.metal` 不算在内,见表的最后一行)。其余都和 MNIST 网络共用:`Linear` 的矩阵乘和加 bias、残差连接的 `add`、ReLU、交叉熵,以及 LayerNorm 反向要用的 `column_sum`。下表里 CUDA 和 PyTorch 的对应照抄自 kernel 文件开头和 docstring,这些对照是对着官方文档核过的。

| kernel(文件) | 做什么 | 对应 |
|:--|:--|:--|
| `permute0213`(`attention.metal`) | 交换四维里中间的两维:`[n0][n1][n2][n3]` → `[n0][n2][n1][n3]`。拆头、并头都用它;反向就是反过来再换一次。 | PyTorch:`x.permute(0, 2, 1, 3).contiguous()`。cuBLAS 没有对应的函数。cuDNN 里最接近的是 `cudnnTransformTensor`,输入的描述符按换过的轴写步长;它从 cuDNN 9.0 起标成了 deprecated。 |
| `bmm`(`attention.metal`) | 一批矩阵乘 `C[g] = op(A[g])·op(B[g])`,grid 的 z 坐标选第几组 g。转置靠换步长。这是 float32 的路径;混合精度时,第 4 层的 `bmm` 改走 `half.metal`。 | `cublasSgemmStridedBatched`;PyTorch:`torch.bmm` |
| `causal_softmax_forward`、`causal_softmax_backward`(`attention.metal`) | 按行算 softmax(scale·x),第 r 行只看前 r % T + 1 个数,其余是 0。反向直接用前向的输出,不重算。 | 前向没有一个 cuDNN 调用直接对应:`cudnnSoftmaxForward` 没有掩码,它的 alpha 乘在结果上,不缩放输入。反向对应 `cudnnSoftmaxBackward`,取 alpha = scale、beta = 0。PyTorch:`(x * scale).masked_fill(mask, float("-inf")).softmax(-1)`。 |
| `layernorm_forward`、`layernorm_backward`(`layernorm.metal`) | 每行做 LayerNorm,ε = 1e-5。前向顺手存下每行的均值和 1/√(方差 + ε) 给反向用;反向逐格写出 dy·x̂,γ、β 的梯度要的求和交给 `column_sum`。 | PyTorch:`torch.native_layer_norm`(同样返回 (y, mean, rstd))和 aten 算子 `native_layer_norm_backward`。cuBLAS 没有对应。cuDNN 旧 API 的 `cudnnNormalizationForwardTraining` 只有逐激活、逐通道两种模式,也没有直接对应。 |
| `adamw`(`adamw.metal`) | AdamW 的一步,原地更新,一个线程管参数的一个元素。 | `torch.optim.AdamW` 的 `step()`。cuBLAS、cuDNN 里没有优化器。 |
| `adamw_multi`(`adamw_multi.metal`) | 同样的一步,一次发射更新最多 7 个参数,每个参数用自己的步数;每个元素的算式和 `adamw` 一样,结果逐位相同。`AdamW` 默认用它。 | `torch.optim.AdamW(..., fused=True)` 的 `step()`。 |

其中两条是从文档的定义推出来的,不是文档的原话:拿 `cudnnTransformTensor` 当换轴用,以及 `cudnnSoftmaxBackward` 取 alpha = scale。

第 3 层 `layer3_transformer.py` 给上面每个 kernel 配一个函数(`permute0213`、`bmm`、`causal_softmax`、`causal_softmax_backward`、`layer_norm`、`layer_norm_backward`、`adamw_step`),和 `layer3_blas.py` 一样:挑 kernel、算 grid、发射。第 4 层 `layer4_transformer.py` 在上面搭出运算、模块和优化器,名字照 PyTorch 里对应的东西起:

| 本仓库 | PyTorch |
|:--|:--|
| `add(a, b)`,残差连接用 | `a + b` |
| `add_position(x, table, batch)` | `x + pos_emb(torch.arange(T))` |
| `layer_norm`、`LayerNorm` | `F.layer_norm`、`nn.LayerNorm` |
| `split_heads`、`merge_heads` | `x.view(B, T, H, D).transpose(1, 2)`;`y.transpose(1, 2).contiguous().view(B, T, C)` |
| `bmm(a, b)`、`bmm(a, b, transpose_b=True)` | `torch.bmm(a, b)`、`torch.bmm(a, b.transpose(1, 2))` |
| `causal_softmax(x, scale)` | `(x * scale).masked_fill(mask, float("-inf")).softmax(-1)` |
| `one_hot(indices, classes)` | `F.one_hot(idx, classes).float()` |
| `Block` | 没有这个类。最接近的是 `nn.TransformerEncoderLayer(C, H, 4C, dropout=0, norm_first=True)`,前向时传因果掩码。 |
| `GPT` | 没有这个类。结构照 GPT-2 和 nanoGPT。 |
| `AdamW` | `torch.optim.AdamW`,默认值也一样 |

#### 和 PyTorch、nanoGPT 不一样的地方

- **嵌入不需要新 kernel。** PyTorch 的 `nn.Embedding` 是查表取行,反向要把每个位置的梯度加回它取的那一行。同一个字符出现多次,就有多个线程往同一行加,GPU 上要用原子加,或者先排序。这里的词嵌入是 `one_hot(idx) @ table`:前向取出的一样是那几行,反向是普通的矩阵乘,没有竞争。代价是乘法多做了词表大小那么多倍(大多是乘 0),而且 one-hot 是在主机上建的,每次前向多一个同步点。位置嵌入复用 `add_bias` kernel。只有序列长度正好等于上下文长度时,位置表才能求梯度,训练时总是这样。
- **结构。** pre-LN;激活用 ReLU,GPT-2 用 GELU;没有 dropout;输出层不和词嵌入共享权重。
- **AdamW 对每个参数都做权重衰减**,包括 LayerNorm 的 γ、β 和所有的 bias;nanoGPT 不给这些做衰减。PyTorch 的 `AdamW` 收到一个参数列表时,做法和这里一样。每个参数各记自己的步数,和 PyTorch 的 `state["step"]` 一样;`step()` 用完把 `.grad` 设成 `None`,和 `layer4_nn.py` 里的 `SGD` 一样。`step()` 默认一次发射更新最多 7 个参数(`adamw_multi`;`layer4_transformer.FUSE_ADAMW` 关掉就是每个参数发射一次),两种做法逐位相同。
- **LayerNorm 的方差分两遍算**,先求均值,再求差的平方的均值。一遍算的公式(平方的均值减均值的平方)在均值比波动大得多时是两个大数相减,有效数字会抵消掉。ε 写死为 1e-5。

#### GPT 的结果

在 M5 Max(macOS 27.2.1)上用 `data/philosophy.txt` 测。loss 的单位是 nat,越低越好。

**默认配置**(上面那条命令,训练用默认的 `--matmul half`)。3,000 个训练步用了 7.2 秒,不含中间的评估:每秒 419.6 步,约 172 万个字符;整条命令连评估和生成约 8 秒。在整个验证集上,每一行都是同一批字符:

| 模型 | 验证集 loss |
|:--|--:|
| 在 81 个字符里均匀乱猜 | 4.3944 |
| 看前 1 个字符的计数表 | 2.3496 |
| 看前 3 个字符的计数表 | 1.5704 |
| GPT,默认配置 | 1.2206 |

计数表是从数据里学东西的最简单的模型:对每种前 1 个或前 3 个字符,数一数训练文本里它后面跟过每个字符多少次。每个计数从 1 开始,所以没有哪个字符的概率是 0。GPT 往前最多看 64 个字符。

训练时,脚本每 500 步打印一次验证集里固定一段 32,768 个字符上的 loss。因为只是一段,最后一个数不等于上面的 1.2206:

| 第几步 | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 |
|:--|--:|--:|--:|--:|--:|--:|
| 那一段上的验证 loss | 1.5481 | 1.3882 | 1.3210 | 1.2780 | 1.2533 | 1.2362 |

生成的文字的开头,温度 0.8(打分先除以 0.8 再做 softmax,可能性大的字符会更容易被抽中一点),原样照录:

```text
3 "

"Again, to speak of substance?
I have mention of men also well; for again, both concerned with regard to science to the
man is a man man do for such pyllo beguidant of the most spocritician
of the other sciences and most men who is always in our opinions;
and this right is also to good and the fault, and such shoepher friendship
from means, and are praised of the same alternal things and present and
husband of come from kinds of life, to have not do no dishonour friends,
```

同样的命令跑两次,除了报用时的那几个数,输出逐字节相同。换成全程 float32 的后端,同样 3,000 步:`--matmul mpp` 训练 26.1 秒,loss 1.2202;`--matmul naive` 81.6 秒,1.2202。

**大一点的配置**,`--steps 6000 --context 128 --width 192 --heads 6 --layers 4`:参数 1,835,601 个,训练 47.3 秒(每秒 126.8 步),整个验证集上的 loss 1.1323;同样的命令加 `--matmul mpp` 是 204.9 秒、1.1298。它的窗口长 128 个字符,所以它的验证集比上面计数表用的那批字符少了最后 64 个。约 4,000 步之后开始过拟合:验证集固定那一段上的 loss 在第 4,000 步是 1.1837,到第 6,000 步升到 1.2094,训练 loss 还在降。过拟合这一段对末位上的差别很敏感:同样的设置,只把权重梯度沿 K 拆成 1、2、4、8、16 段(只改加法的顺序,默认 8 段),整个验证集上最后的 loss 在 1.1295 到 1.1340 之间。脚本不保存中途最好的权重。它生成的一段,原样照录:

```text
But none of the sort: in order to make us the assent shall be more
to use the same whenever in the property is in a sense the happy and
been determined by you, by you ought to produce under the latter and
preserve at the procreation of the city shall command what is the
sort of any court or friends, as the inference of the hool deed in
such a principle, but the one is the man not of the things that are
prior in no respect of capacity, but movement in something that cannot
```

说清楚这是什么:一个字符级的小模型。它学到的是拼写、句式和这些译本的文体,不懂意思;写出来的是像样的胡话。

#### 训练速度

同一条默认命令,2026-12-03 全程 float32、用第 1 级 `naive` 矩阵乘时,训练要 101.3 秒(验证集 loss 1.2218);2026-12-04 接上混合精度之后是 37.7 秒(1.2206);之后又做了七轮优化,现在是 7.2 秒(1.2206)。大配置依次是 846.8 秒(1.1311)、113.3 秒(1.1292)、47.3 秒(1.1323)。头一段快在三处:`column_sum` 改成分段求和,矩阵乘用混合精度,第 2 层加了缓存分配器;后一段见下面「七轮优化」和混合精度那九点。

下表是另外单独量的训练速度(量的脚本不在仓库里):batch 64,随机数据,单位是每秒多少步。「改之前」是 `naive` 加上旧的 `column_sum`;后三列是现在的代码,只换矩阵乘的后端。

| 配置 | 参数 | 改之前 | `naive` | `mpp` | `half` |
|:--|--:|--:|--:|--:|--:|
| 上下文 64、宽 128、4 头、3 层(默认) | 624,081 | 28.4 | 36.7 | 114.8 | 419.6 |
| 上下文 128、宽 192、6 头、4 层 | 1,835,601 | 7.0 | 7.81 | 29.1 | 127.5 |
| 上下文 256、宽 384、6 头、6 层 | 10,808,145 | 约 0.8 | 0.74 | 3.66 | 16.91 |

三行里 half 分别是 `mpp` 的 3.7、4.4、4.6 倍。

**七轮优化。** 混合精度刚接上时,上表 `half` 那一列是 82.4 / 53.5 / 9.42。之后一轮一轮往下做,每一轮都在同一个进程里和上一轮的代码交替着量,测试全过、真实语料上的 loss 对得上才算数。下表是全部做完之后(2026-12-05),把每一轮的代码放进同一个进程重新量的:量法同上表,单位是每秒多少步,括号里是相对起点的倍数,三列是上表的三个配置。每一轮做了什么,见下面混合精度的九点和 [SAXPY 那一节](#写一个-kernelsaxpy)末尾。

| 轮次 | 做了什么 | 默认配置 | 第二行的配置 | 第三行的配置 |
|:--|:--|--:|--:|--:|
| 起点 | 混合精度刚接上 | 83.2 (1.00×) | 54.9 (1.00×) | 9.45 (1.00×) |
| 1 | 第 2 层把发射攒进一个 command buffer,16 次一交 | 175.3 (2.11×) | 56.8 (1.03×) | 9.25 (0.98×) |
| 3 | bias、残差、ReLU 并进矩阵乘;权重梯度沿 K 拆开 | 219.8 (2.64×) | 70.1 (1.28×) | 10.60 (1.12×) |
| 4 | 反向少读写几遍梯度 | 270.6 (3.25×) | 90.8 (1.65×) | 11.97 (1.27×) |
| 5 | 注意力合成一个运算 | 323.2 (3.88×) | 111.2 (2.03×) | 15.45 (1.63×) |
| 6 | 少发射几次 | 397.7 (4.78×) | 111.8 (2.04×) | 15.38 (1.63×) |
| 7 | 几块中间量只存 half;MLP 合成一个运算 | 424.6 (5.10×) | 127.6 (2.32×) | 16.97 (1.80×) |

第 2 轮只改了强化学习的示例(矩阵乘默认用 `mpp`,训练 43 秒 → 12 秒),GPT 的数字不变,表里没列。第 1、4、5、6 轮不改任何数值,训练的 loss 和参数逐位相同;第 3 轮改了权重梯度的加法顺序;第 7 轮多了三处舍入成 half 的地方。最小的配置原来卡在发射 kernel 的次数上(每步约 440 次,现在 138 次):第 1 轮一下快了一倍,之后每一轮又各快 7% 到 25%。大的配置卡在内存带宽上(最大的配置每步绑定的 buffer 合计从 34 GB 降到 12 GB):第 1、6 轮对它们几乎没有用,收益来自第 3、4、5、7 轮。

**`column_sum` 分段求和。** LayerNorm 的 γ、β 和每个 bias 的梯度,都要把所有行按列加起来:GPT 里行数是 B·T,4,096 到 16,384;强化学习里是 2,048,000 行。原来一个线程顺着加一整列,只有列数那么多个线程在干活,这个 kernel 占了 GPT 训练 GPU 时间的 32% 到 46%。现在每列按 256 行切成一段段,一个线程加一段,写出各段的部分和,再一轮轮加到只剩一段,和 `sum_all` 的做法一样(`bias.metal`、`layer3_blas.column_sum`)。行数不超过 256 时和原来逐位相同,所以 MNIST 和造词模型的数字没变;行数更大时求和的顺序变了,GPT 和强化学习的数字在最后一两位上和以前不同。

**混合精度。** `--matmul half` 时,第 4 层所有的矩阵乘(`Linear` 和词嵌入用的 `matmul`、注意力用的 `bmm`,连同它们的反向)把两个输入转成 half(16 位浮点),用 Metal 4 的 `matmul2d` 乘,按 float 累加,输出 float32。LayerNorm、softmax、加法、交叉熵、AdamW 这些运算,以及参数和梯度,都仍是 float32。kernel 在 `half.metal`,和矩阵乘基准测试的第 7 级是同一个 `matmul2d`、同样的安全配置,多了转置标志和批量。开关是 `layer4_half.set_matmul(name)`;库的默认仍是 `naive`,只有 GPT 示例的训练默认打开 `half`。接法上有九点:

- **转一次,反复用。** 计算图里算出来的激活,half 副本只转一次,挂在 Tensor 上:同一份喂给 q、k、v 三个 `Linear`,前向和反向也共用。反向进来的梯度也只转一次,dA、dB 共用。参数和输入数据每次前向时现转,副本不挂在参数上,因为优化器会原地改参数,存下来的副本会过时;同一步的反向直接用它的前向转好的那份,那也正是前向实际用到的值。
- **反向不做显式转置。** dA = dC·Bᵀ、dB = Aᵀ·dC 用 `matmul2d` 的转置标志直接读同一份 half;float32 的路径是先用 `transpose` 做出一份转置矩阵。注意力的 `bmm` 也走 `matmul2d`,一次发射算完一批。
- **梯度缩放。** loss 是整批 B·T 个位置的平均,它的梯度带着 1/(B·T),所以反向里的梯度都很小。half 能表示的最小正规数是 6.1e-5,比它小的是非规格化数,有效数字越来越少。不缩放的话,送去转 half 的梯度全落在非规格化区:B·T = 16,384 时,一块梯度里最多 99.8% 的非零元素直接变成 0,参数梯度的相对误差到 0.92。所以反向从「loss 的梯度 = 2¹⁴」起步,参数拿到 `.grad` 时再除回去。只收到一份梯度的参数,这一除并进产出它的那次求和的最后一轮(bias、LayerNorm、拆 K 的权重梯度都是求和),不再每个参数多发射一次;同一个参数用了两次的,照旧先把几份加起来再除。加完再除和以前是同一个乘法,结果逐位相同。
- **bias、残差、ReLU 并进矩阵乘。** GPT 里每个 `Linear` 只发射一次 kernel(`half.metal` 的 `linear_half*`):`matmul2d` 的结果先留在 `cooperative_tensor` 里,分散在这个 threadgroup 128 个线程的寄存器上,每个线程对自己那几格加 bias、有残差的(注意力的输出投影、MLP 的第二层)再加残差、要 ReLU 的(MLP 的第一层)再过 ReLU,然后才写出去。MLP 第一层还在同一个 kernel 里顺手写出输出的 half 副本,第二层直接拿它乘(MLP 合成一个节点之后只写这份 half,见下)。分开做的话,矩阵乘、加 bias、ReLU、加残差、转 half 每一步都要把整块激活再读写一遍。算术和一步步做逐位相同;反向拿输出当 ReLU 的掩码,放行的和拿输入判断时完全一样。
- **权重梯度沿 K 拆开。** `Linear` 的权重梯度 dW = xᵀ·dC 输出很小(GPT 里 128×128 到 384×1536,4 到 144 个 64×64 的块,一块一个 threadgroup),K = B·T 却很长(4,096 到 16,384),threadgroup 太少,喂不饱 GPU。K 能被 8 整除、输出不超过 48 个块时(只对单个矩阵乘,注意力的批量矩阵乘不拆;输出块多了不拆也喂得饱 GPU,拆了反而慢),把 K 切成 8 段,在同一块内存上当成一批 8 个矩阵乘算,再按列把 8 份部分和加起来。加法的顺序变了,梯度在最后几位上和以前不同。
- **反向少读写几遍梯度。** 大配置卡在内存带宽上,最小的配置卡在发射次数上,所以反向里有几步合并了,每一处都和以前逐位相同,在 `layer4_half` 里各有一个开关,方便对比。`Linear` 反向的第一遍是一个 kernel(`half.metal` 的 `linear_grad*`):读进上游梯度(ReLU 那层连同前向的输出,当掩码),写出两个反向矩阵乘都要读的 half 副本,顺手把 bias 梯度的第一轮加出来;以前 ReLU 的反向、转 half、按列求和各自把整块梯度再读写一遍。LayerNorm 的反向不再写出 dy·x̂ 让按列求和读回来,一个 kernel 边现算边把 γ、β 的梯度加起来。残差连接让同一个激活收到两份梯度的地方,加法放进产出第二份的那个 kernel 里做(LayerNorm 的反向,或者 q、k、v 共用输入时 dx 那次矩阵乘的 `matmul2d` epilogue),不再单独一次 `add`。反向里的按列求和都先把 16 行读进寄存器、再按原来的顺序加:线程少的时候(4,096 行 × 128 列只有 2,048 个线程),一次读一个数的线程大部分时间在等内存。
- **注意力合成一个运算。** 注意力那一段原来是十来个运算(q、k、v 三个 `Linear`、三次拆头、`bmm`、softmax、`bmm`、并头、输出投影),每个都写出一块 float 的结果、下一个再读回来转 half;大配置每层光是打分矩阵就是 100 MB。现在整段是计算图里的一个节点(`layer4_half.attention`),中间量不建 Tensor,只写下一步真正要读的那一份:q、k、v 只写 half,而且不拆头,留在 `[B·T × C]` 的排布里;注意力的批量矩阵乘直接在这个排布上按头取子矩阵(`matmul2d` 的张量带行距,第 b 个序列的第 h 个头就是从第 b·T 行、第 h·D 列起的 T 行 D 列);打分不写出去,一个 kernel 沿列一块块现算、直接做因果 softmax,写出反向要的 float 权重和下一个矩阵乘要的 half 副本(`HALF_P` 开着时只写 half 副本,见下);权重乘 value 的结果只写 half,直接写到并头之后的位置。反向同样不拆头并头:dP 并进 softmax 的反向,dS 只写 half,dQ、dK、dV 直接写成 `[B·T × C]`(`HALF_DQKV` 开着时只写 half,见下),q、k、v 三路传给输入的梯度一个 kernel 加完。一次 permute 都不发。下下条那几个开关关着时,逐位相同靠两件事:softmax 里按行求 max、求和那一步仍是一个线程顺着列加一整行,顺序和原来一样;各个输入收到梯度的先后(先是残差和输出投影,再是 v、k、q 三路)也和原来一样。LayerNorm 的结果接着喂给矩阵乘时,同一个 kernel 顺手写出 half 副本。每一处在 `layer4_half` 里都有开关(`FUSE_ATTENTION` 等五个)。
- **少发射几次。** 最小的配置卡在发射次数上:主机每发射一次都要几微秒。所以把几处只是「分几次发」的合成一次,算法和加法顺序都不变,逐位相同:bias、γ、β 的梯度按列求和原来要发射两次(先写出每段的部分和,再加一轮),行数不超过 4,096 时改成一个 threadgroup 管几列的全部段,部分和放在 threadgroup 内存里,第二轮在同一个 kernel 里加完(行数更多时一组装不下全部段,要么读得不连续、要么 threadgroup 太少,反而慢,照旧两轮);注意力节点的反向里,v、k、q 三个 `Linear` 的第一遍一次发射,四个权重拆 K 之后的相加一次发射;AdamW 一次发射更新最多 7 个参数(见上面 GPT 一节)。`layer4_half` 里有两个开关(`COLSUM_ONE_LAUNCH`、`BATCH_NODE_GRADS`),AdamW 的开关是 `layer4_transformer.FUSE_ADAMW`。
- **几块中间量只存 half(不逐位相同)。** 大配置里还有几块 float 的中间量,读它的只有矩阵乘(矩阵乘本来就先把它转成 half),或者只拿它当掩码、当 softmax 反向的 y。现在它们只存 half,`layer4_half` 里四个开关,默认全开。和前几轮不同,这会改变数值的末几位:舍入成 half 的位置多了三处;四个开关全关时,结果和上一版逐位相同。`HALF_P`:注意力节点不再写 float 的 softmax 权重(最大的配置每层 100 MB),softmax 的反向拿 half 的权重当 y。`FUSE_MLP`:MLP(fc、ReLU、out 加残差)和注意力一样合成一个节点,fc 的输出只写 half,反向里 ReLU 的掩码读这份 half,也就是按 half(y) > 0 判断,不再是 y > 0,只在 0 < y ≤ 2⁻²⁵ 时不同(这样的 y 舍入成 half 是 0)。`HALF_DC`:这个节点的反向里,梯度 dc = g·W_outᵀ 在 `matmul2d` 的 epilogue 里套上掩码、只写 half。`HALF_DQKV`:注意力节点反向的 dV、dQ、dK 只写 half。后两项里 fc、q、k、v 的 bias 梯度改由 half 的值按列求和(原来是 float 的值;分段、加法顺序不变)。这些 half 的值本来就是权重梯度和输入梯度用的那一份;梯度缩放 2¹⁴ 下,真实语料上非零值里舍成 0 的最多约 0.1%。误差在哪:y 舍入成 half 之后,每行 y 的和不再正好是 1,dS 每行的和也就不再正好是 0,这点误差在 q、k 的梯度里被 K 和输入的公共分量放大;真实语料上 q、k 那几个参数的梯度和四个开关关着(中间量存 float、其余一样)时差到约 3.5e-3(范数的相对误差),其余参数约 5e-4;随机数据上 q、k 的真梯度几乎全是相消剩下的,差到 1e-1 量级。怎么验证的:每个新 kernel 和「喂给旧 kernel 同样舍入成 half 的值」逐位比,和 float64 按舍入推出来的界比;每个开关单开时,只有该变的那几个梯度变了(其余逐位相同),变了的等于在同样位置舍入的参照,或者在推出来的界里;整个小 GPT 和 MLX 的 float64 参照比,参照在同样的位置舍入;真实语料上的验证 loss 和开关关着时的差在 0.005 以内。

和 PyTorch、CUDA 的对照,照 `layer4_half.py`、`layer3_half.py` 的 docstring:

| 本仓库 | 对应 | 区别 |
|:--|:--|:--|
| `layer4_half.set_matmul("half")` | `torch.set_float32_matmul_precision("medium")` | 最像的一个:都是全局开关,输入输出仍是 float32,内部用低精度。PyTorch 用的是 bfloat16,这里用 half。 |
| 同上 | `torch.autocast("cuda", dtype=torch.float16)` | 也把 matmul、bmm、linear 换成 float16 算,但这些运算输出 float16,这里输出 float32。autocast 缓存的是权重的转换,这里反过来:缓存激活,参数每次前向现转(同一步的反向复用那一份)。 |
| `layer3_half.matmul` | `cublasGemmStridedBatchedEx`,A、B 取 `CUDA_R_16F`,C 取 `CUDA_R_32F`,计算类型 `CUBLAS_COMPUTE_32F` | 都是主机端一次调用算完一批:half 输入,按 float 累加,float32 输出。 |
| `layer3_half.matmul(..., split=8)` | cuBLASLt 的 `CUBLASLT_ALGO_CONFIG_SPLITK_NUM` 配 `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE` | 都是把 K 的几段并行算,部分和按计算类型存着,另一步再加起来。这里拆不拆由调用方定。 |
| `layer3_half.linear` | `cublasLtMatmul` 配 epilogue `CUBLASLT_EPILOGUE_BIAS` 或 `CUBLASLT_EPILOGUE_RELU_BIAS`;残差是 `beta = 1`、C 放残差、D 放输出 | cuBLASLt 的文档没写 beta·C、bias、ReLU 谁先谁后;这里是 bias、残差、再 ReLU。同时写一份输出的 half 副本,没找到对应。 |
| `layer3_half.attention_scores`、`attention_mix`(在 `[B·T × C]` 上按头取子矩阵) | 带指针数组的批量 GEMM:`cublasSgemmBatched` 的 `Aarray` 等是「arrays of pointers to matrices」,`lda` 是每个矩阵的 leading dimension;half 输入、float 累加的应该是 `cublasGemmBatchedEx`(文档目录里有这一节,正文没有核对) | 第 g 组的指针指到子矩阵的起点、`lda` 取 C 就是这里的取法(这一条是从文档的定义推出来的,不是原话)。strided-batched 那一族做不到:相邻两组起点的差不是常数。 |
| `layer3_half.linear_grad` | cuBLASLt 的 epilogue `CUBLASLT_EPILOGUE_DRELU_BGRAD`("Apply independently ReLu and Bias gradient to matmul output") | 都是一次出 ReLU 的梯度和 bias 的梯度。cuBLASLt 是在一次矩阵乘的输出上做,ReLU 的掩码另给一个输入;这里是两个反向矩阵乘之前单独一遍,掩码用前向的输出。文档没写它的 bias 梯度是在掩码之前还是之后求的;这里是之后。 |
| 反向的起点乘 2¹⁴,参数的梯度再除回去 | `torch.amp.GradScaler` | 去掉了动态的部分:不检查梯度里有没有 inf、NaN,不跳过这一步,也不调整缩放的倍数。 |

**Neural Accelerator:推断,没有观测到。** 单独量 kernel,half 输入的 `matmul2d` 是 35 到 50 TFLOP/s,float 输入的约 12。和[矩阵乘那一节](#apple-gpu-和-nvidia-不一样的地方)一样,只能由吞吐推断它用上了 M5 的 Neural Accelerator;系统没有接口报告加速器有没有被用上。

**缓存分配器。** 每个运算的输出都是一块新 `malloc` 的 buffer,往新分配的内存里写很慢;没有缓存时,half 的训练在表里最大的配置上只比 float32 的 `mpp` 快 7% 到 10%,在另外两个配置上还不如它。现在用完的 buffer 留在第 2 层的缓存里,下次要同样大小的就直接拿去用。做法、和 CUDA 与 PyTorch 的对照、代价,见 [SAXPY 那一节](#写一个-kernelsaxpy)末尾运行时和 CUDA 不一样的地方。

**和 nanoGPT 比。** nanoGPT 的 README 说,它的 shakespeare-char 配置(6 层、6 头、宽 384、上下文 256、batch 64,约 1,065 万参数)在一块 A100 上约 3 分钟训练完 5,000 步,折合每秒约 28 步,用的是 PyTorch 2 的编译加 bf16。这是它自己的公开说法,不是这里量的。上表第三行和它差不多大(1,081 万参数;没有 dropout、不共享输出层权重、词表 81),这里是每秒 16.97 步,大约是它的六成;混合精度刚接上时是每秒 9.4 步,再之前约 0.8 步。两边的数据、词表和结构细节都不同,只能当量级看。

**同一台机器上和 MLX 比。** 同样的结构也用 MLX 训练了一遍,按惯用写法写(`mlx.nn` 的层、MLX 内置的带因果掩码的快速注意力、它的 AdamW,整个更新过 `mx.compile`),参数个数完全相同。两边在同一个进程里轮着量,每个配置 5 轮:batch 64,随机数据,单位是每秒多少步。MLX 的版本很要紧:MLX 从 0.30.0(2025 年 11 月)起就支持 M5 的 Neural Accelerator,用的是同一个 `matmul2d`。第一张表对的是 MLX 0.32.5,量的时候(2026-12-06)的最新版;第二张表对的是 0.29.3,最初做这个对比时装的版本,那时 MLX 还没有这项支持。

对 MLX 0.32.5(Python 3.14.6,numpy 2.5.5):

| 变体 | 默认配置 | 第二行的配置 | 第三行的配置 |
|:--|--:|--:|--:|
| OpenCUDA,`half`(混合精度) | 430.2 | 127.2 | 16.39 |
| OpenCUDA,`mpp`(float32) | 113.6 | 28.6 | 3.61 |
| MLX 0.32.5,float32 | 242.0 | 58.5 | 9.67 |
| MLX 0.32.5,float32,compiled | 317.7 | 65.6 | 9.99 |
| MLX 0.32.5,bfloat16,compiled | 397.7 | 110.0 | 16.50 |
| MLX 0.32.5,float16,compiled(loss 变成 NaN) | 403.3 | 110.9 | 16.64 |

对 MLX 0.29.3(Python 3.9.13,numpy 2.0.2):

| 变体 | 默认配置 | 第二行的配置 | 第三行的配置 |
|:--|--:|--:|--:|
| OpenCUDA,`half`(混合精度) | 422.0 | 125.7 | 16.57 |
| OpenCUDA,`mpp`(float32) | 113.9 | 28.4 | 3.63 |
| MLX 0.29.3,float32 | 114.4 | 34.0 | 5.53 |
| MLX 0.29.3,float32,compiled | 134.7 | 36.7 | 6.20 |
| MLX 0.29.3,bfloat16,compiled | 153.0 | 45.9 | 7.66 |
| MLX 0.29.3,float16,compiled(loss 变成 NaN) | 156.7 | 46.4 | 7.68 |

对最新的 MLX,16 位下 `half` 这条路径在两个小配置上略快、最大的配置上持平:两遍里它是 MLX(bfloat16)的 1.08 到 1.11、1.15 到 1.16、0.99 到 1.01 倍。float32 时,compiled 的 MLX 是 `mpp` 的 2.7 到 2.8、2.3、2.8 倍。对旧的 MLX 0.29.3,16 位下的倍数是 2.76、2.74、2.16;换成最新版之后这个差距就没有了:MLX 自己的 bfloat16 速度在这里是 0.29.3 时的 2.2 到 2.6 倍。这两个版本之间 MLX 加了对 Neural Accelerator 的支持,多半是这个原因,但这里没有单独验证。`half` 那一行比上面几张表略低(最大的配置四遍都是 16.4 到 16.6,上面是 16.97),原因也没查明。

float32 那几行不能当成同一种算法在比。MLX 0.32.5 调 `matmul2d` 时打开了 `relaxed_precision`,OpenCUDA 没开。本机实测([`paper/bench/mlx_matmul_error.py`](paper/bench/mlx_matmul_error.py)):两个 2048 × 2048 的随机矩阵做 float32 相乘,MLX 0.32.5 的相对误差是 7.7e-4,MLX 0.29.3 和 CPU 上的 numpy 是 8.1e-7;把两个输入先舍成 half 再精确相乘是 2.9e-4。量的只是这种方阵相乘,不是训练里出现的那些形状;float32 的差距里有多少来自这一点也没量。另外 `mpp` 本来就是 OpenCUDA 两条路径里优化得少的那条:注意力用的是朴素的批量矩阵乘,后面几版的合并大多只做在 half 路径上。

这个对比有它自己的限制。两边数值上不等价:MLX 把参数整个存成 16 位;OpenCUDA 的参数、优化器状态和参数梯度仍是 float32,矩阵乘的输入舍成 half,有几块中间量只存 half;MLX 的 AdamW 默认不做偏差修正,OpenCUDA 做。MLX 这一版是写 OpenCUDA 的同一个模型写的,不是 MLX 的开发者调过的。PyTorch 的 Metal 后端没有量。脚本和每个 MLX 版本各完整跑两遍的原始结果在 [`paper/bench/`](paper/bench/);0.32.5 那张表是两遍里的第一遍(两遍相差不超过 4.4%),0.29.3 那张是第二遍(不超过 2.5%)。讲整个项目的论文草稿在 [`paper/opencuda.pdf`](paper/opencuda.pdf)(英文)。

代价和局限:

- **缓存让 `naive` 变慢。** 用 `naive` 矩阵乘训练 GPT,有缓存比没缓存慢 5% 到 9%:回收的 buffer 可能还被排队中的 kernel 用着,新的读写要排在后面,本来能重叠的 kernel 被串成一条。
- **生成不用 half。** 一次只算一条序列时 half 反而慢,见上面 `--matmul` 那一条。
- **溢出不检查。** 缩放的倍数是固定的。梯度乘上 2¹⁴ 之后超出 half 的范围就变成 inf,这里既不检查也不跳过这一步;`tiny_gpt.py` 的「loss 有限」检查要到下一步才报出来。
- **只在这个范围里量过。** 梯度缩放的误差只在 B·T 为 4,096 到 16,384 的 GPT 上量过。MNIST 和强化学习没有用 half 跑过。

#### GPT 怎么验证的

`tests/test_transformer.py`,从下往上:

- GPT 的每个 kernel 和 numpy(float64)对拍:尺寸不整除 block,block 也试不是 2 的幂的,每个输出 buffer 都带哨兵尾巴。
- 第 4 层每个新运算的输出和反向,和 MLX 对拍,参照梯度由 MLX 的 vjp(向量-雅可比积)给出。
- 整个 GPT:loss 和每一个参数的梯度,和一份独立写的、在 float64 下算的 MLX 参照实现对拍。最大误差(相对参照里最大的值)约 1e-6。key 那个 Linear 的 bias 单独检查,因为它的梯度在数学上恒为 0:给每个 key 加上同一个数,一整行打分都加上同一个量,softmax 对此不变。这是最要紧的一项测试,没装 MLX 就跳过。
- AdamW 走若干步和 numpy 对拍;过拟合一个小 batch;检查每个位置都看不到后面的位置、一个 batch 里的序列互不影响;短训练不漏显存。
- 存下权重再读回来:参数、logits、接着训练的一步都逐位相同;和模型对不上的文件会被拒绝。

混合精度在 `tests/test_half.py`,缓存分配器在 `tests/test_runtime.py`:

- half 的矩阵乘 kernel:四种转置组合、批量、不整除 64 的尺寸、K 从 1 到 5,000,和「先把输入舍入成 half 的 float64 参照」对拍,容差是 K 项 float 累加的舍入误差上界 γ_K;输出 buffer 带哨兵尾巴。
- `Linear` 的 epilogue kernel:bias、残差、ReLU、half 副本的 16 种组合,和 numpy 对拍,也和它取代的那几个分开的 kernel 逐位比;输出前后都放哨兵,连发 100 次,输出 buffer 用缓存里带旧数据的。
- 拆 K:什么时候拆(只对单个矩阵乘、K 能被 8 整除、输出不超过 48 个块时),拆出来的结果和 float64 参照比、和不拆的比。
- 融合的 `Linear` 和不融合的比:输出、half 副本、每个梯度逐位相同,包括 ReLU 的输入是 NaN、±inf 的情况;训练 GPT 每一步的 loss 两种做法逐位相同。
- 反向里合并过的 kernel(一次读 16 行的按列求和、`Linear` 反向的第一遍、不写 dy·x̂ 的 LayerNorm 反向、残差处的加法):随机 float 时和它们取代的 kernel 逐位比,小整数时和 numpy 比,行数不整除 16、256,带哨兵尾巴,连发 100 次,输出用缓存里带旧数据的 buffer;梯度缩放的那一除只落在求和的最后一轮。第 4 层的六个开关各自改变了发射的 kernel,梯度一位都不变,全开、全关训练每一步的 loss 逐位相同。
- 注意力合成一个运算之后的新 kernel(带行距的批量矩阵乘、打分并进 softmax、只写 half 的 softmax 和 LayerNorm、几次合成一次的那几个):每个都和它取代的那串旧 kernel(拆头、矩阵乘、softmax、并头、转 half)逐位比,输入夹 NaN、±inf、±0,形状含 T = 1、17、跨过 64 和 256 的边、D = 5、65,带哨兵尾巴,写进 `[B·T × C]` 的那几个只发一组时别的头的列一格都不能动;连发 100 次,输出用缓存里带旧数据的 buffer。第 4 层的五个开关各自改变了发射的 kernel、梯度一位都不变;只存 half 的那几个开关关着时,合成的注意力和一步步做的比,输出和每个梯度逐位相同,包括同一个参数用了两次、残差就是输入、某些输入不要梯度、输入另有用处、`no_grad()` 这些接法。
- 少发射几次的新 kernel(按列求和一次做完、几份一起做):和它们取代的做法(第一轮加第二轮,或者分开发射几次)逐位比,输入夹 NaN、±inf、±0,小整数时和 numpy 精确相等;段数 1、2、16、17、64、256,行数不整除 16、256,列数不整除每组列数,grid 多发一组,带哨兵尾巴,没用到的槽位一个字节都不能动;连发 100 次,输出用缓存里带旧数据的 buffer。第 3 层什么时候一次做完、什么时候退回(段数超过 256 时旧做法要三轮,必须退回)。第 4 层的两个开关各自改变了发射的 kernel、梯度一位都不变;注意力节点的各种接法(拆 K、不拆 K)开关开、关都和一步步做的比过。一次更新几个参数的 AdamW 在 `tests/test_transformer.py`:kernel 和每个参数一次的 `adamw` 逐位比(参数大小有 1 和不整除 256 的,各自步数不同);`step()` 在 11 个参数、有的步没有梯度、学习率每步变、同一个参数出现两次、两个参数共用一块 buffer 时都和每个参数一次逐位相同。
- 整个 GPT 在 half 下的 loss 和每个参数的梯度,和一份在同样位置舍入成 half 的 float64 MLX 参照对拍。这是一致性判据,不是严格的舍入误差界。
- 几块中间量只存 half(`HALF_P`、`FUSE_MLP`、`HALF_DC`、`HALF_DQKV`,会改变末几位):每个新 kernel 和「喂给旧 kernel 同样舍入成 half 的值」逐位比,和 float64 按舍入推出来的界比(矩阵乘的 γ_K 加一次舍入成 half),带哨兵尾巴、grid 多发一块,写进 `[B·T × C]` 的只发一组,连发 100 次,输出用缓存里带旧数据的 buffer。第 4 层每个开关单开时,发射的 kernel 变了,梯度只有该变的那几个变了、其余逐位相同:softmax 那个开关在各种接法下都和「同样位置把 y 舍入成 half」的一步步做的参照逐位相同;由 half 求和的 bias 梯度在各种接法下都在推出来的界里;合成一个节点的 MLP 在梯度只存 half 的开关关着时和两个分开的 `Linear` 逐位相同(接法和注意力节点那些一样),另有一个构造出 0 < y ≤ 2⁻²⁵ 的例子,掩码确实不同,别处一位不差。整个小 GPT 和 MLX 的 float64 参照比,参照在同样的位置舍入,判据还是原来的 2D + ε。
- 缓存分配器:从缓存拿出来的 buffer 先整块填满 0xFF 再交出去,MNIST、GPT(`naive` 和 half)、强化学习的结果都要和关掉缓存时逐位相同。漏写了输出的 kernel,这样就藏不住。

测试之外:

- 一次独立复核往代码里注入了 55 个错误,测试抓到 54 个;漏掉的那一个不影响任何结果。
- 分段求和、混合精度和缓存分配器加进来之后,又一次独立复核在拷贝里注入了 17 个错误,测试抓到 15 个;漏掉的两个(`column_sum` 只做两轮、梯度缩放的默认值改成 1)之后各补了测试。这次复核还发现,从缓存拿到的 buffer 立刻用主机视图写,会改到还在排队的 kernel 要读的数据;已经修了(`view()` 先同步),也加了测试。
- 在同一台机器上,同样的命令跑两次,loss 和生成的文字逐位相同(默认的 half 也是)。
- GPT 三个 kernel 文件开头的 CUDA 写法和其他文件一样经过方言垫片的检查;也和它们一样,从没被 nvcc 编译过。

#### GPT 的局限

- **一个线程管一整行。** `causal_softmax` 和 LayerNorm 的 kernel 都是一个线程管一整行;float32 路径上 `bmm` 的写法和矩阵乘基准测试的第 1 级(`naive`)一样,half 模式下 `bmm` 走 `matmul2d`。T = 64、C = 128 时够用;行长到上千时,该换成一行一个 block、在 block 内归约。
- **混合精度的边界。** 梯度缩放是固定倍数,不检查溢出;误差只在 B·T 为 4,096 到 16,384 时量过;MNIST 和强化学习没在 half 下跑过。详见[训练速度](#训练速度)。
- **缓存分配器有代价。** 用 `naive` 矩阵乘训练会慢 5% 到 9%;缓存不淘汰用不到的大小,只靠总量上限兜底。
- **生成时每次从头算。** 每生成一个字符,模型都要把最近的一段字符(最多上下文那么长)重新算一遍;没有缓存之前的 key 和 value。
- **一台机器,一份文本。** GPT 的数字全来自上面那台 M5 Max 和 `data/philosophy.txt`。
- **只存最后的权重。** 训练完存下的是收尾时的权重,不是中途最好的,所以大配置存下的权重,在验证集那一段上不如第 4,000 步左右的时候。

### 强化学习:4,096 个 CartPole 环境

一个小策略网络学着把立在小车上的杆撑住。环境、策略和训练全在 GPU 上:4,096 个 CartPole 环境并行仿真,一个 GPU 线程管一个环境,一次 rollout 中间不回主机。

```sh
python3 -I examples/cartpole.py
```

代码在 `examples/cartpole.py`(训练脚本)、`opencuda/layer4_rl.py`、`opencuda/layer3_rl.py`,以及两个 kernel 文件 `cartpole.metal`、`reinforce.metal`,物理和每个 kernel 的讲解在这两个文件的开头。

这一节会用到的几个词:

- **CartPole。** 小车上用铰链立着一根杆。每一步策略把小车往左或往右推一下(±10 N)。每走一步奖励 1;杆偏离竖直超过 12°、或者小车出了 ±2.4,这一局就结束;CartPole-v1 每局最多 500 步,Gymnasium 给它登记的奖励门槛是 475。这个问题出自 Barto、Sutton、Anderson(1983);这里的物理照 Gymnasium 的 CartPole-v1 写(它默认的欧拉积分)。
- **环境、一局、策略。** 一个环境就是一套仿真的小车和杆。一局是它从随机的初始状态出发、直到结束或走满 500 步的一次运行。策略是一个网络,看状态的 4 个数(小车位置、小车速度、杆的角度、角速度)决定往哪边推。
- **REINFORCE。** 最简单的策略梯度方法(Williams,1992):用当前的策略玩完整局,再让那些之后拿到比平均更高回报的动作更容易被选中。没有价值网络(critic),也不是 PPO。
- **回报、优势。** 一步的回报是这一步的奖励,加上折扣 γ = 0.99 乘以下一步的回报。优势是回报减去基线(这里是这一步还没结束的环境的平均回报),再除以标准差。

#### 一次更新,全在 GPU 上

默认配置:4,096 个环境,每局最多 500 步;策略网络 4 → 64 → 2,激活用 ReLU(就是 MNIST 分类器用的 `MLP` 类);AdamW,学习率 0.01,weight decay 0,也就是 Adam;γ = 0.99;60 次更新;种子 0。`examples/cartpole.py` 里的训练循环:

```python
episodes = rollout(policy, start(rng, N), T, rng.random((N, T), dtype=np.float32))
loss = reinforce_loss(policy, episodes, args.discount)
loss.backward()
opt.step()
```

1. **rollout。** 4,096 个环境都从随机的初始状态出发(4 个数各自取 ±0.05 内的均匀分布,和 CartPole-v1 一样),一起走满 500 步。已经结束的环境停着不动,奖励记 0;不自动重置,所以记录里的每一行正好是完整的一局。每一步:策略网络前向出 logits,`sample_actions` 按它们的 softmax 抽动作,`cartpole_step` 让每个环境走一步,全在 GPU 上。一次 rollout 约 3,500 次 kernel 发射,中间不回主机。
2. **损失。** 仍在 GPU 上:算折扣回报,逐步减去基线,除以标准差,再用这些优势给所选动作的交叉熵加权。
3. **反向和 AdamW**,和别的模型一样。

主机只生成随机数(初始状态,以及每个环境每一步一个均匀随机数,每次更新拷上去一次),再读回几个求和的结果:平均每局步数,以及算标准差要的两个数。

#### 强化学习的结果

种子 0,M5 Max。每次更新那一批的平均每局步数:

| 第几次更新 | 1 | 10 | 20 | 30 | 40 | 60 |
|:--|--:|--:|--:|--:|--:|--:|
| 平均每局步数 | 21.6 | 76.7 | 258.1 | 476.2 | 497.3 | 499.9 |

- **学习。** 第 30 次更新是第一次超过 475。60 次更新里,环境一共真正走了 84,585,639 步;一局结束之后的步数不算。换成种子 1、2,平均每局步数分别在第 39、36 次更新首次超过 475。同一个种子跑两次,逐位相同。
- **评估。** 训练完,用 4,096 个全新的环境,不再更新。*贪心*是每一步取 logits 大的那个动作;*采样*是和训练时一样按概率抽。

| 种子 | 贪心 | 采样 |
|:--|:--|:--|
| 0 | 平均每局 500.00 步;4,096 局里 4,096 局走满 500 步 | 平均 499.97;4,095 局走满 |
| 1 | 平均 499.95;4,093 局走满 | 平均 500.00;4,095 局走满 |
| 2 | 平均 499.95;4,084 局走满 | 4,096 局全部走满 |

- **用时。** 60 次更新约 12 秒:种子 0 跑了两次,种子 1、2 各一次,都是 12.2 秒。种子 0 到第 30 次更新用了 6.1 秒。示例的矩阵乘默认用第 6 级 `mpp`(`--matmul` 可以换);换成 `naive` 是 42.8 秒(2026-12-04 量的),打印的数字逐行相同。差在反向里的权重梯度 dW = Aᵀ·dC:它有 2,048,000 行,`naive` 是一个线程顺着加两百万项,一次更新 0.74 秒里这 5 次矩阵乘占 0.60 秒。更早的一次提速来自 `column_sum` 改成分段求和(见[训练速度](#训练速度))。
- **吞吐要小心读。** 评估时一次 rollout(2,048,000 个环境步)约 0.03 秒。这个速度主要受发射 kernel 的开销限制(每次 rollout 约 3,500 次发射),说明不了 GPU 仿真能有多快。

#### 强化学习部分加了什么

7 个 kernel,放在 2 个文件里;第 3 层、第 4 层各一个文件;这 4 个文件共 574 行。策略网络、它的反向和 AdamW 都和别的模型共用。cuBLAS、cuDNN 里没有环境、抽样、回报这些东西,所以这里多数 kernel 没有对应的 CUDA 库函数;下表写的是 PyTorch 或 Gymnasium 里做同一件事的写法,照 `layer3_rl.py`、`layer4_rl.py` 的 docstring。

| kernel(文件) | 做什么 | 对应 |
|:--|:--|:--|
| `cartpole_step`(`cartpole.metal`) | 每个环境走一步,一个线程管一个:先记下选动作时看到的状态,再加力、做一步欧拉积分、检查边界、写奖励。已经结束的环境不动,奖励 0。 | 没有对应的 CUDA 库函数。Gymnasium 里是 `env.step(action)`,一次一个环境,在 CPU 上用 float64 算;它另有 `CartPoleVectorEnv`,用 numpy 一次走一批,也在 CPU 上。 |
| `sample_actions`(`reinforce.metal`) | 按每一行 logits 的 softmax 抽一个动作(逆 CDF),用主机生成的均匀随机数。 | `torch.distributions.Categorical(logits=logits).sample()`:分布相同,但随机数来源不同,抽到的动作不会逐个相同。没有对应的 CUDA 库函数。 |
| `greedy_actions`(`reinforce.metal`) | 取 logits 最大的动作,一样大取编号小的。评估时用。 | `logits.argmax(dim=1)`,有多个最大值时同样返回第一个。cuBLAS 的 `cublasIsamax` 找的是绝对值最大的,不是一回事。 |
| `discounted_returns`(`reinforce.metal`) | G_t = r_t + γ·G_{t+1},每一局倒着加。 | 没有对应的 CUDA 库函数,PyTorch 也没有;常见写法是在 CPU 上对一局的奖励倒着循环。 |
| `center_returns`(`reinforce.metal`) | 减基线:第 t 步还没结束的环境的平均回报;一个线程管一步。 | 没有直接对应。 |
| `weighted_xent_forward`、`weighted_xent_backward`(`reinforce.metal`) | 每行的交叉熵乘一个逐行的权重(这里是优势);权重当常数,不求它的梯度。 | `F.cross_entropy(logits, labels, reduction="none") * weights * scale`。`F.cross_entropy` 自己的 `weight` 参数是按类别的权重,不是按行的,所以没有直接对应。cuDNN 没有对应的调用。 |

第 3 层另有 `dot`,对应 `cublasSdot`(逐元素乘,再求和)。第 4 层有 `weighted_cross_entropy`(一个 autograd 运算)、返回整批记录的 `rollout`,以及 `reinforce_loss`。

设计上的几点,每一条都写在对应的代码旁边:

- **环境放在 GPU 上。** PyTorch 本身没有环境。常见写法是 Gymnasium 的环境在 CPU 上一步步走,每一步把观测拷进 GPU 跑一次策略,再把动作拷回来。这里环境也在 GPU 上。NVIDIA 的 Isaac Gym(Makoviychuk 等,2021)讲的是同一个思路:物理仿真和策略训练都在 GPU 上,数据不经过 CPU。
- **整批、逐步的基线。** PyTorch 常见的写法(pytorch/examples 里的 `reinforce.py`)是一局一局来:回报在 CPU 上倒着算,减均值、除以标准差,`loss = (-log_prob * returns).sum()`。这里一批 4,096 局都在 GPU 上,每一步减去各自那一步的平均。
- **`center_returns` 为什么先减这一列的最大值。** 直接把 4,096 个约 100 的回报加起来,float32 的舍入误差有 1e-3 量级。所有局都走满 500 步时,优势本该全是精确的 0,却会剩下这个误差;再除以同样由误差构成的标准差,就成了 O(1) 的推力。先减去这一列的最大值,回报相同的格子差正好是 0。
- **记录按环境排。** 观测、动作、奖励和随机数都是 `[n, steps]` 的表,第 i 个环境第 t 步在 i·steps + t。奖励兼当「这一步算数」的掩码,这只因为 CartPole 每走一步正好奖励 1 才成立。

#### 强化学习怎么验证的

- **物理。** 2026-12-03 对着 Gymnasium 的 CartPole-v1 源码(main 分支)逐项核对过:常数、公式、欧拉积分的顺序、结束条件、奖励、初始分布、500 步上限都一致。没有和 Gymnasium 的输出对拍,因为测试机上没装 Gymnasium。
- **kernel。** 每个 kernel 和 float64 的 numpy 参照对拍;环境是逐步对拍:每一步把 GPU 上一步之前的状态喂给参照。
- **整个一次更新。** 一次完整更新的 loss 和梯度,和一份独立的参照对拍:参照用 numpy 走环境、用 MLX 求梯度。梯度的最大相对误差约 5e-7。
- **故意注入错误。** 两轮,先 12 个、再 24 个。除了一个只在状态正好落在边界上时才有差别的,都被测试抓到了。
- **可复现。** 同一个种子跑两次,逐位相同。
- `tests/test_rl.py` 还检查了策略能学会、训练不漏显存、所有局都走满的一批梯度正好是 0,以及 `cartpole.metal` 开头的 CUDA 写法两条结束线都能走到。和其他 kernel 文件一样,这些 CUDA 写法从没被 nvcc 编译过。

强化学习部分的局限见[诚实的局限](#诚实的局限)。

### 用 CUDA C++ 写 kernel:方言垫片

`opencuda/layer1_cuda_dialect.py` 把一小块 CUDA C++ 子集翻成 MSL,再由运行时编译:只要不出这个子集,kernel 就可以用 CUDA 写,在 Apple GPU 上跑。这一节讲 CUDA kernel 和 MSL kernel 之间真正要改的字有多少,以及垫片为什么宁可拒绝某些写法,也不悄悄翻。

```sh
python3 examples/cuda_dialect.py
```

示例翻译两个 `__global__` kernel 和一个 `__device__` 函数,逐行对照打印出来,24 行里改了 6 行。下面是输出开头的节选,去掉了最前面两行(讲开头那三行的中文说明),也去掉了第一个 kernel 之后的部分。`+` 是翻出来的 MSL,`-` 是被替换掉的 CUDA:

```text
  + #include <metal_stdlib>
  + using metal::exp; using metal::log; using metal::sqrt; using metal::fabs; using metal::fmax; using metal::fmin; using metal::sin; using metal::cos; using metal::threadgroup_barrier; using metal::mem_flags;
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
- 一串 `using`,只引入译文自己要用的名字:下面的规则会写出的八个数学函数和屏障。这里故意不写 `using namespace metal`。写了的话,MSL 标准库里 CUDA 没有的函数(`sign`、`clamp`……)会和用户写的同名 `__device__` 函数一起参加重载决议,参数类型更贴近的那个胜出,代码的意思就悄悄变了。
- `#line 1`,让 Metal 编译器报错时用 CUDA 源码的行号。

kernel 本身,函数体一个字没改。`threadIdx`、`blockIdx`、`blockDim` 变成同名的 `uint3` 参数,所以 `threadIdx.x` 照样能用。示例接着拿翻出来的 `saxpy` 和 `saxpy.metal` 里手写的 MSL `saxpy` 跑同样的输入,两边的结果逐位相同。

**翻译什么。** 规则列在 `layer1_cuda_dialect.py` 开头,每条都对应 `opencuda/layer1_kernels/README.md` 里 CUDA ↔ MSL 对照表的一行:

- `__global__` → `kernel`。指针参数补 `device` 和 `[[buffer(i)]]` 槽位,标量参数变成 `constant` 引用。
- `threadIdx`、`blockIdx`、`blockDim`、`gridDim` 变成带属性的 `uint3` 参数,用到哪个才加哪个。
- `__shared__` → `threadgroup`,只许写在 `__global__` 函数体里。`__syncthreads()` → `threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)`,即严格的等价写法。
- `__device__` 函数变成普通函数。它不能直接用 `threadIdx` 这四个:MSL 里它们只是 kernel 的参数,要由 kernel 传进去。
- 指向 `float`、`int`、`unsigned` 的指针,不管出现在哪里(参数、局部变量、强制转换、`#define`),一律补 `device`;指向它们的引用补 `thread`。也就是说,这些指针都当成指向全局内存:指向 `__shared__` 数组或局部数组的指针、绑在全局内存上的引用,Metal 编译时报类型错。别的类型的指针,当参数时垫片拒绝,写在别处时原样不动,Metal 会报它缺地址空间(explicit address space)。
- `expf`、`logf`、`sqrtf`、`fabsf`、`fmaxf`、`fminf`、`sinf`、`cosf` 去掉 `f`。能用的数学函数只有这八个:因为没写 `using namespace metal`,别的(`powf`、`floor`、`isnan`、`abs`……)Metal 都报 undeclared identifier。参数是整数时,MSL 的 float 和 half 两个版本匹配得一样好,Metal 报 ambiguous,要先转成 `float`。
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
- 宏或函数拿译文自己要用的名字当名字:八个数学函数名(`exp`、`log`……)、`threadgroup_barrier`、`uint3`、`buffer`,以及四个属性名(`thread_position_in_threadgroup` 等)。比如 `#define log(msg)` 会把 `logf` 译成的 `log` 也换掉。

还拒绝:

- Metal 会报错、但报得让人摸不着头脑的:`warpSize`;拿 MSL 的关键字当名字(`device`、`thread`、`half`、`vertex`……)。
- 子集以外的写法:`double`、`printf`、字符串、模板、类、`using` 这类 C++ 写法;`extern`(动态共享内存);`#define` 以外的预处理指令(如 `#include <mma.h>`);子集以外的双下划线关键字(`__constant__`、`__restrict__`、`__shfl_sync`……);主机端代码(`<<<>>>` 发射是第 2 层 `Kernel.launch` 的事)。

两张单子上都没有的写法(原子操作、texture……)原样交给 Metal 编译器,编不过就报 `CompileError`。

**一个已知的缺口:给标量参数赋值。** CUDA 里标量参数是按值传进来的一份拷贝,kernel 可以改它(`a *= 2.0f`、`n--`)。垫片把标量参数翻成了 `constant` 引用(`layer1_cuda_dialect.py` 开头的规则 3),所以这种赋值会被 Metal 编译器报 const 错误。报错的行号是 CUDA 源码里对的那一行,但它是 Metal 报的 `CompileError`,不是上面那些由垫片给出的拒绝。给指针参数重新赋值(`x += offset`)没问题。

```python
translate("__global__ void scale(float* y)\n{\n    y[threadIdx.x] *= 0.1;\n}")
```

```text
第 3 行:小数常量 0.1 在 CUDA 里是 double,按 fp64 算;MSL 没有 double,会悄悄当成 float。请写成 0.1f
    y[threadIdx.x] *= 0.1;
```

**为什么宁可拒绝,也不猜。** 编得过、意思却变了的翻译,算出来的数看着像那么回事,没人会发现。点名哪一行的拒绝,只花你一分钟。所以垫片拒绝那些它知道 Metal 会换个意思照收的写法,其余的交给 Metal 编译器。即使翻译编过了,也不保证和 nvcc 编出来的结果逐位相同:垫片的 docstring 列了几项「已知不保证」(浮点上的差异、C++ 未定义的行为、`long` 的大小、用户给 CUDA 数学函数名加的重载)。

**验证了什么,没验证什么。** 每个 kernel 文件开头的注释里都有等价的 CUDA 写法。`tests/test_cuda_dialect.py` 把这些片段抽出来(16 个文件里的 31 个 kernel),翻译、编译、在 GPU 上跑,和同名的手写 MSL kernel 喂同样的输入,逐位比较全部 buffer:

- 用了几组不整除 block 大小的尺寸,一维的 kernel 另用 96 个线程的 block 再跑一遍;
- 每个片段里 `<<<grid, block>>>` 那一行另有检查;
- 四个文件故意跳过:`matmul_simdgroup.metal`(它的 CUDA 写法是 half 输入的 `wmma` 示意,和 float 的 kernel 本来就不等价)、`matmul_mpp.metal`(cuBLASDx 的示意,不是完整的 kernel)、`adamw_multi.metal`(收一个按值传的结构体和 7 组指针,不在方言子集里;它和 `adamw.metal` 逐位相同由 `test_transformer.py` 钉住)和 `half.metal`(`matmul2d` 没有 CUDA kernel 的写法,主机端的对应物 `cublasGemmStridedBatchedEx` 和 `Linear` 的 epilogue 对应的 `cublasLtMatmul` 写在 `layer3_half.matmul`、`layer3_half.linear` 的 docstring 里)。

这些 CUDA 写法**从没被 nvcc 编译过**,也没在 NVIDIA GPU 上跑过。测试只说明 CUDA 写法和 MSL 写法都经 Metal 编译器编译时算的是同一件事,仅此而已。`compile_cuda()` 在 CUDA 那边的对应物是 NVRTC(NVIDIA 在运行时编译 CUDA 源码的库);这里用的编译器是 Metal 的。

### 画 Mandelbrot 集

```sh
python3 -B examples/mandelbrot.py
```

`examples/mandelbrot.py` 用 CUDA 写法写 kernel、经方言垫片翻译后画 Mandelbrot 集,把两张 PNG 写进 `examples/out/`。两张都是 1920×1280,每张的 GPU 时间约 1 毫秒。画之前先在一张 252×168 的小图上和 numpy 写的参照对拍:42,336 个像素里有 195 个迭代次数不同,都在集合边缘;那里的迭代是混沌的,最后一位上的差别也能改变一个点逃逸的时刻。另一个把每个乘法单独成句的 kernel 和 numpy 逐位相同。所以差别很可能来自编译器把同一句里的一次乘和一次加融合成了一次 FMA。这是推断,编译器没有报告过。

### 造词模型

```sh
python3 -B examples/words.py
```

`examples/words.py` 用 macOS 自带的词表 `/usr/share/dict/words` 训练一个小 MLP,看前 3 个字母猜下一个,再一个字母一个字母地造出 30 个词。它的验证 loss 是 2.0519,和看同样 3 个字母的计数表的 2.0520 打平:网络没有赢过计数。

## 性能:矩阵乘的八种写法

同一个矩阵乘写成八种,在 M5 Max 上 N = 2048 时从 1,107 GFLOP/s(第 1 级)涨到 32,581(第 7 级)。每一级只比上一级多一个想法;最后一小节写 CUDA 圈的哪些经验在 Apple GPU 上管用、哪些不管用。

**GFLOP/s** 是每秒十亿次浮点运算。两个 N×N 矩阵相乘要做 N³ 次乘加,一次乘加算两次运算,所以 GFLOP/s = 2·N³ ÷ 时间。第 0 到 4 级照 siboehm 的 [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM) 的顺序(他的 kernel 1 到 5);第 5 到 7 级用的是 Apple 自己的矩阵函数和矩阵库,他的文章里没有。每一级的讲解和等价的 CUDA 写法在各自的 `opencuda/layer1_kernels/matmul_*.metal` 开头,各级登记在 `opencuda/layer3_blas.py` 的 `MATMUL_BACKENDS` 里。MNIST、造词模型和强化学习训练用第 1 级;GPT 示例训练默认用混合精度,它的 `half.metal` 和第 7 级是同一个 `matmul2d`,多了转置标志和批量(见[训练速度](#训练速度))。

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
- **参照点。** MLX 和 numpy 是用同样方法计时的别的软件,不算阶梯的一级。MLX 一批里的 20 次互不依赖,在 GPU 上可能重叠;阶梯的 20 次都写同一个 C,一个接一个跑。所以别把这张图读成「mpp 比 MLX 快」:换成每次调完就等的计时,顺序就反过来,mpp 是 10,953,MLX 是 10,602。以上都是 MLX 0.29.3。同样每次调完就等,MLX 0.32.5 的 float32 是 28,019(开着 `relaxed_precision`,误差更大,见[训练速度](#训练速度)一节),bfloat16 是 36,050。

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

- **`--quick`** 跑 256 到 1024,几秒钟,结果写进 `bench/results/matmul_ladder_quick.json`,替换仓库里的那一份;阶梯图不用这个文件。不加 `--quick` 就跑 256 到 4096,约 40 秒,结果写进 `bench/results/matmul_ladder.json`。这个文件是阶梯图的两个数据源之一,想保留仓库里的数据就加 `--out`。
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

## 诚实的局限

引用本仓库的任何数字之前,先看这一节。

- **Neural Accelerator 只是推断,从没观测到。** 说 `mpp_half` 用上了 M5 的 Neural Accelerator,依据只有它的吞吐和一个不在仓库里的 half FMA 微基准的对比。GPT 训练默认用的 `half.metal` 是同一个 `matmul2d`,同样只是推断。测试机上的 `MTLDevice.counterSets` 只有时间戳,系统也没有接口报告加速器有没有被用上。把它当成一个有一次测量支撑的猜测。
- **GPT 的训练速度表是单独量的。** [训练速度](#训练速度)里每秒多少步那张表用随机数据,量的脚本不在仓库里;和 nanoGPT 的对比用的是它 README 里的说法,两边的数据、词表和结构都不同。
- **`matmul2d` 会静默算错。** [aditvenk/mpp-bad-examples](https://github.com/aditvenk/mpp-bad-examples) 报告:tile(一组线程交给 `matmul2d` 算的那一块 C)有一边到 256 或 512 时,某些 SIMD-group 个数下结果全错甚至是 NaN,不报任何错。在测试机(M5 Max)上照它的写法复现过。本仓库只用 64×64 的 tile 配 4 个 SIMD-group,落在报告认为正确的范围里(两边都不超过 128),复核时反复跑了五千多次没出过错。不过报告没测过本仓库这种调用写法。
- **全部数字只来自一台机器。** M5 Max,macOS 27.2.1,Python 3.9.13,numpy 2.0.2,pyobjc-core 11.1,MLX 0.29.3;唯一的例外是和 MLX 0.32.5 的对比,那是在 Python 3.14.6、numpy 2.5.5、pyobjc-core 11.1 下跑的。别的芯片和系统没测过。GPU 频率随温度和负载变,Metal 不让应用锁频。
- **小尺寸测的是开销。** N = 256 时 Python 提交一次比 GPU 算一次还久,数字以提交开销为主,说明不了 kernel 的快慢。
- **CUDA 一侧没在 NVIDIA 硬件上跑过。** 本仓库里的 CUDA 写法都没被 nvcc 编译过,也没在 NVIDIA GPU 上跑过。`wmma` 和 cuBLASDx 的示意根本没编译过。
- **强化学习:一个环境,一种算法。** 只有 CartPole 和 REINFORCE:没有别的环境,没有 critic,没有 PPO。
- **强化学习:物理是 float32。** Gymnasium 用 float64 算 CartPole,这里是 float32,所以轨迹会慢慢和 Gymnasium 的分开。这对统计结果有多大影响没量过;而且物理只对着 Gymnasium 的源码核对过,没和它的输出对拍。
- **强化学习:显存和速度。** 损失对全部 4,096 × 500 行做前向,包括一局结束之后的那些步,约占 1.6 GB 显存。`column_sum` 改成分段求和之前,反向是瓶颈,约占每次更新的八成;之后没有重新拆分。kernel 用 32 位整数做下标,所以 4 × 环境数 × 步数要小于 2³²,代码里没有检查。
- **强化学习:梯度为 0 时权重也会动。** 一批里所有局都走满 500 步时,梯度正好是 0,但 AdamW 仍会按动量走一小步,PyTorch 的 Adam 也是这样。
- **强化学习:rollout 的速度受发射开销限制。** 约 0.03 秒走 2,048,000 个环境步,瓶颈是每次 rollout 约 3,500 次 kernel 发射,不能当成 GPU 仿真能力的量度。

## 仓库结构

| 路径 | 是什么 |
|:--|:--|
| `opencuda/layer1_kernels/*.metal` | 第 1 层:20 个 kernel 文件(`attention.metal`、`layernorm.metal`、`adamw.metal`、`adamw_multi.metal` 给 GPT;`cartpole.metal`、`reinforce.metal` 给强化学习;`half.metal` 给混合精度)。每个文件开头写了想法、等价的 CUDA 写法和坑。 |
| `opencuda/layer1_kernels/README.md` | 对照表:CUDA 的内置变量、地址空间、屏障和 MSL 里的名字并排,带出处 |
| `opencuda/layer1_cuda_dialect.py` | 第 1 层:CUDA 方言垫片 |
| `opencuda/layer2_runtime.py` | 第 2 层:运行时,含缓存分配器和 `empty_cache` |
| `opencuda/layer3_blas.py` | 第 3 层:库,含 `MATMUL_BACKENDS` |
| `opencuda/layer3_transformer.py`、`opencuda/layer3_rl.py` | 第 3 层:GPT 和强化学习两部分的库函数 |
| `opencuda/layer3_half.py` | 第 3 层:混合精度的库函数,float32 转 half、half 输入的一批矩阵乘(可以沿 K 拆开)、融合的 `Linear`,以及反向里合并过的几遍(按列求和、`Linear` 反向的第一遍、LayerNorm 的反向) |
| `opencuda/layer4_autograd.py`、`opencuda/layer4_nn.py` | 第 4 层:`Tensor` 和 autograd;`Linear`、`MLP`、`SGD` |
| `opencuda/layer4_transformer.py` | 第 4 层:GPT 的运算,以及 `LayerNorm`、`Block`、`GPT`、`AdamW` |
| `opencuda/layer4_rl.py` | 第 4 层:`weighted_cross_entropy`、`rollout`、`reinforce_loss` |
| `opencuda/layer4_half.py` | 第 4 层:矩阵乘后端的开关 `set_matmul`,混合精度的 `matmul`、`bmm`、融合的 `Linear` 和梯度缩放 |
| `opencuda/_metal.py` | 管道代码:经 pyobjc-core 够到 Metal API |
| `examples/` | `saxpy.py`、`mnist_mlp.py`、`tiny_gpt.py` 和 `prepare_philosophy.py`、`cartpole.py`、`cuda_dialect.py`、`mandelbrot.py`、`words.py` |
| `examples/out/` | 示例写出的图片(不进 git) |
| `bench/matmul_ladder.py` | 矩阵乘基准测试 |
| `bench/results/` | 基准测试的原始输出;两次完整运行是阶梯图的数据源 |
| `assets/` | README 的图;由 `assets/build/gen.py` 生成 |
| `tests/` | pytest 测试 |
| `data/` | 你放 MNIST 和 GPT 文本的地方(不进 git) |

## 测试

每个 kernel 都和 numpy 对拍(喂同样的输入,比较两边的结果),每一层另有自己的测试。

```sh
python3 -m pytest tests -q
MTL_DEBUG_LAYER=1 python3 -m pytest tests -q
```

在测试机上,两条都报告 2029 passed。第二条打开 Metal 的 API 校验层,便宜地再查一遍运行时对 Metal 的用法。

- **`test_kernels.py`** 每个 kernel 和 numpy 对拍,包括元素数不整除 block 的尺寸,以及 block 不是 2 的幂的情况。输出 buffer 后面带一段哨兵尾巴,kernel 越界写了就能抓到。
- **`test_runtime.py`** 测错误路径、异步语义和内存。内存测试同时看 GPU 内存和还活着的 buffer 个数。还测缓存分配器:用完的 buffer 会被复用,`free()`、给出过视图的、太大的不进缓存,回收的 buffer 要等排队中的 kernel,往缓存里「下毒」之后各个模型的结果逐位不变。还测按值传结构体的发射参数。
- **`test_blas.py`** 测第 3 层的接口,包括 `column_sum` 要分好几轮才加完的行数。
- **`test_matmul_ladder.py`** 每一级和 numpy(float64)对拍。
- **`test_autograd.py`** 梯度和一份 numpy 手写的版本对拍,装了 MLX 的话再和 MLX 对拍;还测计算图的生命周期、内存,以及一次简短的训练。
- **`test_cuda_dialect.py`** 测垫片:每条翻译规则、文件开头的 CUDA 写法在 GPU 上跑、每一种拒绝。
- **`test_transformer.py`** 测 GPT:kernel 和 numpy 对拍,各个运算和整个模型和 MLX 对拍,AdamW 和 numpy 对拍、一次更新几个参数的 AdamW 和每个参数一次的逐位比,还有因果性和内存(见 [GPT 怎么验证的](#gpt-怎么验证的))。
- **`test_half.py`** 测混合精度:half 的矩阵乘 kernel 和 `Linear` 的 epilogue kernel 和 numpy 对拍,第 3 层的接口、拆 K 和线程数,第 4 层的开关、什么时候拆 K、融合的 `Linear` 和不融合的比、half 副本只转一次、梯度缩放、反向里合并过的 kernel 和六个开关、合成一个运算的注意力和它的五个开关、少发射几次的 kernel 和它们的两个开关,整个小 GPT 和 MLX 对拍,以及训练可复现、不漏显存(见 [GPT 怎么验证的](#gpt-怎么验证的))。
- **`test_rl.py`** 测强化学习:每个 kernel 和 numpy 对拍、环境逐步对拍、带权交叉熵和 MLX 对拍、整个一次更新和独立参照对拍,还有能学会、可复现、内存,以及所有局都走满时梯度为 0(见[强化学习怎么验证的](#强化学习怎么验证的))。

## 重新生成图

四张 SVG 和 `ladder_summary.json` 都是生成的,不是手画的:

```sh
python3 assets/build/gen.py
```

只用标准库。它读 `bench/results/` 里的两次完整运行,写出 `assets/hero-{dark,light}.svg`、`assets/ladder-{dark,light}.svg` 和 `assets/build/ladder_summary.json`;再跑一遍,文件逐字节相同。图里的文字不分 README 的语言,都是英文;项目名和横幅上的文字是脚本开头的几个常量。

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
- **NVIDIA** 的 [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)、[cuBLASDx 文档](https://docs.nvidia.com/cuda/cublasdx/),以及 cuBLAS 和 cuDNN 的文档,对照里 CUDA 那一侧的出处。
- **[nanoGPT](https://github.com/karpathy/nanoGPT)** 和 GPT-2,GPT 照它们的结构;以及 PyTorch 的文档,对照里 PyTorch 那一侧的出处。
- **MIT 的 [Internet Classics Archive](https://classics.mit.edu/)**,GPT 文本的来源。
- **[Gymnasium](https://github.com/Farama-Foundation/Gymnasium)**,物理对着它的 CartPole-v1 源码核对过;**Barto、Sutton、Anderson(1983)**,CartPole 问题的出处;**Williams(1992)**,REINFORCE 的出处;**Makoviychuk 等(2021)** 的 [Isaac Gym](https://arxiv.org/abs/2108.10470),仿真和训练都放在 GPU 上的思路。
- **[CuMetal](https://github.com/Lulzx/cuda-metal)** 和 **[mvcc](https://github.com/doximity/mvcc)**,想真的在 Mac 上跑 CUDA 代码时用它们。

## 这是谁写的

这个项目是 Claude Mythos 5.2 写的。代码、测试和这份 README 都出自 Anthropic 的 Claude Mythos 5.2(在 Claude Code 里工作):它规划、验收,大部分实现和独立复核交给了 Claude Opus 5.5 子 agent。方向由 [@Justaboringname](https://github.com/Justaboringname) 定。一轮一轮是怎么做出来的,见 [HOW_IT_WAS_BUILT.md](HOW_IT_WAS_BUILT.md)(英文)。

## 许可证

[MIT](LICENSE)
