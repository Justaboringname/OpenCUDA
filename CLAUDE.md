# Open CUDA — CLAUDE.md

_Last updated: 2026-12-03_

项目名是 **Open CUDA**（2026-12-03 用户定的）。Python 包名 `opencuda`，本地目录仍是 `~/Projects/shuqie`（`shuqie`「竖切」是早先的工作名）。CUDA 是 NVIDIA 商标，而且本项目不是兼容层：README「这是什么，不是什么」里的「不是什么」「名字」「商标」三条要一直留着，别写出「开源版 CUDA」「能跑 CUDA 程序」这类意思。

## 这是什么

教学项目：用约 2,500 行，在 Apple GPU（Metal）上把 CUDA 技术栈的四层各做一个极小版，从上到下连通，端到端训练一个小模型。

不是「让 CUDA 程序在 Mac 上跑」的兼容层，那件事 CuMetal 和 mvcc 已经做了。本项目的看点是两样：「CUDA 四层 ↔ Metal」逐层对照的讲法，以及 M5 上矩阵乘的性能阶梯图。

## 四层与目录

| 层 | CUDA 里的对应物 | 本仓库 |
|---|---|---|
| 1 kernel | CUDA C++ 的 `__global__` 函数 | `opencuda/layer1_kernels/*.metal`，以及把受限 CUDA 写法翻成 MSL 的垫片 `opencuda/layer1_cuda_dialect.py` |
| 2 运行时 | libcudart：`cudaMalloc`、`cudaMemcpy`、`<<<grid, block>>>`、`cudaDeviceSynchronize` | `opencuda/layer2_runtime.py` |
| 3 库 | cuBLAS、cuDNN | `opencuda/layer3_blas.py` |
| 4 框架 | PyTorch | `opencuda/layer4_autograd.py`、`opencuda/layer4_nn.py` |

`opencuda/_metal.py` 是「Python 怎么够到 Metal」的管道代码，不属于四层，其他文件不直接碰 Objective-C。

## 硬规矩

- 上层只调下一层：4 → 3 → 2 → 1。计算路径里不许出现 MLX、MPS、Accelerate、PyTorch，也不许用 numpy 做运算。numpy 只用来在主机端装数据和当测试参照；MLX 只允许出现在 `tests/` 里当对拍参照，以及在 `bench/` 里当性能参照线。
- 第 2 层直接调 Metal API，不用 `mx.fast.metal_kernel`，否则这层等于没做。
- 每个 kernel 文件顶部用注释放等价的 CUDA 写法；第 2 层每个公开函数的 docstring 写明它对应哪个 CUDA 调用。对照写错了算 bug。
- 代码是给人读的：四层加起来约 2,500 行的预算（不含测试），宁可少功能。2026-12-03 时 `opencuda/` 下 .py 加 .metal 共 2,419 行，剩下的余量很小，加东西前先想能删什么。Python 3.9 兼容。
- Apple GPU 没有 fp64，全程 float32；遇到 float64 输入要报清楚的错。
- 每个 kernel 都要有和 numpy 的对拍测试，包含元素数不整除 block 大小的形状，以及 block 不是 2 的幂的情况。（`simdgroup`、`mpp`、`mpp_half` 三个矩阵乘 kernel 例外：它们必须正好 128 个线程，见「矩阵乘阶梯的已知约束」。）

## 第 2 层的已知约束（改设计前先看）

- 每次 launch 用一个 command buffer，一个 queue 最多 64 个未完成，launch 很密时 `commandBuffer()` 会阻塞。
- 「后一个 kernel 读到前一个写完的结果」靠 hazard tracking：buffer 必须直接从 device 建（默认 tracked），`setBuffer` 的 offset 恒为 0。所以一个 Tensor 独占一块 buffer，不切子块；改用 heap 或 untracked 资源会让顺序保证消失。
- `Launch.elapsed_ms()` 测的是单个 command buffer，含额外开销，独立的 launch 还可能重叠。画性能阶梯要多次迭代取平均。
- 编译选项是 safe 加精确版数学函数（向 nvcc 默认看齐）。MLX 0.29.3 也关了 fast math（预编译 kernel 用 `-fno-fast-math`，运行时编译用 `setFastMathEnabled(false)`），只有 softmax 等少数 kernel 显式调用 `fast::exp`；MPS 是闭源预编译库，用什么浮点选项查不到。
- `compile()` 和 `load_module()` 有 `language_version` 参数，不传时本机按 MSL 2.3 编。
- dtype 白名单是 float32 / int32 / uint32 / uint8 / float16。float16 只给 `mpp_half` 当临时数据用，第 4 层的 `from_numpy` 不收。
- `Launch.gpu_times()` 返回 GPU 上的开始、结束时刻，`elapsed_ms()` 是两者之差。CUDA 的 event 只能两两求差，没有直接对应。
- `relu(NaN) = 0`（和 CUDA 的 `fmaxf` 一致，和 `torch.relu` 不同），训练时 NaN 会被藏起来。kernel 里用 `fmax` 不用 `max`：MSL 规范只对 `fmax` 写明 NaN 的行为。
- `_metal.py` 里手工登记的 `already_retained` 只针对本机的 pyobjc-core 11.1；升级 PyObjC 后先跑 `test_malloc_free_does_not_leak`。

## 第 3、4 层的已知约束（改设计前先看）

- 第 4 层运算只收 float32（`_floats` 把关）；标签在 GPU 上必须是 uint32，kernel 按 `uint` 读。
- `Linear` 的权重按 `[in, out]` 存，和 PyTorch 的 `[out, in]` 相反，前向直接 `x @ W`。
- 和 PyTorch 语义不同的地方：backward 替换 `.grad` 而不累加；`SGD.step()` 用完把 `.grad` 设成 None，没有 `zero_grad()`；backward 走完图就拆掉，不支持第二次 backward。改回 PyTorch 语义要另外处理「图外参数留着旧梯度」的问题。
- 原地更新没有版本检查：建图之后、backward 之前调用 `step()`，梯度会按改过的参数算，不报错。
- 遍历计算图不许用递归（几百层就撞递归上限），也不许写成 `backward()` 里的嵌套函数（闭包引用自己，形成引用环）。
- Tensor 不显式 free，靠引用计数。反向闭包只捕获输入，不捕获自己的输出。
- SGD 原地更新靠 tracked 资源的「先读完再写」；换成 heap 或 untracked 资源会静默算错。
- 第 4 层只经第 3 层的 `upload` / `download` 搬数据，不直接 import 第 2 层。`from_numpy`、`numpy()`、`item()` 都是同步点。
- label 越界时，前向的 loss 和反向那一行的梯度都是 NaN。
- MNIST 示例用了 PyTorch 官方示例的 `Normalize((0.1307,), (0.3081,))`。只做 `/255` 时 1 个 epoch 是 92.86%，加了是 96.12%；这一步是看到 92.86% 之后才加的。
- 测试的规矩：kernel 测试的输出 buffer 带哨兵尾巴（`out_with_tail`），否则漏了越界检查测不出来；内存测试同时看显存和 `DeviceBuffer` 对象数；GPU 和主机参照只逐步比前几十步，之后会在 relu 通断处分叉，改比最终准确率；「64 个在途」测试不断言恰好等于 64。

## 矩阵乘阶梯的已知约束（改设计前先看）

- 八级：第 0 级 `uncoalesced`（反例）→ 1 `naive` → 2 `smem` → 3 `reg1d` → 4 `reg2d` → 5 `simdgroup` → 6 `mpp` → 7 `mpp_half`。登记在第 3 层的 `MATMUL_BACKENDS`，每个后端返回这次矩阵乘发出的全部 `Launch` 的列表。训练默认仍用 `naive`。
- `_tiled_backend` 传的 block 必须和 .metal 里的常量一致；不一致不报错，只会漏算，靠对拍发现。
- `simdgroup`、`mpp`、`mpp_half` 的 kernel 必须每个 threadgroup 正好 128 个线程（4 个 SIMD-group）。少发线程不报错，静默算错。由第 3 层保证，有测试钉住。
- `matmul_mpp.metal` 必须按 MSL 4.0 编（`rt.LANGUAGE_VERSION_4_0`）。
- `matmul2d` 的限制：tile 两边都不超过 128（更大的 tile 有静默算错的报告，本机复现过，但不是每次都出现）；描述符的 m、n 都是 8 的倍数且至少一个是 16 的倍数；张量元素类型不能带 const。GPU 校验不覆盖 `matmul2d` 的写入，越界只能靠哨兵尾巴测。
- `mpp_half` 的两块临时 half buffer 跨调用复用，正确性靠 tracked 资源「先读完再写」，`test_mpp_half_back_to_back` 钉住。
- Neural Accelerator 只能间接推断：half 输入的 `matmul2d` 吞吐约是 half FMA 微基准的 2 倍，float 输入看不出加速，`MTLDevice.counterSets` 里没有可用的计数器。任何文档都不许写成已证实。直接证据在 Instruments 里：计数器叫 Neural Accelerator Utilization（内部名 MXU Utilization，定义在 Instruments 的 `GPUPlugin.xrplugin/Contents/Resources/GPUCounterGraph.plist`）。2026-12-03 用 `xctrace record --instrument 'Metal GPU Counters'` 无头录过半精度那级：默认的 Performance Limiters 组只录到 RT Unit Active 一个计数器，命令行没有选计数器组的选项（`--show-recording-options` 是空的），Metal System Trace 模板的计数器组是空的。要坐实得在 Instruments 图形界面里选含 Neural Accelerator 的计数器组再录，还没做。
- 每线程的累加器到 48 个以上（比如每线程算 8×8），吞吐掉到 4×4 的六分之一到四分之一，原因没查明。
- 计时：主指标是每次矩阵乘各 launch 的 GPU 时间区间的并集，连续提交、各次写同一块 C。N=256 以提交开销为主，数字不可信。定数字前全量 bench 至少跑两遍，并看 GPU 利用率（`ioreg -r -d 1 -c AGXAccelerator`）。
- 2026-12-03 的最终数字（M5 Max，N=2048，GFLOP/s，两遍相差 3% 以内）有两套口径，别混用：
  - 图和 README 用「连续提交 20 次再一起等」的墙钟，对所有条都成立：uncoalesced 657，naive 1,107，smem 2,504，reg1d 3,923，reg2d 6,168，simdgroup 8,112，mpp 12,306，mpp_half 32,581（含 float→half 转换）；MLX 11,884，numpy（CPU）2,489。
  - bench 的主指标是 GPU 时间，只有本项目的八级有：658 / 1,109 / 2,509 / 3,948 / 6,194 / 8,154 / 12,395 / 33,477。
  - 原始数据在 `bench/results/`，合并后的数在 `assets/build/ladder_summary.json`。
- 图由 `assets/build/gen.py` 生成（照用户其他公开仓库的样式，只用 clay `#d97757` 和 sage `#788c5d`），别手改 SVG。这两个色在色盲模拟下区分度不够，所以图上不能单靠颜色区分，分段标题和每行的名字要留着。
- 查 shader 越界用 `MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1`；不加后者违例不会报出来，`MTL_DEBUG_LAYER` 不查这个。
- 查游戏进程用 `pgrep -x`；`-f` 会匹配到别的会话的命令行。
- 本机的 matplotlib 是坏的（和 numpy 2 不兼容），画图用纯 Python 写 SVG，别装别修。

## CUDA 方言垫片的已知约束（改设计前先看）

- `layer1_cuda_dialect.translate()` 把一个写成文档的受限 CUDA C++ 子集翻成 MSL，第 2 层的 `compile_cuda()` 调它（上层调下层，允许）。它不是兼容层。承诺是：超出子集就报清楚的错，绝不悄悄翻出意思不同的代码。
- 检查是对去掉注释后的文字逐词扫描。任何能在扫描之后把字拼起来的机制都必须拒绝：`#`、`##`、二合字母、`#define` 以外的行尾续行、注释里行尾的反斜杠、三连符。加新规则前先想有没有新的拼接途径。
- 译文开头不许改回 `using namespace metal`：MSL 的同名函数会抢走用户函数的重载（复核时实测过 `sign`、`clamp`）。新增改名规则加进 `_MATH`；译文里垫片新写出的名字都要加进 `_RESERVED`。
- 内置变量 `threadIdx`、`blockIdx`、`blockDim`、`gridDim` 翻成同名的 `uint3` kernel 参数，只声明用到的。`blockDim` 对应 `threads_per_threadgroup`，前提是第 2 层只用 `dispatchThreadgroups`。指针一律当成 device 指针。
- 两边确实不同、所以拒绝的例子：不带 f 的小数常量（CUDA 是 double）、`max` / `min`（NaN 行为）、`sizeof(uint3)`（MSL 是 16 字节，CUDA 是 12）、`assert`（Metal 上是空操作）、三连符（本机 Metal 编译器会替换，CUDA 不支持）。
- 「已知不保证」写在垫片的 docstring 里：数学函数精度和非规格化数、C++ 未定义行为、`long` 的位宽、用户给 CUDA 数学函数名加的重载。
- 每个 kernel 文件头部的「等价的 CUDA 写法」现在有测试依赖：标记行是「等价的 CUDA 写法」，代码行是 `//` 后跟三个空格。测试把它们抽出来翻译、在 GPU 上运行，和手写的 MSL kernel 逐位比较（11 个文件、17 个 kernel）。新增或改 kernel 时，注释里的 kernel 名、参数顺序、哪些是指针、`<<<>>>` 那一行都要和 MSL 一致，并更新 `tests/test_cuda_dialect.py` 里的 `SIZES`、`BORROWED_LAUNCH` 或 `SKIPPED`，否则 `test_every_file_runs_or_is_skipped` 会失败。
- 这些 CUDA 写法从没被 nvcc 编译过，也没在 NVIDIA 硬件上跑过。任何文档都要写明这一点。

## 环境

- 解释器：`~/opt/anaconda3/bin/python3`（3.9.13，numpy、pyobjc-core、mlx、pytest 现成）。没经用户同意不装包、不下载。
- MNIST：`data/mnist/` 下四个 `.gz`（2026-12-03 从 `ossci-datasets.s3.amazonaws.com/mnist` 下载，MD5 与 torchvision 公布的一致；`data/` 不进 git）。`~/torch_data/mnist/raw/` 里那份是没下完的坏文件，别用。读这些文件的 Python 命令加 `-I`，只用 `gzip` + `np.frombuffer` 解析。
- 跑测试：`python3 -m pytest tests -q`，单进程。加 `MTL_DEBUG_LAYER=1` 再跑一遍是一次便宜的 Metal API 校验。
- 跑 GPU 重负载（基准、阶梯图）前先 `pgrep` 游戏进程并问用户；小测试不用。
- 用户没说就不 commit、不 push。

## 路线

1. 运行时（第 2 层）+ 首批 kernel（第 1 层）——已完成（2026-12-02）
2. autograd（第 4 层）+ MNIST 小网络训练——已完成（2026-12-03，283 个测试，1 个 epoch 96.12%）
3. 矩阵乘阶梯（第 3 层）：朴素 → 线程组共享内存分块 → 寄存器分块 → `simdgroup_matrix` → Metal 4 `matmul2d`（float、half）——已完成（2026-12-03，423 个测试）
4. CUDA 方言垫片（第 1 层收尾）+ README 写成教程——已完成（2026-12-03，568 个测试；`README.md` 是英文，`README.zh.md` 是中文，两版内容要保持一致）

2026-12-03 用户同意以 MIT 许可证公开，仓库是 `github.com/Justaboringname/open-cuda`（分支 `main`）。横幅里的名字在 `assets/build/gen.py` 顶部的常量里。推送前照例扫一遍个人信息；之后的 commit 和 push 仍然要用户说了才做。
