# OpenCUDA — CLAUDE.md

_Last updated: 2026-12-06_

项目名是 **OpenCUDA**（2026-12-03 用户定的；连写，中间没有空格，用户当天专门纠正过「Open CUDA」的写法）。Python 包名 `opencuda`，本地目录是 `~/Projects/OpenCUDA`（2026-12-03 晚从 `~/Projects/shuqie` 改名；`shuqie`「竖切」是早先的工作名）。CUDA 是 NVIDIA 商标。

**定位（2026-12-03 用户定的，原话「这个就是开源版 CUDA，可以允许用户在自己的 Apple Silicon 上训练小模型」）。** 对外写成 Apple Silicon 上的开源版 CUDA，重点是能在自己的 Mac 上训练小模型。别再把它写成「只是教学项目」，也别把 Open 解释成「打开来看」：Open 就是开源。事实部分照旧要写清楚：它是从头独立实现的，不能运行现成的 CUDA 程序或二进制，和 NVIDIA 没有关系；README 里「不能做什么」和「商标」两条要一直留着，不许写出「能跑 CUDA 程序」的意思。

同一天用户又把说法定为「自己写了一套 pre-train 和 RL 的 infra，类似于 CUDA」（「移植」不准确，是从头自己写的）。README 开头、横幅、仓库简介以这句为准。

**不是课程（2026-12-03 用户原话「你不要第一课、第二课、第三课了，这不是上课，这是一个开源项目」）。** README、注释、docstring、程序输出里都不用「第 N 课 / Lesson N / 这一课」的说法，示例文件名不带课号。README 按开源项目的文档来组织：是什么、能做什么、快速开始、示例、架构、性能、局限。讲原理的内容可以留，但写成文档，不写成课文。

**署名（2026-12-03 用户要求）。** README 要写明这个项目是 Claude Mythos 5.2 写的。实际情况是 Mythos 5.2 主会话规划、验收，大部分实现和独立复核由 Opus 5.5 子 agent 完成，README 照实写。

**`HOW_IT_WAS_BUILT.md`（2026-12-05 加，英文）。** 讲这个项目是怎么做出来的：分工、时间线、大配置从 A100 的约 3% 到约 61% 的表、每一轮的做法、用户起作用和模型出错的地方。**不放用户的原话 prompt，也不逐条列 prompt**（用户当天明确要求）：只说发了四十几条消息、没有给具体的实现指令、只是让它不断优化；关于用户那一侧不要讲太多，要提就转述。里面的数字（步/秒、行数、测试数）改了性能或代码之后要跟着改。README 里按部分写的行数（核心约 2,760、GPT 约 980、强化学习约 570、混合精度约 2,610）同一天按第 7 版之后的实际行数改过。

**`paper/`（2026-12-05 加，2026-12-06 重跑并改写）。** `opencuda.tex` / `opencuda.pdf` 是讲整个项目的论文草稿（英文，另一个会话里的 Mythos 5.2 写的）。`bench/gpt_train_bench.py` 是同一台机器上和 MLX 的训练速度对比：`results_run*.json` 对的是 MLX 0.29.3（anaconda 的 Python 3.9.13），`results_mlx0325_run*.json` 对的是 MLX 0.32.5（项目里 `.venv`，Python 3.14.6、numpy 2.5.5、pyobjc-core 11.1，经用户同意装的，不进 git）。**12-06 查实：最初的对比用的 0.29.3 是 2025-10 的旧版，MLX 从 0.30.0（2025-11）起就支持 M5 的 Neural Accelerator（同一个 `matmul2d`）。** 对 0.32.5 的结论（S / M / L）：16 位下 half 是 MLX（bfloat16，compiled）的 1.08～1.11 / 1.15～1.16 / 0.99～1.01 倍（430.2 / 127.2 / 16.39 对 397.7 / 110.0 / 16.50），两个小配置略快、最大的持平；float32 时 compiled 的 MLX 是 `mpp` 的 2.7～2.8 / 2.3 / 2.8 倍。对 0.29.3 的旧数（2.76 / 2.74 / 2.16 倍）只能当「对一个没用上加速器路径的旧版」讲。MLX 0.32.5 的 float32 矩阵乘打开了 `matmul2d` 的 `relaxed_precision`（源码 `steel/gemm/nax.h`；本机实测相对误差 7.7e-4，0.29.3 和 numpy 是 8.1e-7，输入先舍成 half 是 2.9e-4，脚本 `bench/mlx_matmul_error.py`），所以 float32 那几行不能当成同一种算法在比（只量了方阵相乘，没量训练里的形状；差距里有多少来自这一点也没量）。差距消失「是因为 MLX 用上了 Neural Accelerator」只能写成很可能、没有单独验证（没量 0.30.x，也没关掉那条路径对比），和 Neural Accelerator 一律只写「推断」是同一条规矩。这个脚本里 L 的 half 四遍都是 16.4～16.6，低于速度表的 16.97，原因没查明（12-06 开跑前 GPU 占用读到 0%，所以不是之前说的后台负载）。`bench/mlx_matmul_probe.py` 量 MLX 的矩阵乘吞吐（N = 2048：0.29.3 三种精度都约 10.7～10.9 TFLOP/s；0.32.5 float32 28.0、bfloat16 36.1）。README 两个语言版里「同一台机器上和 MLX 比」那段和 `HOW_IT_WAS_BUILT.md` 的小节 12-06 已照新结果手改（没有生成脚本）。要守的几条：对外必须带上限定（MLX 的版本；两边数值上不等价；MLX 那版是同一个模型写的、不是 MLX 开发者调的；PyTorch 的 Metal 后端没量），不许不带 MLX 版本和这些限定就写「比 MLX 快」（16 位下的说法是：对 0.32.5，两个小配置快 8%～16%，最大的持平）；量框架对比前先查装的是不是最新版；作者栏用的是公开 ID（Justaboringname / Independent），日期行标着 Draft，要换成真名或投稿得用户说；重新生成 PDF 用 `tectonic --only-cached opencuda.tex`（不联网；缓存里没有 lmsy7、lmsy8，上标里别用数学符号）。论文另外按两轮独立复核改过（12 倍的归因、A100「至多约 60%」、精度描述、哪些脚本没留下来等），改之前先读 tex 里的 Limitations。

## 这是什么

Apple Silicon 上的开源版 CUDA：在 Apple GPU（Metal）上把 CUDA 技术栈的四层各做一个极小版，从上到下连通，端到端训练小模型。代码同时是写给人读的教程。2026-12-03 又在同样的四层上加了两部分：预训练一个字符级小 GPT，和用策略梯度做强化学习（GPU 上并行的 CartPole 环境）。

它不能让现成的 CUDA 程序在 Mac 上跑，那件事 CuMetal 和 mvcc 已经做了。本项目的看点是三样：能在自己的 Mac 上训练小模型（MNIST、小 GPT），「CUDA 四层 ↔ Metal」逐层对照的讲法，以及 M5 上矩阵乘的性能阶梯图。

## 四层与目录

| 层 | CUDA 里的对应物 | 本仓库 |
|---|---|---|
| 1 kernel | CUDA C++ 的 `__global__` 函数 | `opencuda/layer1_kernels/*.metal`，以及把受限 CUDA 写法翻成 MSL 的垫片 `opencuda/layer1_cuda_dialect.py` |
| 2 运行时 | libcudart：`cudaMalloc`、`cudaMemcpy`、`<<<grid, block>>>`、`cudaDeviceSynchronize` | `opencuda/layer2_runtime.py` |
| 3 库 | cuBLAS、cuDNN | `opencuda/layer3_blas.py` |
| 4 框架 | PyTorch | `opencuda/layer4_autograd.py`、`opencuda/layer4_nn.py` |

`opencuda/_metal.py` 是「Python 怎么够到 Metal」的管道代码，不属于四层，其他文件不直接碰 Objective-C。

GPT 的文件单独放，层次不变：第 1 层 `opencuda/layer1_kernels/attention.metal`、`layernorm.metal`、`adamw.metal`；第 3 层 `opencuda/layer3_transformer.py`；第 4 层 `opencuda/layer4_transformer.py`；示例 `examples/tiny_gpt.py`；测试 `tests/test_transformer.py`。核心四层的文件没有因为它改动。

混合精度（2026-12-04 加，让训练用上 Metal 4 的 half 矩阵乘）也单独放：第 1 层 `opencuda/layer1_kernels/half.metal`；第 3 层 `opencuda/layer3_half.py`；第 4 层 `opencuda/layer4_half.py`；测试 `tests/test_half.py`。核心文件里只有几行挂钩（`layer4_autograd.py` 的 `matmul`、`backward`、`Tensor._half`、`_records`，`layer4_transformer.py` 的 `bmm` 和 `linear`；`Block`、GPT 的 head 都经 `linear` 调 Linear；第 4 版起 `backward()` 里多了两个提示、`_topological_order` 多了 `repeated` 参数，`layer_norm`、`add_position` 的反向闭包在 half 模式下改走 `layer4_half`；第 5 版起 `backward()` 认 `hints == "always"`，`layer_norm` / `LayerNorm.__call__` 多了 `half_copy` 参数，`Block.attention` 在 half 模式下分派到 `fused_attention`；第 6 版起第 2 层的 `launch` 收按值传的结构体、缓存 encoder 的方法，`AdamW.step()` 几个参数一组发（`adamw_multi.metal`），第 3 层缓存 Kernel 对象）。

## 硬规矩

- 上层只调下一层：4 → 3 → 2 → 1。计算路径里不许出现 MLX、MPS、Accelerate、PyTorch，也不许用 numpy 做运算。numpy 只用来在主机端装数据和当测试参照；MLX 只允许出现在 `tests/` 里当对拍参照，以及在 `bench/` 里当性能参照线。
- 第 2 层直接调 Metal API，不用 `mx.fast.metal_kernel`，否则这层等于没做。
- 每个 kernel 文件顶部用注释放等价的 CUDA 写法；第 2 层每个公开函数的 docstring 写明它对应哪个 CUDA 调用。对照写错了算 bug。
- 代码是给人读的：**现在的目标是性能**（2026-12-04 用户原话大意：现在没有任何限制，只希望它不断提升性能，能优化多少算多少）。一版一版往下做，每版都量速度；正确性不让步：测试全过、训练出来的 loss 和之前等价才算数。**行数没有上限**：早先这里写的「核心四层 2,500 行预算」以及 GPT 800、强化学习 600、混合精度 300 的分项预算，都是 Claude 自己写进来的，不是用户定的；2026-12-04 用户明确说没规定过，全部作废，不要再拿行数当理由否掉一个改动。行数只作记录（不含测试）：2026-12-04 核心四层（kernel、运行时、库、框架里最初的那批文件）2,500 行，GPT 的 5 个文件 731 行，强化学习的 4 个文件 574 行，混合精度的 3 个文件 268 行（整个 `opencuda/` 约 4,070）。Python 3.9 兼容。
- Apple GPU 没有 fp64，全程 float32；遇到 float64 输入要报清楚的错。
- 每个 kernel 都要有和 numpy 的对拍测试，包含元素数不整除 block 大小的形状，以及 block 不是 2 的幂的情况。（`simdgroup`、`mpp`、`mpp_half` 三个矩阵乘 kernel 例外：它们必须正好 128 个线程，见「矩阵乘阶梯的已知约束」。）

## 第 2 层的已知约束（改设计前先看）

- launch 攒进一个开着的 command buffer（2026-12-04 起）：默认 16 次一交，绑的 buffer 合计 ≥ 16 MB 的 launch 录完立刻交；`set_launch_batch(1)` 或环境变量 `OPENCUDA_LAUNCH_BATCH=1` 回到每次一个。一个 queue 最多 64 个未完成，`commandBuffer()` 会阻塞。攒批带来的约束：
  - 攒着的 launch 在 `flush()` 之前 GPU 看不到。主机读写一律经 `synchronize()`（它先 flush）；新增任何直接碰主机内存的路径，必须先 synchronize。
  - 进程退出靠 `atexit` 收尾：没 endEncoding 的 encoder 被释放，Metal 直接 abort 进程（去掉 atexit 实测 exit -6）。
  - encoder 必须是默认的串行类型（改成并发类型，3 个顺序测试失败）；不能用 unretained references 的 command buffer（实测 20 次算错 20 次）。
  - GPU 出错只能报出那一批 kernel 的名字（flush 时写进 label），分不出是哪一个。真让 GPU 出错的端到端路径没测过（有挂机风险），测试里是把状态改报成出错。
  - `set_isolate_large(True)` 让大 launch 单独占一个 command buffer（不和前面攒着的小 kernel 同在一个）。哪种快看负载，也看 kernel 的组成：CartPole 的反向开了慢 30% 到 45%；小 GPT 第 1 版时 M、L 开了快约 4%，第 4 版（反向合并）之后是 S 274.8 对 275.8、M 92.8 对 90.8、L 11.67 对 11.98，第 5 版（注意力合成一个节点）之后是 S 320.8 对 325.4、M 111.6 对 111.1、L 15.79 对 15.51，第 6 版之后是 S 392.0 对 392.0、M 108.4 对 107.9、L 15.05 对 14.83，第 7 版之后是 S 421.6 对 421.3、M 128.5 对 127.2、L 17.20 对 17.00（前一个数是开）；CartPole 开了仍慢三成（17.0 对 12.75 秒）。库默认关；`examples/tiny_gpt.py` 第 4 版起不再打开；整轮做完（第 7 版，2026-12-05）定下来仍不开：M、L 只快约 1%，不值得让示例和库的默认不一样。
  - command buffer 在 GPU 上怎么排（2026-12-04 在 L 配置上查的，一步 472 个 command buffer）：内核在 GPU 开始跑之前约 3 ms 就全交下去了（`kernelStartTime`），先后是 GPU 那一侧定的；同时在跑的最多 2 个；约四分之三的 command buffer 正好在「更早提交、和它共用某块 buffer、且至少一方声明成可写」的那些全部结束时开始，其中约四成共用的只是 `malloc` 从缓存里拿到的旧 buffer（假依赖）；剩下四分之一开始得更晚，**原因没查明**（不是共用 buffer，也不是按提交顺序）。重叠不总是赚：算力受限的小矩阵乘和带宽受限的 kernel 重叠能省时间，两个带宽受限的重叠基本不省。所以 L 上删掉几次小 launch 就可能让速度变 ±5%（第 4 版里 `FOLD_UNSCALE`、`REUSE_HALF` 在 L 上开了反而慢 5.5%，就是这个）。缓存改成先进先出（拿最早还回来的那块，假依赖少）试过，三个配置都在 2% 以内，没采用。**教训：L 上 5% 以内的差别先怀疑调度，别急着归因到改动本身；判断一处合并值不值得，同时看每步绑定字节和 kernel 级的时间。**
  - `LAUNCH_BATCH`、`FLUSH_BYTES`、`ISOLATE_LARGE` 都是按三个 GPT 配置和 CartPole 调的，kernel 的组成变了（做了融合之类）要重量。第 6 版之后重量过（子 agent 量的，S / M / L 步/秒、CartPole 秒；当时有后台 GPU 负载，只能横向比）：默认（16 次、16 MB、不分开）393.9 / 104.8 / 14.59、12.75；攒 32 次 374.2 / 106.2 / 14.74、12.75；攒 64 次 336.4 / 106.1 / 14.71、12.91；`FLUSH_BYTES` 8 MB 375.0 / 105.8 / 14.63，32 MB 394.3 / 107.0 / 14.46，64 MB 395.3 / 104.3 / 14.46、12.57。S 现在受 GPU 限制，GPU 要等主机录完第一批才开工，一批攒得越多开工越晚，所以攒 32、64 次反而慢（第 4 版时攒 32 次还快 6%，结论反过来了）；M、L 的差别在噪声里。三个都没改。
- 按值传的结构体（第 6 版）：kernel 里的 `constant S& s`（kernel 不写）在 `launch` 里收一个 C 连续的 float32 / int32 / uint32 numpy 数组，字节数必须正好等于反射给的结构体大小，`setBytes` 当场整块抄进 command buffer（录完再改数组不影响已录的）；只收不到 4 KB 的（Metal 文档："This method only works for data smaller than 4 kilobytes that doesn't persist."）。结构体的布局由调用方排，改 `adamw_multi.metal` 的 `AdamWGroup` 要和 `layer3_transformer.adamw_multi_step` 一起改。
- encoder 的四个方法（设 pipeline、`setBuffer`、`setBytes`、dispatch）在 `_begin` 时取好放在 `_encode` 里（第 6 版，省 PyObjC 每次取方法的开销），`flush()` 里和 `_encoder` 一起清掉。以后新增任何结束 encoder 的路径，必须同时清 `_encode`：不清的话后面的 launch 会往已经 endEncoding 的 encoder 上录命令，进程可能直接 abort（这条改坏测试没敢跑）。`_dim3` 对两个、三个 Python int 的 tuple 有快路，别的输入走原来的检查。
- 「后一个 kernel 读到前一个写完的结果」靠 hazard tracking：buffer 必须直接从 device 建（默认 tracked），`setBuffer` 的 offset 恒为 0。所以一个 Tensor 独占一块 buffer，不切子块；改用 heap 或 untracked 资源会让顺序保证消失。
- `Launch.elapsed_ms()` 测的是这次 launch 所在的整个 command buffer（攒批时是整批），含额外开销，独立的 command buffer 还可能重叠。要量单次 launch 或看重叠，先 `set_launch_batch(1)`（bench 和 saxpy、mandelbrot 示例就是这样）。画性能阶梯要多次迭代取平均。
- 编译选项是 safe 加精确版数学函数（向 nvcc 默认看齐）。MLX 0.29.3 也关了 fast math（预编译 kernel 用 `-fno-fast-math`，运行时编译用 `setFastMathEnabled(false)`），只有 softmax 等少数 kernel 显式调用 `fast::exp`；MPS 是闭源预编译库，用什么浮点选项查不到。
- `compile()` 和 `load_module()` 有 `language_version` 参数，不传时本机按 MSL 2.3 编。
- dtype 白名单是 float32 / int32 / uint32 / uint8 / float16。float16 只给 `mpp_half` 当临时数据用，第 4 层的 `from_numpy` 不收。
- `Launch.gpu_times()` 返回 GPU 上的开始、结束时刻，`elapsed_ms()` 是两者之差。CUDA 的 event 只能两两求差，没有直接对应。
- `relu(NaN) = 0`（和 CUDA 的 `fmaxf` 一致，和 `torch.relu` 不同），训练时 NaN 会被藏起来。kernel 里用 `fmax` 不用 `max`：MSL 规范只对 `fmax` 写明 NaN 的行为。
- `_metal.py` 里手工登记的 `already_retained` 只针对本机的 pyobjc-core 11.1；升级 PyObjC 后先跑 `test_malloc_free_does_not_leak`。

## 缓存分配器的已知约束（第 2 层，2026-12-04 加；改设计前先看）

- 为什么有它：每个运算的输出都是一块新 `malloc` 的 buffer，kernel 往新内存里写只有约 50 GB/s（100 MB 一块，新的 2.3 ms，复用的 0.35 ms）；上下文 256、宽 384、6 层的小 GPT 每步要分配约 14 GB。没有缓存时，half 路径在那个最大的配置上只比 float 的 `mpp` 快 7% 到 10%，在另外两个配置上还不如它（这几个数是实现的子 agent 两轮各量一次的，主会话没重量）。
- 做法：`DeviceBuffer.__del__` 在 Python 里最后一个引用消失时，把底层 MTLBuffer 放进按字节数分桶的 `_cache`；`malloc` 先从同字节数的桶里取。显式 `free()` 真的放掉，不进缓存。`empty_cache()` 全部还掉（第 4 层和示例经 `layer3_blas.empty_cache()` 调）。`memory_allocated()` 包含缓存。
- **不许改回「看引用计数的读数」**（`sys.getrefcount`）：第一版的池这么写过，Python 3.14 起解释器借用引用，读数少 1，会把还有人拿着的 buffer 当成空闲发出去，静默算错。
- 回收的 buffer 里是旧数据，新分配的是全 0。kernel 和第 3 层函数必须把输出整块写满，不能指望一开始是 0。钉住它的是 `test_poisoned_cache_changes_nothing`（回收的 buffer 先填满 0xFF 再交出去，MNIST、GPT、强化学习的结果要和关缓存时逐位相同）；新加 kernel 后把它的用法加进那个测试的负载里。
- 回收的 buffer 可能还被排队中的 kernel 读写着。GPU 一侧靠 tracked 资源按提交顺序排队（`test_reused_buffer_waits_for_queued_work`）；主机一侧，`memcpy_htod` 和 `view()` 都先 `synchronize()`（`view()` 那一步是独立复核发现缺了之后补的，`test_view_of_reused_buffer_waits_for_queued_work` 钉住，别删）。给出过 `view()` 的 buffer 打了 `_viewed` 标记，析构时不进缓存；`memcpy_*` 内部用不打标记的 `_host()`。
- 代价和两个上限：立即复用会制造假依赖，本来能在 GPU 上重叠的 kernel 被串成一条。没有单块上限时 CartPole 慢 13%（52 秒对 46 秒），所以超过 `CACHE_BLOCK_LIMIT`（256 MB）的单块不缓存，加上后 45 秒。用 `naive` 矩阵乘训练 GPT 仍慢 5% 到 9%（kernel 跑得久，假依赖更贵）；`mpp`、`half` 快 1.1 到 2.7 倍。总上限 `CACHE_LIMIT` 取 `recommendedMaxWorkingSetSize` 的四分之一（本机 7.0 GiB），测试里把它设成 0 就是关缓存。
- 试过没采用的「延后复用」（buffer 放回时记下已提交到第几个 command buffer，等它们都跑完才再发出去；只做了进程内原型）：`naive` 不再变慢，`mpp`、`half` 的收益基本保留，但 CartPole 仍比不缓存慢约 11%，原因没查明；第 2 层要多约 15 行。当时否掉它的理由之一是「核心预算放不下」，行数上限作废后这条不再成立：要重新考虑它，先查清 CartPole 为什么变慢。
- 没做：分配失败时先清缓存再重试（PyTorch 的缓存分配器会这样）；没有淘汰，用不到的桶一直占着直到 `empty_cache()`，只靠总上限兜底。
- 泄漏测试量显存前要先 `empty_cache()`，DeviceBuffer 个数照旧也查。

## 第 3、4 层的已知约束（改设计前先看）

- 第 4 层运算只收 float32（`_floats` 把关）；标签在 GPU 上必须是 uint32，kernel 按 `uint` 读。
- `column_sum` 分段求和（2026-12-04 改）：kernel 一轮把每列 256 行一段加成部分和，第 3 层一轮轮做到只剩一段。rows ≤ 256 时和旧写法逐位相同（MNIST 不变）；rows 更大时求和顺序变了，GPT 和强化学习的数字因此在最后一两位上和 2026-12-03 的不同。改之前它是一个线程顺着加一整列，在 GPT 里占 GPU 时间的 32% 到 46%。它的测试用小整数输入、逐位比较（用舍入误差上界当容差的话，漏掉整段的行都测不出来），并且包含要 3 轮的 65537 行。
- 第 4 层所有的矩阵乘（`matmul`、`bmm`）用哪个后端，由 `layer4_half.set_matmul(name)` 这一个全局开关定，默认 `naive`。取 `MATMUL_BACKENDS` 里的名字时走第 3 层那个后端，输入输出都是 float32（其中 `mpp_half` 在后端里面每次把输入现转成 half；`bmm` 的 float32 路径只有它自己那个朴素 kernel，不看后端名）；取 `half` 是混合精度，见「混合精度的已知约束」。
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

- 八级：第 0 级 `uncoalesced`（反例）→ 1 `naive` → 2 `smem` → 3 `reg1d` → 4 `reg2d` → 5 `simdgroup` → 6 `mpp` → 7 `mpp_half`。登记在第 3 层的 `MATMUL_BACKENDS`，每个后端返回这次矩阵乘发出的全部 `Launch` 的列表。库的默认仍是 `naive`（MNIST、造词、强化学习都用它）；`examples/tiny_gpt.py` 训练时默认用 `half`（见「混合精度的已知约束」）。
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

## 混合精度（half）的已知约束（2026-12-04 加；改设计前先看）

- 做什么：`layer4_half.set_matmul("half")` 之后，第 4 层的 `matmul` 和 `bmm`（连同反向）把两个输入转成 half，用 `half.metal` 里 Metal 4 的 `matmul2d` 乘，按 float 累加，输出 float32。其余运算、参数、`.grad` 全是 float32。只有 `examples/tiny_gpt.py` 的训练默认打开（`--matmul half`；生成一律用 `naive`，见下）。MNIST 和强化学习开着 half 的情况没试过。要 Metal 4（macOS 26 以上）。
- 起因和教训：用户问训练为什么连 A100 的 10% 都不到、为什么没用 Neural Accelerator。第一次只是把每次矩阵乘换成阶梯的 `mpp_half`（每次现转两个输入），端到端不比 float 的 `mpp` 快，我一度报成「NA 没提速」，被用户当场纠正。拆开看 kernel 本身快 2.7 倍，收益被四样吃掉：每次现转 half、反向的显式转置、朴素的 `bmm`、每个输出新分配内存。现在的接法就是针对这四样。以后说「某条路径没提升」之前先拆到 kernel 级。
- half 副本的缓存规则：只缓存计算图里算出来的 Tensor（有 `_parents`），存在 `Tensor._half` 上，q、k、v 和前向、反向共用一份；叶子（参数、输入数据）和 `no_grad()` 里的结果每次前向现转；这次前向转好的那份由反向闭包捕获、反向直接用（`REUSE_HALF`，第 4 版），所以建图之后、`backward()` 之前原地改了 W 的话，half 模式的 dx 用的是前向那一刻的 W（有测试钉住）。**不许给叶子加缓存**：优化器原地改参数，`requires_grad` 来回切之后会用到过时的副本（独立复核复现过，`test_leaf_half_copy_is_never_stale` 钉住）。反向进来的梯度转一次，dA、dB 共用。第 5 版起 LayerNorm 的结果也可以带 `_half`（前向的 kernel 顺手写的；`half_copy=True`、`LN_HALF_COPY` 开着、结果进计算图时才写才挂）；注意力节点内部总是用前向转好的权重 half 副本，不看 `REUSE_HALF`（`REUSE_HALF` 关着、又在前向和反向之间原地改了参数时，结果和不合并时不同）。
- 反向不做显式转置：`dA = dC·Bᵀ`、`dB = Aᵀ·dC` 用 `matmul2d_descriptor` 的转置标志直接读同一份 half。张量按内存里的存法描述，`slice` 的起点也按存法给；头文件没写转置时 `slice` 怎么取，现在的写法是读头文件的示例推出来、再和 numpy 对拍确认的。
- `half.metal` 的安全配置和 `matmul_mpp.metal` 完全一样（tile 64×64、正好 128 个线程、MSL 4.0、元素类型不带 const），别改。grid 多发的 threadgroup 整组返回；去掉守卫的话，组号多发的那一组会写到 C 的末尾之后。下标是 uint，要求 batch·M·N 等都小于 2³²，代码里没查。第 5 版的新 kernel 用了几样不在 `matmul_mpp.metal` 那套历史覆盖里的写法：带行距的 `tensor_inline`（头文件没写 `matmul2d` 收不收）、一个 threadgroup 里多次 `matmul2d`、`cooperative_tensor` 跨 `threadgroup_barrier` 留着、threadgroup 内存（64×65 个 float）。都只靠测试钉住（和旧 kernel 链逐位比、13 个形状、连发 100 次）；这些 kernel 出了静默算错先怀疑这里。
- 梯度缩放：平均 loss 的梯度带 1/(B·T)，不缩放时送去转 half 的梯度全在 half 的非规格化区（B·T = 16384 时一块梯度里最多 99.8% 的非零元素变成 0，参数梯度的相对误差到 0.92）。所以 `backward()` 从 `LOSS_SCALE = 2¹⁴` 起步，参数拿到 `.grad` 时除回去（第 4 版起这一乘多半并进了产出梯度的那次求和的最后一轮，见下面「反向少搬字节」；不拆 K 的 dW 和收到好几份梯度的参数仍单独一次 `scale`）；缩不缩放看调用 `backward()` 时的开关。它不是 GradScaler：没有动态调整，溢出不检查（梯度里有 inf 时，tiny_gpt 的「loss 有限」检查到下一步才报）。只在 B·T 为 4096 到 16384 的 GPT 上量过误差；复核另外试过 B·T = 1，送去转 half 的梯度最大 16365，没到 65504。`test_default_loss_scale_is_on` 钉住默认值真的在缩放（复核时把它改成 1，原来的测试全过）。
- 整个 GPT 和 MLX 对拍的 half 容差是「2D + ε」（D 是 float64 参照和「在同样位置舍入成 half 的 float64 参照」之差）。这是一致性判据，不是按舍入推出来的严格界；严格的界在逐个运算的 γ_K 对拍和梯度缩放的测试里。第 7 版的开关开着时，参照里多三处舍入（测试里的 `half_v7`），判据没放宽：实现对新参照差 3.1e-4，对不含新舍入位置的旧参照差 8.1e-4（子 agent 量的）。
- Neural Accelerator 仍然只能写「推断」：量到的是单个 half kernel 35 到 50 TFLOP/s，float 的 `matmul_mpp` 约 12。
- 方言测试：`half.metal` 在 `SKIPPED` 里（`matmul2d` 没有 CUDA kernel 写法，主机端的对应物 `cublasGemmStridedBatchedEx` 写在 `layer3_half.matmul` 的 docstring 里；`scale`、`linear_grad`、`float_to_half_x4`、只写 half 的 softmax、LayerNorm，以及第 7 版只存 half 的那几个（`column_sum_h16*`、`linear_grad_relu16*`、`*_relu16_h16only`、`*_y16`、`attention_tn_h16only`）只在注释里写了 CUDA，没有逐位对过）。
- 文档对照 2026-12-04 对着官方文档核过原文：`torch.set_float32_matmul_precision` 的 medium、autocast 的 float16 运算表和 `cache_enabled`、GradScaler 示例的两句注释（在 amp_examples 页）、`torch.cuda.empty_cache`、`cudaMalloc` 的 "The memory is not cleared"、`cudaMallocAsync` 的内存池和 `cudaMemPoolTrimTo`、`cublasGemmStridedBatchedEx` 的参数顺序和「A/B 是 CUDA_R_16F、C 是 CUDA_R_32F、CUBLAS_COMPUTE_32F」这个组合（cuBLAS 13.5 文档的支持表里有）。
- 2026-12-04 的训练速度（M5 Max，batch 64，随机数据，步/秒；「改之前」是当天早上的 `naive` 加旧 `column_sum`）：

  | 配置 | 改之前 | naive | mpp | half |
  |---|---|---|---|---|
  | 上下文 64、宽 128、4 头、3 层（624,081 参数） | 28.4 | 33.8 | 88.3 | 82.4 |
  | 上下文 128、宽 192、6 头、4 层（1,835,601） | 7.0 | 7.71 | 28.7 | 53.5 |
  | 上下文 256、宽 384、6 头、6 层（10,808,145） | 约 0.8 | 0.74 | 3.67 | 9.42 |

  （这张表是混合精度刚接上时的数；七版优化之后的见「性能迭代」一节：half 是 424.6 / 127.6 / 16.97，三个配置都比 mpp 快 3.7 到 4.6 倍。）当时最小的配置受发射次数限制（half 每步约 440 次发射，mpp 约 330 次），half 不如 mpp 快；越大 half 越占优。最大那个配置和 nanoGPT 的 shakespeare-char（1,065 万参数，A100 上每秒 28 步以上）差不多大：差距从约 35 倍缩到约 3 倍。
- 单条序列的生成受发射次数限制，half 反而慢（2000 个字符 6.7 秒，naive 4.5 秒，mpp 4.4 秒），所以 `tiny_gpt.py` 的 `generate()` 固定用 `naive`，不看 `--matmul`；读回权重生成的文字仍和训练完直接生成的逐字节相同。
- 拆 K（2026-12-04）：只有一组（n = 1）的 dW = Aᵀ·dC，K 能被 `SPLIT_K`（8）整除、输出不超过 `SPLIT_MAX_BLOCKS`（48）个 64×64 的块时，拆成 8 段当一批算，再用 `column_sum`（rows = 8）加起来；注意力的 bmm 不拆。求和顺序变了，和不拆的不逐位相同（仍在 γ_K 界里）。上限的依据是连发 40 次量「拆 ÷ 不拆」的时间：K = 16384 时 4 块 0.18、36 块 0.57、64 块 0.75、96 到 144 块 0.96 到 1.09；K = 4096 时 36 块 0.63、64 块 1.07、96 块以上 1.10 到 1.22。L 配置端到端上拆不拆基本持平（它的 dW 本来就和别的 command buffer 重叠着跑），收益在 S、M（M 只开融合 63.7、再加拆 K 73.6 步/秒）。
- Linear 的 epilogue（2026-12-04）：half 模式下 GPT 的每个 Linear 一次 launch（`half.metal` 的 `linear_half[_bias][_res][_relu][_h16]`，16 个 kernel）：`matmul2d` 的结果留在 `cooperative_tensor` 里，在寄存器里加 bias、加残差、过 relu 再写出，fc 顺手写出 half 副本（挂在结果的 `_half` 上）。和分开做**逐位相同**（`layer4_half.FUSE_EPILOGUE = False` 回到分开做，测试拿它对比）。要守的几条：relu 在残差之后（这样 y > 0 当且仅当 relu 的输入 > 0，反向才能拿输出当掩码，NaN 也一致）；`no_grad()` 里不写、不挂 half 副本；融合节点的 parents 顺序是 (residual, x, W, b)，和原来 `add(x, f(x))` 的遍历顺序一致，梯度累加顺序才不变；`cooperative_tensor` 的坑（`get_mask` 实际叫 `is_valid_element`，`get_multidimensional_index(i)` 的 [0] 是列、[1] 是行，`#pragma unroll full` 编不过）写在 kernel 注释里；run() 之前的清零去掉结果也不变（run 是覆盖写），仍保留。词嵌入（one-hot 乘表再加位置表）和 `layer4_nn.Linear`（MNIST、强化学习不用 half）没融合。
- 跑 shader 校验要 `MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1`，pytest 还要加 `--capture=sys`，不然校验层的 stderr 被吞掉，违例显示成 0 条（2026-12-04 去掉 epilogue 的越界守卫，加了才看到 4,679 条 Invalid load）。校验下 `tests/test_transformer.py::test_gpt_training_does_not_leak` 偶发失败（第 6 版验收时 4 次里 1 次，多占 3.9 MB；单独跑和重跑都过，已提交的上一版同样的跑法 3 次都过）：是校验层自己分配内存，和强化学习那条说的是同一件事。
- 反向少搬字节（第 4 版，2026-12-04）：`layer4_half` 里六个开关，默认全开，每个都能单独关、关掉就是原来的做法，**开不开逐位相同**（kernel 级和整个 GPT 训练 200 步都逐位比过）。`FUSE_GRAD`：Linear 反向的第一遍一个 kernel（`linear_grad*`：relu 掩码、转 half、db 的第一轮）；`FOLD_UNSCALE`：1/S 乘在求和的最后一轮；`REUSE_HALF`：反向用前向转好的 half 副本；`FUSE_LN_GRAD`：LayerNorm 反向不写 dy·x̂，`layernorm_param_grads` 现算 dγ、dβ 的第一轮；`FAST_COLSUM`：`column_sum_scale` 每次先读 16 行再按原顺序加；`ABSORB_ADD`：残差汇合处的梯度相加并进 `layernorm_backward_dx_res`、`matmul_half_nt_res`。要守的几条：
  - 按列求和的分段（每段 256 行）和加法顺序不能动，和 `bias.metal` 的 `column_sum` 一样才逐位相同；1/S **只能乘在最后一轮**（乘在前几轮，部分和掉进 float 的非规格化区时差在末位，测试用 ±2¹¹⁴ 钉住）。
  - kernel 里「乘完再加」要拆成两句（`float p = d * xhat; acc += p;`），写在一句里编译器会合成 FMA，少舍入一次，结果就不逐位相同了（改坏测试抓到过两处）。
  - `backward()` 的两个提示只交给标了 `hints` 的闭包（`layer4_half.with_hints`）：`unscale_for[i]` 不是 None 时返回的第 i 个梯度必须已经乘过；`pending[i]` 不是 None 时必须返回 `add(pending[i], 自己的)`。`unscale_for` 只给「整张图里只有一条边用到的叶子」（`_topological_order` 的 `repeated`），同一个输入在 parents 里出现两次的节点不给 `pending`。新写的闭包不标 `hints` 就照旧，不会出错。
  - `linear_grad*` 去掉越界守卫时 shader 校验报 0 条（越界写落在测试的哨兵尾巴里，没出 buffer），抓到它的是哨兵；别只靠 shader 校验。
  - 六项单独的收益（步/秒，S / M / L，全关是 216.6 / 72.8 / 10.62）：只开 1 → 229.5 / 81.5 / 11.73；2 → 223.7 / 73.3 / 10.82；3 → 220.4 / 73.5 / 10.90；4 → 227.9 / 79.3 / 11.00；5 → 222.1 / 83.1 / 11.00；6 → 212.5 / 73.7 / 11.18；全开 270.2 / 92.6 / 11.66。L 上关掉 2、3 是 12.33（调度的缘故，见第 2 层那条）。全关比改动前慢 0.5% 到 1.8%（bits、launch 次数、字节都一样），原因没验证。
  - `ABSORB_ADD` 的两个 kernel 在 S、M 上比「分开做」略慢（`matmul_half_nt_res` 9.2 对 8.3 µs），端到端的收益来自少发 launch。
  - `REUSE_HALF` 让参数的 half 副本留到反向结束，L 约多占 21.6 MB。
- 注意力合成一个节点（第 5 版，2026-12-04）：`layer4_half` 里五个开关，默认全开，每个都能单独关、关掉就是原来的做法，**开不开逐位相同**（kernel 级、17 种接法的节点级、整个 GPT 训练 S 和 M 200 步、L 40 步都逐位比过；主会话用自己写的脚本把最后一项重比了一遍）。`FUSE_ATTENTION`：整段注意力是计算图里的一个节点（`layer4_half.attention`，由 `layer4_transformer.fused_attention` 建）：q、k、v 只写 half、留在 [B·T × C] 不拆头；矩阵乘用带行距的 `tensor_inline` 按头取子矩阵；softmax 写 float 的 P 和 half 的 P16（第 7 版 `HALF_P` 开着时不写 float 的 P）；P16·V 只写 half、直接写到并头后的位置；反向的 dO、dS 只写 half，dV、dQ、dK 直接写成 [B·T × C] 的 float（第 7 版 `HALF_DQKV` 开着时只写 half）；一次 permute 都不发。`LN_HALF_COPY`：LayerNorm 前向顺手写 half 副本（`layernorm_forward_h16`）。后三个只在 `FUSE_ATTENTION` 开着时起作用：`FUSE_QKV`（四个权重一次 launch 转 half，q、k、v 三个 Linear 一次 launch）、`FUSE_SCORES`（打分并进 softmax、dP 并进 softmax 的反向，打分矩阵和 dP 都不写出去）、`FUSE_DX`（h 从 v、k、q 三路收到的 dx 一个 kernel 加完）。节点内部不看第 4 版那六个开关，`SPLIT_K` 照常生效。要守的几条：
  - 节点的 parents 去重后按 (residual,) h、Wq、bq、Wk、bk、Wv、bv、Wo、bo 排。各输入收到梯度的先后照原图倒着走的顺序：residual、Wo、bo，再 v、k、q 三路；同一个 Tensor 当了几个角色（residual 就是 h、参数共用、h 又是权重）也按这个顺序加。1/S：只当一个角色的输入并进产出它的那次运算，当了几个角色的先加完再乘。
  - 节点标的是 `hints == "always"`（`with_hints(…, always=True)`）：不管 `ABSORB_ADD` 开不开，`backward()` 都把 pending 交给它。不交的话节点只能把自己那几份先加完、再让 `backward()` 加到已有的上面，结合顺序和不合并时不同，末位会差。
  - `FUSE_SCORES` 逐位相同靠这几点：按行求 max、Σ exp、Σ y·dP 仍是一个线程顺着 j 加一整行（矩阵乘的结果先放进 threadgroup 内存，64 个线程各管一行，先读 16 个进寄存器再按原顺序加）；只和每格自己有关的步骤 128 个线程各算各的；对角线上那一块留在寄存器里不重算；式子和语句的分法照抄 `causal_softmax_forward` / `causal_softmax_backward`（FMA 合成的位置才一样）。换成 FlashAttention 那种在线 softmax 做不到逐位相同（加法顺序不同）。
  - `FUSE_SCORES` 快不快看形状（n = 384，单 kernel）：T = 256 前向 819 µs 对分开做 1,287，T = 512 是 1,502 对 2,904；T = 128 是 248 对 205、T = 64 是 70 对 39，反而慢（按行那一步只有 64 个线程，块之间要等 barrier）。端到端 L +10%，M −0.7% 到 −0.2%，S +1%，所以没按形状分开、一律开；T 更短的模型上可能变慢。
  - 只写 half 的 P·V（`attention_nn_h16only`）去掉列检查时 shader 校验报 0 条（越界写落在 buffer 里别的头的列上），靠「只发一组、别的头的列和行尾填哨兵」的测试抓到；`matmul2d` 直接写带行距的 device 张量的那几个，shader 校验本来就看不到。新写这类 kernel 照这个办法测。
  - 各项的收益（步/秒，S / M / L，isolate 关；实现的子 agent 量的，同一进程的改动前 272.6 / 89.9 / 11.98，全关 274.4 / 90.6 / 11.97）：只开 `FUSE_ATTENTION` 303.4 / 109.3 / 14.03；只开 `LN_HALF_COPY` 273.5 / 90.8 / 12.02；再加 QKV 311.1 / 109.9 / 14.03；再加 SCORES 307.9 / 108.6 / 15.48；再加 DX 306.3 / 111.0 / 14.04；全开 327.8 / 111.2 / 15.54（主会话只复测了改动前和全开，见性能迭代的表）。`FUSE_QKV`、`LN_HALF_COPY` 在 L 上 kernel 级的证据含混（`layernorm_forward_h16` 13 次比原 kernel 共慢 0.47 ms，和省掉的转 half 基本抵消），端到端在噪声里。
  - 没改动的 kernel 在 L 上的独占时间也变了（`column_sum_scale` 0.57 → 2.80 ms，`layernorm_backward_dx_res` 3.64 → 4.13），并集时间是降的，**原因不知道**。
  - `cublasGemmBatchedEx` 的文档正文没核到（README 和注释里照实写了「目录里有，正文没核」）；「指针指到子矩阵起点、lda = C」是从 `cublasSgemmBatched` 的定义推出来的，不是原话。
  - 改坏测试写了 41 处、跑了 40 处（没跑的那处会往空指针写，有挂机风险）：38 处被抓到（其中 2 处是补了 h 又是权重、只有 k 要梯度、只有 q 要梯度三种接法之后才抓到），2 处结果上等价（`attention_softmax` 的 `bid.x` 守卫：多发的块写一样的值；`factor()` 不看已有梯度：按协议不会发生）。
- 少发 launch（第 6 版，2026-12-04）：目标是 S（受发射次数限制）。三个开关加一组没有开关的主机端重构，**都和改动前逐位相同**（S、M 200 步、L 40 步的 loss 和全部参数，全开、全关各比过；主会话用自己的脚本重比了全开）。`layer4_half.COLSUM_ONE_LAUNCH`：按列求和的后几轮并进第一轮那次 launch（`half.metal` 的 `*_once`：一个 threadgroup 管若干列的全部段，部分和放 threadgroup 内存，barrier 之后由管第 0 段的线程按段号从小到大加，1/S 只乘在最后）；`layer4_transformer.FUSE_ADAMW`（见 GPT 一节）；`layer4_half.BATCH_NODE_GRADS`：注意力节点反向里 v、k、q 三个 Linear 的第一遍一次 launch（`linear_grad_x4` / `linear_grad_once_x4`；第 7 版 `HALF_DQKV` 开着时换成 `column_sum_h16_x4` / `column_sum_h16_once_x4`，次数不变），四个权重拆 K 之后的相加一次 launch（`column_sum_scale_x4`）。没有开关的：第 2 层缓存 encoder 的方法、`_dim3` 快路，第 3 层缓存 Kernel 对象和分组方案。要守的几条：
  - `*_once` 只在段数 2 到 16（不超过 4096 行）时启用（`layer3_half.ONCE_SEGMENT_LIMIT = 16`，只管快慢）：64 段（L）时一组至多 16 列，宽的反而慢（16384 × 1536 的 `linear_grad_relu` 两轮 728.8 µs、一次做完 777.9 µs）；32 段（M）时端到端 105.8 → 104.5。所以 M、L 照旧两轮，只有 S 每步少 33 次。**段数超过 256 必须退回**：旧做法那时要三轮，加法顺序不同，这是逐位相同的硬上限。barrier 之前不能有按线程分叉的 return。
  - `BATCH_NODE_GRADS` 只在 Wq、bq、Wk、bk、Wv、bv、Wo 这 7 个参数都要梯度、各只当一个角色时合并，否则退回逐个做（交出梯度的先后变了，各当一个角色时才不影响任何 Tensor 收到的梯度）。收益只有 S +1% 左右；代价是 L 峰值显存约多 50 MB（估的，没实测）。
  - 各项的收益（S，步/秒，子 agent 量的）：改动前 321.7（232 次 launch）；只有主机端重构 367.9（+14.4%）；再加 `COLSUM_ONE_LAUNCH` 379.8（199 次）；或再加 `FUSE_ADAMW` 391.0（186 次）；或再加 `BATCH_NODE_GRADS` 375.0（211 次）；全开 392.2（138 次）。M、L 各组合都在噪声里（本来就受 GPU 限制）。
  - **S 现在受 GPU 限制**：一步 2.54 ms 里 GPU 从 0.26 ms 一直忙到 2.42 ms（主机 1.82 ms 就录完了），GPU 结束到主机醒来约 100 µs 省不掉。所以再减 launch、再省主机时间对 S 也基本没用了，接下来要减的是 GPU 时间。
  - 没查明的：整步少发 94 次 dispatch，GPU 忙几乎没降（S 的并集 2.21 → 2.14 ms），和微基准（同一个 command buffer 里连发极小的 kernel，每次 3.7 µs）对不上。别拿「每次 dispatch 3 到 4 µs」估收益。
  - 改坏测试 25 处：跑了 24 处，抓到 23 处，1 处是等价改法（只有 1 段时从 0 再加一遍：部分和不可能是 -0），1 处没跑（flush 后不清 `_encode`，有 abort 风险）。
- 只存 half 的中间量（第 7 版，2026-12-05，这一轮的最后一版）：`layer4_half` 里四个开关，默认全开，每个都能单独关、关掉就是原来的做法。**和前几版不同，打开会改变数值的末几位**（多了三处 half 舍入）；四个全关时和第 6 版逐位相同（S、M 200 步、L 40 步的 loss、评估和全部参数，主会话用自己的脚本比过）。`HALF_P`：注意力节点前向不写 float 的 softmax 权重 P，softmax 的反向拿 P16 当 y（`attention_softmax_backward_y16` / `causal_softmax_backward_y16`）；`FUSE_MLP`：MLP（fc → relu → out 加残差）合成一个节点（`layer4_half.mlp`，由 `layer4_transformer.fused_mlp` 建），fc 的输出只写 half（`linear_half_bias_relu_h16only`），relu 的掩码读这份 half；`HALF_DC`（要 `FUSE_MLP`）：dc = g·W_outᵀ 在 `matmul2d` 的 epilogue 里套掩码、只写 half（`matmul_half_nt_relu16_h16only`），fc 的 bias 梯度由这份 half 按列求和（`column_sum_h16*`）；`HALF_DQKV`（要 `FUSE_ATTENTION`）：dV、dQ、dK 只写 half（`attention_tn_h16only`、`attention_nn_h16only`），q、k、v 的 bias 梯度一次 launch 由 half 求和。要守的几条：
  - 数值上差的正好三处，别的都逐位相同（逐个参数核过）：softmax 反向的 y 舍入成 half（只开 `HALF_P` 时变的是最后一块的 q、k 两路及更上游）；relu 掩码按 half(y) > 0（只在 0 < y ≤ 2⁻²⁵ 时不同，M、L 初始化时一步就有 2、3 格）；fc、q、k、v 的 bias 梯度由舍入成 half 的梯度求和。四个开关都不改前向：训练第一步的 loss 逐位相同，之后参数不同才分开（随机数据 200 步里每步 loss 差 ≤ 2.4e-5）。
  - `HALF_P`、`FUSE_MLP` 在建图时读、被反向闭包捕获（建图之后再改开关不会读到没写的 P，有测试钉住）；`HALF_DQKV`、`HALF_DC` 在反向时读。
  - MLP 节点的规矩照注意力节点：parents 去重后按 (residual,) h、W1、b1、W2、b2；梯度先给 residual、W2、b2，再给 h、W1、b1；`hints == "always"`；1/S 的并法一样。
  - `HALF_P` 让 q、k 的梯度误差比别处大：y 舍入后每行和不再是 1，dS 每行和不再是 0，经 K、h 的公共分量放大。真实语料上 q、k 参数的 ‖Δ‖/‖g‖ 最大约 3.5e-3，其余中位约 5e-4；随机数据训练 100 步后（模型什么都没学到，q、k 的真梯度几乎全是相消剩下的）到 0.3（M）、0.18（L）。不是实现错误（和「主机上把 y 舍成 half 的不合并参照」逐位相同）。要 y 逐位不变，得像 FlashAttention 那样反向现算 P，没试。
  - 下溢不能写「没有问题」：真实语料上（M，第 0、500、2000 步）非零值舍成 0 的最多 1.2e-3、落进 half 非规格化区的最多 6%；随机数据训练 100 步后 L 的 dQ 有 15.6% 舍成 0。这些 half 本来就是 dW、dx 用的那一份（第 4 版起），新多出来的读者只有 bias 的按列求和。
  - **大配置最后的验证 loss 本身有 ±0.006 左右的轨迹噪声**（6000 步，后段过拟合）：开关不变、只换 `SPLIT_K`（1、2、4、8、16，只改加法顺序），整个验证集上的 loss 在 1.1242 到 1.1366 之间（除 `HALF_DC` 外全开）、1.1295 到 1.1340 之间（全开）。「和上一版差 0.005 以内」在大配置上比噪声还紧，别拿单次的差当证据。默认配置（3000 步，没有过拟合段）各种开关组合都在 1.2187 到 1.2213。
  - `HALF_DC` 的疑点（查过，没有证据）：子 agent 的 12 次大配置运行里，带 `HALF_DC` 的 4 次都比不带的 8 次高（平均 1.1332 对 1.1290）。主会话补了成对实验（全开 对 除 `HALF_DC` 外全开，`SPLIT_K` = 1、2、4、8、16 各一对）：差是 +0.0022、+0.0055、+0.0007、+0.0081、−0.0071，平均 +0.0019，标准误约 0.0026，和 0 分不开。所以默认开着。以后再怀疑哪个开关，照这个办法多配几对，别看单次。
  - 只写 half 的 epilogue 经 `cooperative_tensor` 逐格写，单位字节比 `matmul2d` 直接写 float 张量慢：L 上 `attention_tn_h16only` 写的字节少一半，用时 3.01 ms，原来的 `attention_tn` 是 2.77 ms。所以 `HALF_DC`、`HALF_DQKV` 省的时间比省的字节少。
  - 各项的收益（步/秒，S / M / L，isolate 关，子 agent 量的；全关 397.9 / 111.5 / 15.41）：只开 `HALF_P` 405.4 / 115.4 / 15.74；只开 `FUSE_MLP` 411.8 / 118.0 / 15.79；`FUSE_MLP` 加 `HALF_DC` 416.2 / 120.6 / 16.08；只开 `HALF_DQKV` 400.0 / 113.3 / 15.97；除 `HALF_DC` 外全开 421.5 / 124.1 / 16.68；全开 425.3 / 127.2 / 17.02（主会话复测：改动前 392.7 / 111.3 / 15.42，除 `HALF_DC` 外全开 418.6 / 124.2 / 16.67，全开 421.3 / 127.2 / 17.00）。L 每步绑定字节：`HALF_P` 少 0.906 GB，`FUSE_MLP` 少 0.906，再加 `HALF_DC` 再少 0.906，`HALF_DQKV` 少 0.679；GPU 忙 65.3 → 59.4 ms（子 agent 量的）。
  - 没做的一项：half 模式下 LayerNorm 不写没人读的 float y。L 上省的上限约 1.1 ms（2%），在调度噪声里；要做得改 `Tensor` 的约定（允许「只有 half 副本的结果」）。
  - 改坏测试 34 处，全跑了：31 处一跑就抓到，2 处补了测试之后抓到（MLP 节点 parents 把 residual 排到最后、ln2 不写 half 副本），1 处是等价改法（MLP 节点不把 1/S 并进去：最后照样补乘一次，逐位相同）。
  - 没核的对照（注释里照实写了）：FlashAttention「不存 P、反向现算」没对着论文核；`__half2float` / `__float2half` 两个名字没对着 cuda_fp16.h 核；autocast 里「float32 表里的运算输出 float32」是推出来的，文档没明说。
- 还能接着做、没做的：`layernorm_forward_h16`、`layernorm_backward_dx_res` 都是一个线程管一行、顺着列读，读不连续（S 合计 0.40 ms、L 约 6.8 ms），可以借 `FUSE_SCORES` 的办法（先合并读进 threadgroup 内存，再按原顺序加）保持逐位相同；half 模式下 LayerNorm 的 float y 写了没人读（ln1、ln2、ln_f，L 每步约 0.33 GB；第 7 版量过，上限约 2%，没做，见上一条）；dW 的 `matmul_half_tn` 仍是 L 最大的一项（38 次、13.3 ms、21%），q、k、v 三个 dW 共用 h16，可以合成一批；`attention_softmax` 在 T 短时的效率；`bias.metal` 的 `column_sum`（非 half 路径）也能改成一次读 16 行。行数（第 7 版之后）：混合精度的三个文件 1,307 + 615 + 690 行，整个 `opencuda/` 约 6,930 行，kernel 文件 20 个。

## CUDA 方言垫片的已知约束（改设计前先看）

- `layer1_cuda_dialect.translate()` 把一个写成文档的受限 CUDA C++ 子集翻成 MSL，第 2 层的 `compile_cuda()` 调它（上层调下层，允许）。它不是兼容层。承诺是：超出子集就报清楚的错，绝不悄悄翻出意思不同的代码。
- 检查是对去掉注释后的文字逐词扫描。任何能在扫描之后把字拼起来的机制都必须拒绝：`#`、`##`、二合字母、`#define` 以外的行尾续行、注释里行尾的反斜杠、三连符。加新规则前先想有没有新的拼接途径。
- 译文开头不许改回 `using namespace metal`：MSL 的同名函数会抢走用户函数的重载（复核时实测过 `sign`、`clamp`）。新增改名规则加进 `_MATH`；译文里垫片新写出的名字都要加进 `_RESERVED`。
- 内置变量 `threadIdx`、`blockIdx`、`blockDim`、`gridDim` 翻成同名的 `uint3` kernel 参数，只声明用到的。`blockDim` 对应 `threads_per_threadgroup`，前提是第 2 层只用 `dispatchThreadgroups`。指针一律当成 device 指针。
- 两边确实不同、所以拒绝的例子：不带 f 的小数常量（CUDA 是 double）、`max` / `min`（NaN 行为）、`sizeof(uint3)`（MSL 是 16 字节，CUDA 是 12）、`assert`（Metal 上是空操作）、三连符（本机 Metal 编译器会替换，CUDA 不支持）。
- 「已知不保证」写在垫片的 docstring 里：数学函数精度和非规格化数、C++ 未定义行为、`long` 的位宽、用户给 CUDA 数学函数名加的重载。
- 每个 kernel 文件头部的「等价的 CUDA 写法」现在有测试依赖：标记行是「等价的 CUDA 写法」，代码行是 `//` 后跟三个空格。测试把它们抽出来翻译、在 GPU 上运行，和手写的 MSL kernel 逐位比较（16 个文件、31 个 kernel）。新增或改 kernel 时，注释里的 kernel 名、参数顺序、哪些是指针、`<<<>>>` 那一行都要和 MSL 一致，并更新 `tests/test_cuda_dialect.py` 里的 `SIZES`、`BORROWED_LAUNCH` 或 `SKIPPED`，否则 `test_every_file_runs_or_is_skipped` 会失败。
- 这些 CUDA 写法从没被 nvcc 编译过，也没在 NVIDIA 硬件上跑过。任何文档都要写明这一点。
- 已知限制（2026-12-03 发现，已写进垫片 docstring 和 README）：按值传入的标量参数翻成了 `constant T&`，所以在 kernel 里给它赋值（`a *= 2.0f`、`n--`，CUDA 里合法）会被 Metal 编译器报 const 错误，行号是对的。给指针参数重新赋值（`x += ...`）没问题，实测算对。
- 另外两个示例（2026-12-03 加）：`examples/mandelbrot.py` 用 CUDA 写法画 Mandelbrot，`examples/words.py` 用 `/usr/share/dict/words` 训练字符级造词 MLP。输出在 `examples/out/`，不进 git。
- 垫片认八个数学函数：exp、log、sqrt、fabs、fmax、fmin、sin、cos（sin、cos 是 2026-12-03 为 CartPole 加的）。

## GPT 的已知约束（改设计前先看）

- 结构：字符级、只有解码器；pre-LN、ReLU、没有 dropout、输出层不和词嵌入共享权重。激活一律是二维 `[B·T, C]`，batch 大小显式传给需要它的运算。
- 嵌入没有新 kernel：词嵌入是 one-hot 乘表（one-hot 在主机上建，每次前向多一个同步点），位置嵌入复用 `add_bias`。位置表只有序列长度等于 context 时能求梯度。
- `bmm` 的转置用步长表示（行步长、列步长），不搬数据。`causal_softmax` 用 `r % cols` 定位，前提是打分矩阵是方阵；被遮住的格子写精确的 0，所以反向里的掩码判断其实是多余的。
- LayerNorm：ε 写死 1e-5；方差分两遍算（一遍公式的误差大两个数量级）；dγ、dβ 不在 kernel 里累加，交给 `column_sum`，所以没有数据竞争。
- AdamW 照 `torch.optim.AdamW` 的公式；weight decay 作用在全部参数上（含 LayerNorm 和 bias，nanoGPT 不这样）；每个参数各记步数；step 之后 `.grad` 设成 None。第 6 版起默认一次 launch 更新最多 7 个参数（`layer4_transformer.FUSE_ADAMW`、`adamw_multi.metal`，7 × 4 块 buffer 加 1 个结构体共 29 个槽，上限 31），和每个参数一次**逐位相同**：kernel 里那五句必须照抄 `adamw.metal`（改坏测试证实拆成两句就不逐位相同）；不满 7 个时空槽重复绑最后一个参数的 buffer；同一块 buffer 在一组里又读又写（两个 Tensor 共用一块 buffer）时拆成两次 launch 保住先后。S 54 → 8 次，M 70 → 10，L 102 → 15。
- key 那个 Linear 的 bias 梯度在数学上恒为 0，整个 GPT 的对拍测试对它单独处理。
- 测试的规矩：第 3 层的函数要用超过一个 block 的尺寸测（`test_layer3_grids_cover_every_row`），否则 grid 算错测不出来；泄漏测试要包含「建图但不 backward」的情况，否则反向闭包的引用环测不出来（核心课 `test_autograd` 的泄漏测试有同样的盲点，还没补）。
- 方言测试的登记：所有尺寸之积决定 buffer 长度，uint 标量不能取 0；新的 float 标量名要登记进 `FLOATS`；一维 kernel 的集合被 `test_one_d_kernels_also_run_with_block_96` 钉住；同一个 .metal 里的 `dim3 x(...);` 会被所有 kernel 共用，新文件的 grid 写在 `<<<>>>` 里。
- 训练逐位可复现：同样的命令跑两次，loss 和生成的文字完全相同。
- `examples/tiny_gpt.py` 给了 `--text` 就只读那个文件，不存在就报错；不给时先找 `data/tinyshakespeare.txt`，再退到 zsh 手册。脚本不保存中途最好的权重。
- 存取权重（2026-12-03 晚，用户问「每次都要自己训练吗，不会保存权重吗」之后加的）：`save_gpt` / `load_gpt` 在 `layer4_transformer.py`。文件是一个 .npz：`config`（vocab、context、width、heads、layers）、`chars`（字符表的码点，uint32）、`p0…pN`（按 `parameters()` 的顺序），不含优化器状态。写的时候传文件对象，传路径 numpy 会自己补 `.npz`。脚本训练完默认存到 `examples/out/tiny_gpt.npz`（每次训练覆盖；`--save` 换路径）；`--load` 跳过训练直接生成，`--prompt` 给开头（有字符表之外的字符就报错，训练前就查），`--seed` 换抽样种子。不带新参数时，脚本的输出除了多一行「权重存到…」之外和以前逐位相同；读回权重后生成的文字和训练完直接生成的逐字节相同（实测过）。
- 2026-12-04 的数字（M5 Max，`data/philosophy.txt`，验证 loss 单位 nat，默认 `--matmul half`）：默认配置（3 层、宽 128、上下文 64，62 万参数）3000 步 37.7 秒（每秒 79.7 步），1.2206；大配置（4 层、宽 192、上下文 128，184 万参数）6000 步 113.3 秒（每秒 53.0 步），1.1292，约 4000 步后过拟合（固定那一段上第 4000 步 1.1844，第 6000 步 1.2062）。同样的命令加 `--matmul mpp`：默认配置 34.4 秒、1.2202，大配置 208.7 秒、1.1298；`--matmul naive`：默认配置 88.7 秒、1.2202。half 跑两次输出逐字节相同（第 7 版之后的 half 是 1.2206 和 1.1323，见性能迭代一节）。三条计数基线：均匀 4.39、看前 1 个字符 2.35、看前 3 个字符 1.57。2026-12-03 的旧数字（全程 `naive`、旧 `column_sum`）是 101 秒、1.2218 和 847 秒、1.1311。
- `tiny_gpt.py` 的 `--matmul` 只管训练和训练中的评估；开头那行配置现在总会打印「矩阵乘用 …」。训练时别忘了默认会覆盖 `examples/out/tiny_gpt.npz`（用户自己存的权重在那里），量数字时带 `--save ""`。
- 文档里的 CUDA / PyTorch 对照 2026-12-03 对着官方文档核过。有两条是从文档的定义推出来的、不是原话：`cudnnTransformTensor` 当换轴用，`cudnnSoftmaxBackward` 取 alpha = scale。

## 强化学习（CartPole）的已知约束（改设计前先看）

- 文件：第 1 层 `opencuda/layer1_kernels/cartpole.metal`（`cartpole_step`）、`reinforce.metal`（`sample_actions`、`greedy_actions`、`discounted_returns`、`center_returns`、`weighted_xent_forward` / `backward`）；第 3 层 `opencuda/layer3_rl.py`；第 4 层 `opencuda/layer4_rl.py`；示例 `examples/cartpole.py`；测试 `tests/test_rl.py`。
- 算法是最简单的 REINFORCE：整局采样、不截断、不自动重置；已结束的环境停着不动、奖励记 0；没有 critic、PPO、GAE。
- 布局：obs、actions、rewards、随机数一律按环境排 `[N, T]`，第 i 个环境第 t 步在 i·T+t。换成时间优先会悄悄算错。rewards 兼当「这一步算数」的掩码，这只对 CartPole 成立。done 是 0/1 的 float。
- `center_returns`（减基线）必须先减这一列的最大值再求平均。不能改回「`column_sum` 直接相加再除」：float32 的舍入误差会给每一列加一个 1e-3 量级的共同偏移，整批都走满时信号是 0，噪声被归一化放大成 O(1) 的假梯度。钉住它的测试是 `test_center_returns_when_almost_every_episode_is_full` 和 `test_all_full_batch_gives_zero_gradient`。
- 整批回报都一样时，loss 和梯度逐位为 0，但 AdamW 仍会按动量走一步（PyTorch 的 Adam 也这样）。
- 主机只生成随机数（必须直接生成 float32，一次上传）和读回几个求和结果；采样是逆 CDF，精度只有 24 位。
- `rollout` 要求策略网络输出 `(n, 2)` 的 logits。损失图对全部 n·steps 行做前向，4096 × 500 时约 1.6 GB 显存；反向约占一次更新的 80%。kernel 用 uint 做下标，要求 4·n·steps < 2³²，代码里没检查。
- 物理 2026-12-03 对着 Gymnasium main 分支的 CartPole-v1 源码逐项核对过（常数、公式、欧拉积分顺序、结束条件、奖励、初始分布、500 步上限都一致），但没有和它的输出对拍（本机没装）。全程 float32，边界上 `2.4f` 和 float64 的 2.4 本来就不同。
- 方言测试的登记：`cartpole_step` 的 t 要让输入的第 5、7 格（越界动作）落在被读到的那一列；方言测试的输入在 [−1, 1]，走不到出界线，那条线由 `test_cartpole_cuda_comment_reaches_both_limits` 覆盖。读 uint 指针的 kernel 必须在尺寸表里带 `classes`。`tests/test_rl.py` 从 `test_cuda_dialect` import 了 `cuda_snippet`、`device_part`。
- shader 校验下 `currentAllocatedSize` 会上下跳 4 MB 左右，泄漏测试的显存断言可能偶发失败，那是校验层自己在分配内存，看 DeviceBuffer 的个数。
- 2026-12-03 的数字（M5 Max，默认配置：4096 个环境、网络 4 → 64 → 2、AdamW lr 0.01、γ 0.99、60 次更新、种子 0）：第 30 次更新平均每局 476.0 步，首次超过 475；第 60 次 499.9；评估贪心 500.00（4096/4096 局走满）、采样 499.99（4094/4096）。种子 1、2 在第 39、36 次更新过 475。用时：复核时 53 秒，之后三次 62 到 77 秒（其中两次开跑前 GPU 上有约 11% 的其他负载），原因没查明，对外写「约一分钟」。训练逐位可复现。
- 2026-12-04 `column_sum` 改成分段求和之后（求和顺序变了）：第 30 次更新 476.2 步，仍是首次超过 475；第 60 次 499.9；贪心 500.00（4096/4096）；采样 499.97（4095/4096）。用时 45 秒左右（三次都是 45.0 到 45.1 秒）。种子 1、2 没有重跑。
- 2026-12-04 示例的矩阵乘默认改成 `mpp`（`--matmul`，`half` 不给选：两百万行上的梯度下溢没验证过）：训练 42.8 秒 → 12.4 秒（种子 1、2 是 12.5、12.6）。种子 0 的完整输出和 `naive` 逐行相同（除计时），种子 1、2 打印的数字也和上面记的一样。慢的原因是反向的 dW = Aᵀ·dC（K = 2,048,000），naive 一个线程顺着加两百万项。库的默认后端没变，`tests/test_rl.py` 仍在 naive 下跑。

## 性能迭代（2026-12-04 起；做下一版前先看）

目标见「硬规矩」：不断提升性能，一版一版做，每版量速度，正确性不让步，验证通过后本地 commit。**这一轮到第 7 版为止**（2026-12-05 用户原话大意：跑完第七版就差不多停了，整理一下过去几个版本的迭代速度，不然永远跑不完）。再开下一版要用户说；下面「还没做的」只是记录。

**量法。** M5 Max，batch 64，随机数据，同一进程里各模式交替量、取每步墙钟的中位数，跑前 `pgrep` 查游戏。三个配置：S = 上下文 64 / 宽 128 / 4 头 / 3 层（62 万参数），M = 128 / 192 / 6 / 4（184 万），L = 256 / 384 / 6 / 6（1,081 万）。脚本在当时会话的 scratchpad 里（app 退出会清空），要重量就照这个量法重写；每版都同时量「改动前」作对照，不要拿表里的旧数直接比。

**各版结果**（half 后端的步/秒；CartPole 是示例默认配置 60 次更新的训练用时）：

| 版本 | S | M | L | CartPole | 测试 | 做了什么 |
|---|---|---|---|---|---|---|
| 起点 `b9b59be` | 82.1 | 50.3 到 51.7 | 9.19 | 45.3 秒 | 917 | |
| 1 | 168.3 | 55.4 | 9.43 | 42.2 秒 | 941 | 第 2 层攒 command buffer（16 次一交，≥ 16 MB 的立刻交）、launch 的参数处理精简、`_reap` 只看表头；GPT 示例标签在前向之前上传并打开 `set_isolate_large` |
| 2 | 同上 | 同上 | 同上 | 12.4 秒 | 941 | CartPole 示例的矩阵乘默认改成 mpp（输出和 naive 逐行相同） |
| 3 | 218.0 | 73.6 | 10.68 | 12.3 秒 | 1,115 | half 路径：权重梯度拆 K（8 段，输出 ≤ 48 块才拆）；Linear 的 epilogue（bias、残差、relu 并进矩阵乘，fc 顺手写 half 副本）。同一进程里的改动前是 174.5 / 58.8 / 9.65 |
| 4 | 275.8 | 90.8 | 11.98 | 12.4 秒 | 1,267 | half 路径的反向少搬字节：六处合并（见混合精度一节），和改动前逐位相同，三个示例和两条真实语料的输出逐字不变；GPT 示例不再打开 `set_isolate_large`（开着是 274.8 / 92.8 / 11.67）。同一进程里的改动前是 217.7 / 73.0 / 10.84 |
| 5 | 325.4 | 111.1 | 15.51 | 12.3 秒 | 1,407 | half 路径的注意力合成一个节点：不拆头并头、打分并进 softmax、LayerNorm 顺手写 half 副本（见混合精度一节），和改动前逐位相同，三个示例和两条真实语料的输出逐字不变（开着 isolate 是 320.8 / 111.6 / 15.79）。同一进程里的改动前是 274.5 / 90.5 / 11.93 |
| 6 | 392.0 | 107.9 | 14.83 | 12.9 秒 | 1,632 | 少发 launch（S 每步 232 → 138 次）：按列求和一次 launch 做完、AdamW 7 个参数一组、注意力节点反向的几处合并、主机端每次 launch 的开销（见混合精度一节），和改动前逐位相同，示例输出逐字不变。同一进程里的改动前是 331.6 / 107.1 / 14.92：M、L 持平；这一晚后段机器整体比量第 5 版时慢 3% 到 4%（同一份第 5 版代码 111.1 → 107.1、15.51 → 14.92，原因没查，子 agent 看到后台 GPU 占用 6% 到 43%），所以这一行别和上一行直接比 |
| 7 | 421.3 | 127.2 | 17.00 | 12.6 秒 | 2,029 | half 路径几块中间量只存 half（softmax 权重、fc 的输出、dc、dV / dQ / dK），MLP 合成一个节点（见混合精度一节）。**不逐位相同**（多三处 half 舍入）；四个开关全关时和第 6 版逐位相同，mpp、naive、MNIST、CartPole 的输出逐字不变（开着 isolate 是 421.6 / 128.5 / 17.20）。同一进程里的改动前是 392.7 / 111.3 / 15.42 |

第 1 版的其他数字：mpp 后端 S 87.2 → 108.4，M、L 不变（28.1、3.65）；生成 2000 个字符 4.8 → 2.6 秒；MNIST 训练 0.8 → 0.5 秒；小 kernel 每次 launch 的主机开销 19.5 → 5.05 µs。攒不攒不改变任何数值：三个示例和 9 个速度配置的输出，改动前、n = 1、n = 16 逐字相同。

**时间花在哪**（2026-12-04，Mythos 5.2 子 agent 在起点版本上逐 kernel 量的）：

- S 是主机受限：每步 437 次 launch，每次约 24 µs，GPU 只忙一半。第 1 版之后 S 也变成 GPU 受限（墙钟 5.9 ms，GPU 忙 5.3 ms），再往下要两头一起减（减 launch 次数）。
- M、L 是 GPU 受限，而且卡在内存带宽不在算力。L 每步绑定的 buffer 合计约 34 GB；GPU 实测带宽平台约 410 GB/s（64 MB 以上的 fill / copy / add / to_half 都在 396 到 413），光搬这些字节就要 83 ms，一步是 106 ms。要更快只能少搬字节，实现时把「每步绑定字节」当指标盯着。
- L 的 GPU 时间：矩阵乘 40.6%，逐元素 16.5%，half 转换 14.0%，softmax 8.3%，column_sum 7.6%，LayerNorm 6.9%，permute 4.6%。
- half 矩阵乘在实际形状上：形状好的 Linear 46 到 49 TFLOP/s，K = 1536 的 29 到 33（原因没查明），注意力的三个 bmm 只有 6.7 到 9.4（显式的 T×T float 矩阵每块 100 MB，内存受限）。
- 上限估计（步/秒）：按现在的拆法、字节数不变，M 71、L 12.0；激活改 half 存加注意力融合，L 约 15 到 20（把握低）；只算矩阵乘，S 约 1,100、M 约 190、L 23.6。nanoGPT 同等大小在 A100 上 ≥ 28，按这些数看不到追平的路径。
- CartPole：一次更新 742 ms，其中反向的 5 次 naive 矩阵乘占 596 ms（K = 2,048,000）；rollout 90 ms、3,504 次 launch，主机受限。

**还没做的**（按预计收益排；「原型」是那个子 agent 在进程内打补丁量的，「估」没有端到端数字）：

4. bias 梯度并进 dW：输入的 half 副本多带一列 1。估 L +4%，M 约 +10%（起点版本上估的，要重估）。bias 梯度会改由舍入成 half 的梯度算；第 7 版之后 fc、q、k、v 的 bias 梯度已经是这样算的，数值上的顾虑没有了，剩下的收益只是少一次按列求和。
9. 激活改用 half 存：估 L 到 15 到 20，大改。第 5 版做了注意力里面的那部分（q、k、v、P·V、dO、dS 只存 half），L 到了 15.5；第 7 版又做了 softmax 权重、MLP 里面的（fc 的输出、dc）和 dV / dQ / dK，L 到了 17.0；剩下的是块与块之间的残差流和 LayerNorm 的 float 输出。
11. 反向现算 softmax 权重（像 FlashAttention 那样不存 P）：反向的 y 可以和 float 的 P 逐位相同，`HALF_P` 那点 q、k 的误差就没有了；代价是反向多算一遍 Q·Kᵀ。没试。
12. 只写 half 的 epilogue 的效率（`cooperative_tensor` 逐格写比 `matmul2d` 直接写张量慢，见混合精度一节）。没试。
10. CartPole 用 half：原型（half + 拆 K + 攒批）一次更新 144 ms，mpp 是约 200 ms；要先验证两百万行上的梯度下溢。

**试过、判断不值得做的：** 换 tile 形状或 SIMD-group 数（只有 K = 1536 的形状快 20% 到 25%，折合 L 1.4%）；column_sum 一次发射（大形状慢 2.5 到 2.9 倍）；并发 encoder 加 barrier（不比串行快）；按在途个数自适应提交；一次攒 64 或 256 次；改分配器（预热后新分配为 0）；词嵌入改查表；untracked 资源。（「AdamW 合成一次发射」原来也在这里，那是起点版本上的结论；第 6 版 S 受发射次数限制时重做了，7 个参数一组，S 单项 +6%。）

第 3 版之后每步绑定字节 S 1.13、M 5.00、L 29.2 GB（起点 1.31 / 5.74 / 34.07），launch 次数 426 / 554 / 798。真实语料（half）：默认配置 3000 步 13.8 秒、验证 loss 1.2193（起点 37.7 秒、1.2206）；128 / 192 / 6 / 4 的 6000 步 81.7 秒、1.1285（起点 113.3 秒、1.1292）。

第 4 版之后：每步绑定 S 0.949、M 4.279、L 24.95 GB，launch 311 / 404 / 590，GPU 忙 2.55 / 10.4 / 82.6 ms（S 又回到主机受限）。真实语料：默认配置 3000 步 11.2 秒、1.2193；128 / 192 / 6 / 4 的 6000 步 66.4 秒、1.1285（开着 isolate 时 65.0 秒）。L 的 GPU 时间（84 ms，独占归因）：dW 的矩阵乘 `matmul_half_tn` 23%，`float_to_half` 12%（95 次里 82 次在前向），`matmul_half_nt` 11%，`permute0213` 7%，Linear 前向三种 14%，softmax 前后向 7%，LayerNorm 前后向 9%。下一步是注意力那条路（permute、转 half、softmax）。

第 5 版之后：每步绑定 S 0.651、M 2.737、L 15.72 GB，launch 232 / 299 / 433，GPU 忙 2.31 / 8.41 / 63.4 ms（GPU 忙是子 agent 量的）。真实语料：默认配置 3000 步 9.2 秒（每秒 325.8 步）、1.2193；128 / 192 / 6 / 4 的 6000 步 54.1 秒（每秒 110.9 步）、1.1285。L 的 GPU 时间（63.9 ms，独占归因，子 agent 量的）：`matmul_half_tn` 13.3 ms（21%），`matmul_half_nt` 4.5，`attention_softmax` 4.5，`attention_softmax_backward` 3.6，`column_sum_scale` 2.8，`layernorm_forward_h16` 2.7，`attention_tn` 2.5，`matmul_half_nt_sum3` 2.2，`linear_half_bias_h16only_x3` 2.2，`float_to_half` 1.8（95 次 → 16 次），`permute0213` 没有了。L 现在是 15.5 步/秒，nanoGPT 同等大小在 A100 上 ≥ 28，差距从起点的约 3 倍缩到约 1.8 倍（A100 那个数是下限）。

第 6 版之后：每步 launch 138 / 211 / 304，绑定字节不变。真实语料：默认配置 3000 步 7.7 秒（每秒 390.1 步）、1.2193；128 / 192 / 6 / 4 的 6000 步 55.6 秒（每秒 107.8 步，机器比量第 5 版时慢，见表里的说明）、1.1285。MNIST 训练 0.5 秒不变。

第 7 版之后：每步 launch 不变（138 / 211 / 304），绑定 S 0.528、M 2.171、L 12.32 GB（重复绑定也算的话 0.531 / 2.184 / 12.40），L 的 GPU 忙 59.4 ms；峰值显存（活着的 buffer，子 agent 量的）S 133.8 → 91.9 MB，M 562.5 → 350.8，L 3,190 → 1,958。真实语料：默认配置 3000 步 7.2 秒（每秒 419.6 步）、1.2206（上一版 1.2193）；128 / 192 / 6 / 4 的 6000 步 47.3 秒（每秒 126.8 步）、1.1323（上一版 1.1285；这个数的轨迹噪声约 ±0.006，见混合精度一节）。同一条命令跑两次逐字相同，和子 agent 在另一个进程里跑的也逐字相同。MNIST 0.5 秒，CartPole 12.6 秒。

**收尾重量（2026-12-05，第 7 版提交之后）。** 起点到第 7 版每个 commit 的 `opencuda/` 用 `git archive` 导出、改个包名，7 个包放进同一个进程轮着量 5 轮（量法同上，isolate 关），步/秒 S / M / L，括号里是相对起点的倍数：

| 版本 | S | M | L |
|---|---|---|---|
| 起点 `b9b59be` | 83.2 | 54.9 | 9.45 |
| 1 `449c9ae` | 175.3（2.11） | 56.8（1.03） | 9.25（0.98） |
| 3 `c49360b` | 219.8（2.64） | 70.1（1.28） | 10.60（1.12） |
| 4 `6778527` | 270.6（3.25） | 90.8（1.65） | 11.97（1.27） |
| 5 `8da7a38` | 323.2（3.88） | 111.2（2.03） | 15.45（1.63） |
| 6 `d719203` | 397.7（4.78） | 111.8（2.04） | 15.38（1.63） |
| 7 `51225cd` | 424.6（5.10） | 127.6（2.32） | 16.97（1.80） |

和上面那张表里各版当时量的数对得上（差 3% 以内；第 6 版那行当晚偏低）。同一次收尾还量了：现在的代码三个后端 naive 36.7 / 7.81 / 0.74、mpp 114.8 / 29.2 / 3.66、half 419.7 / 127.5 / 16.91；真实语料默认配置 3000 步 mpp 26.1 秒（1.2202）、naive 81.6 秒（1.2202），大配置 6000 步 mpp 204.9 秒（1.1298），float32 路径的 loss 和迭代之前一样；CartPole 种子 0（两次）、1、2 都是 12.2 秒，打印的数字和以前一样；MNIST 0.5 秒；矩阵乘阶梯只抽查了 N = 2048 的三级（naive 1,108、mpp 12,301、mpp_half 32,634 GFLOP/s，README 是 1,107 / 12,306 / 32,581），没有重跑整张表、没有重画图。L 现在 17.0 步/秒，nanoGPT 同等大小在 A100 上 ≥ 28，差距约 1.65 倍（起点约 3 倍）。

**量法的坑：标签要在前向之前上传。** `Tensor.from_numpy` 是同步点，写成 `cross_entropy(model(x), Tensor.from_numpy(y))`（先前向、后上传）时 S 只有 375 步/秒（慢 12%）、M 123.5、L 16.82。`examples/tiny_gpt.py` 第 1 版起就是先上传；自己写量速度的脚本别踩。

**README 的速度数字** 2026-12-05 收尾时统一刷新过（脚本从日志里读数再替换，不手抄）：GPT 的结果和两段生成的文字、训练速度两张表（三个后端、七轮优化）、和 nanoGPT 的对比、CartPole 和 MNIST 的用时、测试数（2029）、kernel 文件数（20）、方言测试跳过的文件数（4）。没刷新的：生成 2,000 个字符的用时（README 里写明了是旧数，没有重量）、矩阵乘阶梯那一节（见上）。以后再改性能，README 这几处要跟着重量。

## 环境

- 解释器：`~/opt/anaconda3/bin/python3`（3.9.13，numpy、pyobjc-core、mlx、pytest 现成）。没经用户同意不装包、不下载。
- MNIST：`data/mnist/` 下四个 `.gz`（2026-12-03 从 `ossci-datasets.s3.amazonaws.com/mnist` 下载，MD5 与 torchvision 公布的一致；`data/` 不进 git）。`~/torch_data/mnist/raw/` 里那份是没下完的坏文件，别用。读这些文件的 Python 命令加 `-I`，只用 `gzip` + `np.frombuffer` 解析。
- 语料（都在 `data/`，不进 git）：`philosophy.txt` 是 2026-12-03 经用户同意从 MIT Internet Classics Archive（classics.mit.edu）下载的 5 个文件清理合并成的：柏拉图《理想国》《法律篇》（Jowett 译），亚里士多德《尼各马可伦理学》《形而上学》（Ross 译）、《诗学》（Butcher 译）。原件在 `data/philosophy_raw/`。每部作品的最后 10% 排在文件末尾，所以脚本按连续一段切出的验证集各部都有。译文是公版，但网站对自己的排版声明了版权，文件不进仓库。`zsh_manual.txt` 是 `man zshall | col -b` 的输出，内容取决于生成时的 locale。
- 跑测试：`python3 -m pytest tests -q`，单进程。加 `MTL_DEBUG_LAYER=1` 再跑一遍是一次便宜的 Metal API 校验。
- 跑 GPU 重负载（基准、阶梯图）前先 `pgrep` 游戏进程并问用户；小测试不用。
- 用户没说就不 commit、不 push。例外（2026-12-04 用户同意，只管这一轮性能迭代）：性能优化每一版验证通过后直接本地 commit；push 仍然要用户说了才做。这一轮 2026-12-05 做到第 7 版加收尾为止，之后回到「用户没说就不 commit」。

## 路线

1. 运行时（第 2 层）+ 首批 kernel（第 1 层）——已完成（2026-12-02）
2. autograd（第 4 层）+ MNIST 小网络训练——已完成（2026-12-03，283 个测试，1 个 epoch 96.12%）
3. 矩阵乘阶梯（第 3 层）：朴素 → 线程组共享内存分块 → 寄存器分块 → `simdgroup_matrix` → Metal 4 `matmul2d`（float、half）——已完成（2026-12-03，423 个测试）
4. CUDA 方言垫片（第 1 层收尾）+ README 写成教程——已完成（2026-12-03，568 个测试；`README.md` 是英文，`README.zh.md` 是中文，两版内容要保持一致）
5. 小 GPT：批量矩阵乘、因果 softmax、LayerNorm、AdamW——已完成（2026-12-03，721 个测试）
6. 强化学习：GPU 上并行的 CartPole 环境加 REINFORCE——已完成（2026-12-03，808 个测试）
7. 去掉「课」的框架（用户要求）：示例文件名去课号、`playground/` 并进 `examples/`，README 按开源项目重组——已完成（2026-12-03）
8. GPT 存取权重：训练一次之后直接加载、给开头续写——已完成（2026-12-03，811 个测试）
9. 训练提速：`column_sum` 分段求和、混合精度（half 的 `matmul2d`，推断用上 Neural Accelerator）、第 2 层的缓存分配器——已完成（2026-12-04，917 个测试；实现和独立复核由 Opus 5.5 子 agent 做，复核提的 8 条里改了 7 条，「分配失败先清缓存再重试」没做）
10. 性能迭代七版（见「性能迭代」一节）——已完成（2026-12-05，2,029 个测试；half 后端 S / M / L 是起点的 5.10 / 2.32 / 1.80 倍；用户说到第 7 版为止）

2026-12-03 用户同意以 MIT 许可证公开，仓库是 `github.com/Justaboringname/OpenCUDA`（分支 `main`；2026-12-03 晚从 `open-cuda` 改名，旧地址会跳转）。横幅里的名字在 `assets/build/gen.py` 顶部的常量里。推送前照例扫一遍个人信息；之后的 commit 和 push 仍然要用户说了才做。对外的数字（2026-12-05，性能迭代收尾之后）：kernel 文件 20 个，方言测试覆盖 16 个文件 31 个 kernel（跳过 4 个文件：`matmul_simdgroup.metal`、`matmul_mpp.metal`、`adamw_multi.metal`、`half.metal`），测试 2,029 个。第 9 项的改动 2026-12-04 已提交并推送（`b9b59be`，917 个测试），之后性能迭代的提交（第 1 到 7 版加收尾，共 9 个）2026-12-05 用户说「推送」之后一起推了（到 `63e804c`）；再往后的 commit 和 push 仍然要用户说了才做。
