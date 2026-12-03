<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" width="100%" alt="Open CUDA, a teaching project on Metal: CUDA's four layers, each built tiny, on the Apple GPU, wired top to bottom, and it trains MNIST. The four layers and what CUDA calls them: 4 framework, PyTorch; 3 library, cuBLAS; 2 runtime, libcudart; 1 kernel, a __global__ function.">
</picture>

<br>

[![License: MIT](https://img.shields.io/badge/license-MIT-788c5d?style=flat-square)](LICENSE)
![Python 3.9](https://img.shields.io/badge/python-3.9-788c5d?style=flat-square)
![Dependencies: numpy, pyobjc-core](https://img.shields.io/badge/deps-numpy%20%C2%B7%20pyobjc--core-788c5d?style=flat-square)
![Tested on M5 Max, macOS 27.2.1](https://img.shields.io/badge/tested%20on-M5%20Max%20%C2%B7%20macOS%2027.2.1-788c5d?style=flat-square)
![Teaching project: CUDA ↔ Metal](https://img.shields.io/badge/teaching%20project-CUDA%20%E2%86%94%20Metal-d97757?style=flat-square)

**English** · [简体中文](README.zh.md)

</div>

Open CUDA builds a tiny version of each of the four layers of the CUDA stack (kernel, runtime, library, framework) on the Apple GPU with Metal, and wires them together until a small network trains on MNIST. On an M5 Max one epoch (one pass over the training set) takes about a second and reaches 96.12% test accuracy. It is written for people who have never written a GPU kernel: every kernel file shows the equivalent CUDA next to the Metal code, and every runtime function names the CUDA call it stands for.

The code's comments, docstrings and program output are in Chinese. This README is the English guide to them.

## What this is, and what it isn't

It is a teaching project: you read it to see what each layer of a GPU stack does. It is not a way to run CUDA programs on a Mac.

- **What it is.** About 2,400 lines of Python and Metal Shading Language (MSL, the C++-based language Metal kernels are written in), comments included, tests, examples and the benchmark not. Each layer is cut down to what training a two-layer network needs, and the code is meant to be read top to bottom.
- **What it isn't.** It is not a compatibility layer. If you want existing CUDA code to run on a Mac, look at [CuMetal](https://github.com/Lulzx/cuda-metal), which compiles supported CUDA C++ and PTX into Metal kernels, and [mvcc](https://github.com/doximity/mvcc), an nvcc-compatible compiler plus a CUDA runtime built on Metal 4. Lesson 4's shim translates a deliberately small subset of CUDA, to show how thin the difference is, not to run real programs.
- **The name.** *Open* means opened up to be read, the way you open a machine to look at its parts: each of the four layers is only a thin slice, but the slice goes all the way from top to bottom. It does not mean an open-source implementation of CUDA. The Python package is `opencuda`.
- **Trademarks.** CUDA is a trademark of NVIDIA Corporation; the name uses it only to say what this project teaches. The project is not affiliated with or endorsed by NVIDIA or Apple.

## The four layers in plain words

A GPU program has a part that runs on the GPU and a part that runs on the CPU and tells the GPU what to do. CUDA's stack has four layers. This repo builds a small version of each, and each layer only calls the one directly below it.

| Layer | In plain words | In CUDA | In this repo |
|:--|:--|:--|:--|
| **1 kernel** | The function that runs on the GPU. The GPU starts thousands of copies at once; each copy is a *thread* and uses its index to pick the element it works on. | a `__global__` function in CUDA C++ | `opencuda/layer1_kernels/*.metal`, plus the CUDA dialect shim `opencuda/layer1_cuda_dialect.py` (lesson 4) |
| **2 runtime** | CPU-side calls that reserve GPU memory, copy data in and out, launch a kernel and wait for it. | libcudart: `cudaMalloc`, `cudaMemcpy`, `kernel<<<grid, block>>>(...)`, `cudaDeviceSynchronize` | `opencuda/layer2_runtime.py` |
| **3 library** | Ready-made operations built from kernels, so the layers above never think about threads: matrix multiply, add, ReLU, sums, softmax cross-entropy. | cuBLAS (linear algebra), cuDNN (neural-network operators) | `opencuda/layer3_blas.py` |
| **4 framework** | Tensors that remember how they were computed, so `loss.backward()` can find every gradient, with layers and an optimizer on top. | PyTorch | `opencuda/layer4_autograd.py`, `opencuda/layer4_nn.py` |

`opencuda/_metal.py` is plumbing, not a layer: it is the only file that talks to Objective-C (through pyobjc-core) to reach the Metal API.

Words used in the rest of this README:

- **Thread, block, grid.** A kernel launch starts a *grid* of *blocks*. A block is a group of threads that can share fast on-chip memory and wait for each other. Metal calls a block a *threadgroup*.
- **Warp, SIMD-group.** 32 threads of a block that execute instructions together. CUDA says warp, Metal says SIMD-group. It is 32 wide on the M5 Max these numbers come from, too.
- **Global memory, shared memory.** Global memory is the large GPU memory every thread can reach (Metal: the `device` address space). Shared memory is a small on-chip memory private to one block (Metal: `threadgroup`). On Apple silicon the CPU and GPU use the same physical memory (*unified memory*), so "copying to the GPU" is an ordinary memory copy.

Rules the code keeps:

- Each layer calls only the one below it: 4 → 3 → 2 → 1.
- Nothing on the compute path uses MLX, MPS (Metal Performance Shaders), Accelerate or PyTorch. numpy only loads data on the CPU and serves as the reference in tests.
- Everything is float32, because Apple GPUs have no 64-bit floating point. float64 input gets an error that says so.

## Quick start

You need a Mac, Python with numpy and pyobjc-core, and for lesson 2 the MNIST files. Everything was tested on one machine only, so apart from the Metal 4 line, the list below says what was tested, not what is known to be the minimum.

- **Mac.** Tested only on an Apple-silicon Mac: an M5 Max (`Mac17,14`) with macOS 27.2.1. Other Macs were not tried.
- **Metal 4 for the last two ladder levels.** Levels 6 and 7 of lesson 3 compile as Metal Shading Language 4.0, which needs macOS 26.0 or later: [Apple's documentation](https://developer.apple.com/documentation/metal/mtllanguageversion/version4_0) lists it as introduced in macOS 26.0, and the macOS SDK header `MTLLibrary.h` marks `MTLLanguageVersion4_0` as `API_AVAILABLE(macos(26.0))`. Older systems were not tested.
- **Python 3.9.** Tested with 3.9.13; the code avoids newer language features. Newer Pythons were not tested.
- **Packages.** numpy (tested 2.0.2) and pyobjc-core (tested 11.1, `import objc`). The Metal bindings from `pyobjc-framework-Metal` are not needed: `_metal.py` loads Metal.framework itself. The tests need pytest. MLX is optional: one test uses it as a second gradient reference and is skipped without it, and the benchmark adds an MLX reference line when it can import it.

```sh
python3 -m pip install numpy pyobjc-core pytest
```

`_metal.py` hand-registers which Metal methods return objects that are already retained, and that registration was written against pyobjc-core 11.1. After upgrading pyobjc-core, run the leak test first:

```sh
python3 -m pytest tests/test_runtime.py -q -k test_malloc_free_does_not_leak
```

Then the four lessons and the tests:

```sh
python3 examples/01_saxpy.py
python3 -I examples/02_mnist_mlp.py
python3 bench/matmul_ladder.py --quick
python3 examples/04_cuda_dialect.py
python3 -m pytest tests -q
```

There is no `examples/03`: lesson 3 is `bench/matmul_ladder.py`. `--quick` writes `bench/results/matmul_ladder_quick.json`, replacing the copy in the repo; the figure doesn't use that file.

### MNIST for lesson 2

Put the four MNIST files in `data/mnist/` (the `data/` folder is git-ignored). Take them from the mirror that PyTorch's torchvision uses:

| File | MD5 (as published in torchvision) |
|:--|:--|
| [train-images-idx3-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz) | `f68b3c2dcbeaaa9fbdd348bbdeb94873` |
| [train-labels-idx1-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz) | `d53e105ee54ea40749a09fcbcd1e9432` |
| [t10k-images-idx3-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz) | `9fb629c4189551a2d022fa330f9573f3` |
| [t10k-labels-idx1-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz) | `ec29112dd5afa0611ce80d1b7f02629c` |

```sh
md5 data/mnist/*.gz
```

**Why lesson 2 runs with `-I`.** These files come from the internet. `-I` (isolated mode) starts Python without the script's folder on the import path, ignores `PYTHON*` environment variables and leaves out user site-packages. That narrows what the process that opens downloaded data can import: the standard library, installed packages, and the repo root, which the script adds itself so that it can find `opencuda`. The loader itself only uses `gzip` and `np.frombuffer`: no pickle, nothing that can run code. One side effect: packages installed with `pip install --user` are invisible under `-I`.

## Lesson 1 · SAXPY: one kernel, one launch

SAXPY computes `y = a·x + y` over a million floats. After this lesson you'll know what a kernel looks like in CUDA and in MSL, how each thread finds its element, and what the basic runtime calls do.

Read `opencuda/layer1_kernels/saxpy.metal` first, then `examples/01_saxpy.py` from top to bottom. Every step of the script has the CUDA version in a comment beside it.

<table>
<tr><th>CUDA (<code>examples/04_cuda_dialect.py</code>)</th><th>MSL (<code>opencuda/layer1_kernels/saxpy.metal</code>)</th></tr>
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

The CUDA column is lesson 4's source string; the header comment of `saxpy.metal` has the same kernel. The body is the same on both sides. The differences, as that header lists them:

1. `__global__` becomes `kernel`.
2. Every pointer names its address space. `device` is CUDA's global memory. Scalars such as `n` and `a` become `constant` references, which the CPU fills in with `setBytes`. Each parameter gets a numbered slot, `[[buffer(i)]]`, and the CPU binds arguments by slot.
3. `threadIdx`, `blockIdx` and `blockDim` are not global variables but parameters with attributes, and a kernel declares only the ones it uses. The Chinese comment on the index line says that `block_idx * block_dim + thread_idx` already exists as the attribute `[[thread_position_in_grid]]`, which the later kernels use directly.

`if (i < n)` is there because the grid is rounded up to whole blocks: the last block can have threads past the end of the array, and they do nothing.

On the CPU side the launch looks like this (`examples/01_saxpy.py`):

```python
#    CUDA: saxpy<<<(n + 255) / 256, 256>>>(n, a, d_x, d_y);
block = 256
grid = (n + block - 1) // block
launch = saxpy.launch(grid, block, np.uint32(n), a, d_x, d_y)
```

Scalar arguments carry their type (`np.uint32(n)`, and `a` is an `np.float32`) because C needs a fixed width; a plain Python `int` or `float` is rejected with an explanation.

| CUDA | Layer 2 here (`from opencuda import layer2_runtime as rt`) | Note |
|:--|:--|:--|
| `cudaGetDeviceProperties(&prop, 0)`, then `prop.name` | `rt.device_name()` | |
| `cudaMalloc(&d_x, nbytes)` | `d_x = rt.malloc(nbytes)` | A Metal buffer in shared storage, visible to CPU and GPU |
| `cudaMemcpy(d_x, x, nbytes, cudaMemcpyHostToDevice)` | `rt.memcpy_htod(d_x, x)` | Waits for earlier kernels, then an ordinary copy |
| `cudaMemcpy(y, d_y, nbytes, cudaMemcpyDeviceToHost)` | `rt.memcpy_dtoh(y, d_y)` | Waits for the GPU, then copies |
| `saxpy<<<grid, block>>>(n, a, d_x, d_y)` | `saxpy.launch(grid, block, np.uint32(n), a, d_x, d_y)` | Asynchronous, like `<<<>>>`; returns a `Launch` |
| `cudaDeviceSynchronize()` | `rt.synchronize()` | Kernel errors are reported here |
| `cudaEventElapsedTime(&ms, start, stop)` | `launch.elapsed_ms()` | From the GPU start and end timestamps of the launch |
| `cudaFree(d_x)` | `rt.free(d_x)` | |
| nvcc or NVRTC, then `cuModuleGetFunction` | `rt.load_module("saxpy.metal").kernel("saxpy")` | Compiled from source at run time |

The output (in Chinese: device, sizes, largest difference from numpy, GPU time, check passed):

```text
设备: Apple M5 Max
n = 1048576,grid = 4096 个 block,block = 256 个线程
和 numpy 的最大误差:0
GPU 耗时:0.166 ms
对拍通过
```

The GPU time changes from run to run: it is a single launch, and the GPU may not have clocked up yet. Lesson 3 does timing properly. The difference from numpy is exactly 0, and the reason is worth knowing. The GPU compiler may turn `a * x[i] + y[i]` into one FMA (fused multiply-add: multiply and add with a single rounding at the end), while numpy rounds after the multiply and again after the add. Here `a` is 2, and multiplying by 2 never rounds, so both give bit for bit the same result. With `a = 1.7` the difference would be around 1e-7.

What differs from CUDA at this layer (each point is written up in the docstrings of `layer2_runtime.py`):

- **Unified memory.** `memcpy_htod` is an ordinary copy within unified memory; nothing goes over PCIe, the bus between a CPU and a separate graphics card. It still waits for earlier kernels first, as `cudaMemcpy` does on the default stream (a stream is CUDA's queue of GPU work that runs in order).
- **Record, then commit.** CUDA's `<<<>>>` goes straight into a stream. In Metal you take a command buffer from a queue, record the pipeline, the buffers and the threadgroup counts into it, and commit it. Here every launch is one command buffer with one dispatch.
- **Order.** CUDA runs the operations of one stream one after another. A Metal queue only promises that command buffers *start* in commit order. That a kernel sees the previous kernel's writes comes from hazard tracking on the buffers: Metal notes which command writes a buffer and makes later commands that use that buffer wait until the write is done. So results match CUDA, but the timings of independent launches can overlap.
- **Errors.** `rt.synchronize()` reports a failed kernel and then clears the error. In CUDA, errors such as an illegal address are sticky: every later CUDA call returns the same error, and only restarting the process clears it.
- **Floating point.** Metal compiles with fast math by default, which lets the compiler bend the IEEE 754 rules for speed. This repo switches to safe math and precise math functions, to match nvcc's defaults. That still doesn't make results bit for bit identical to what nvcc would produce, for more than one reason: the two compilers may fuse different multiply-adds into FMAs, the math functions have different error bounds (counted in ULPs, units in the last place), and the rules for denormal numbers (the tiny values closest to zero) and for rounding differ; the Metal Shading Language Specification, for one, allows denormals to be flushed to zero. Lesson 4's shim lists these under "known non-guarantees" in its docstring.

## Lesson 2 · MNIST: one training step through all four layers

A 784 → 128 → 10 network learns to read handwritten digits, with the forward pass, backward pass and parameter updates all on the GPU. After this lesson you'll know what each layer does during one training step, and what autograd actually does.

```sh
python3 -I examples/02_mnist_mlp.py
```

```text
训练样本 60000,测试样本 10000,batch 64,lr 0.1,epochs 1
epoch 1:平均 loss 0.2636,训练 1.0 秒(60363 样本/秒)
测试集准确率:96.12%(9612 / 10000)
```

In English: 60,000 training and 10,000 test images, batch 64, learning rate 0.1, one epoch; mean loss 0.2636, 1.0 s of training (about 60,000 images per second); test accuracy 96.12% (9,612 of 10,000).

- **Result.** On the M5 Max one epoch trains in about 1 second and reaches 96.12% on the test set. The seconds vary a little from run to run.
- **Input normalization.** The inputs are normalized exactly as in [PyTorch's official MNIST example](https://github.com/pytorch/examples/blob/main/mnist/main.py), `Normalize((0.1307,), (0.3081,))`: subtract the mean pixel value of the training set and divide by its standard deviation. With only the division by 255, the same run gives 92.86%. To be clear about the order: the normalization was added after seeing 92.86%.
- **Options.** `--epochs` (default 1), `--limit N` (use only the first N training images), `--lr` (default 0.1), `--data` (default `data/mnist`).

The training loop reads almost like PyTorch. Each line on the left is from `examples/02_mnist_mlp.py`, and the right column is the PyTorch line written next to it in the file:

| Step | This repo | PyTorch |
|:--|:--|:--|
| Model | `model = MLP([784, 128, 10], seed=0)` | `model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).to("cuda")` |
| Optimizer | `opt = SGD(model.parameters(), lr=args.lr)` | `opt = torch.optim.SGD(model.parameters(), lr=0.1)` |
| Batch to GPU | `x = Tensor.from_numpy(train_x[idx])` | `x, y = x.to("cuda"), y.to("cuda")` |
| Forward | `loss = cross_entropy(model(x), y)` | `loss = F.cross_entropy(model(x), y)` |
| Backward | `loss.backward()` | `opt.zero_grad(); loss.backward()` |
| Update | `opt.step()` | `opt.step()` |
| Read the loss | `losses.append(loss.item())` | `running_loss += loss.item()` |

What happens below those lines during one step:

| Layer | What it does in one step | File |
|:--|:--|:--|
| 4 framework | Each operation (matmul, add bias, ReLU, cross-entropy) computes its result on the GPU and attaches two things to it: which tensors were its inputs, and a small function that turns the result's gradient into the inputs' gradients. Together these form the computation graph. `backward()` sorts the graph (with an explicit stack, not recursion), walks it backwards and hands every parameter a new `.grad`. `SGD.step()` then updates each parameter in place: `p ← p − lr·grad`. | `layer4_autograd.py`, `layer4_nn.py` |
| 3 library | Each call picks a kernel, works out the grid and launches it. Matrix multiplies use the `naive` backend by default. For the backward pass, `transpose` makes an explicit transposed copy and hands it to the same matmul. The parameter update is one `saxpy` per parameter. | `layer3_blas.py` |
| 2 runtime | One command buffer per launch. Order comes from hazard tracking: the update of a weight waits until every kernel that reads that weight has finished. `item()` waits for every kernel submitted so far. | `layer2_runtime.py` |
| 1 kernel | The kernels in `matmul_naive.metal`, `bias.metal`, `elementwise.metal` (ReLU, its backward, and the fill that starts the backward pass at 1), `softmax_xent.metal`, `reduce_sum.metal`, `transpose.metal` and `saxpy.metal`. | `layer1_kernels/` |

Where this differs from PyTorch on purpose (each one is written next to the code):

- **`.grad` is replaced, not accumulated.** `backward()` creates fresh gradients, and `SGD.step()` sets `.grad` to `None` after using it, so there is no `zero_grad()`. Together that matches PyTorch's `zero_grad(set_to_none=True)`, `backward()`, `step()`, except that PyTorch keeps `.grad` after the step.
- **One backward per graph.** The graph is taken apart as `backward()` walks it, so memory is freed at once. There is no `retain_graph`.
- **No version check on in-place updates.** Calling `step()` after building a graph and before its `backward()` silently computes gradients with the updated weights.
- **`relu(NaN)` is 0**, as with CUDA's `fmaxf`, while `torch.relu(NaN)` stays NaN. NaN can therefore hide inside the network; the script checks that the loss is finite.
- **`Linear` stores its weight as `[in, out]`**, the transpose of PyTorch's `[out, in]`, so the forward pass is plain `x @ W`.
- **Labels are `uint32`** (PyTorch uses int64). A label out of range gives a NaN loss, and NaN gradients for that row.

## Lesson 3 · The matrix-multiply ladder

The same matrix multiply, written eight ways, goes from 1,107 GFLOP/s (level 1) to 32,581 (level 7) at N = 2048 on the M5 Max. After this lesson you'll know which ideas make a GPU kernel fast, and which lessons from the CUDA world did or didn't carry over to the Apple GPU.

**GFLOP/s** is billions of floating-point operations per second. Multiplying two N×N matrices takes N³ multiply-adds, and a multiply-add counts as two operations, so GFLOP/s = 2·N³ ÷ time. Each level adds one idea to the one before. Levels 0 to 4 follow the order of siboehm's worklog [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM) (its kernels 1 to 5); levels 5 to 7 use Apple's own matrix functions and library, which the worklog doesn't cover. Each level's explanation and equivalent CUDA are at the top of its `opencuda/layer1_kernels/matmul_*.metal` file, and the levels are registered in `MATMUL_BACKENDS` in `opencuda/layer3_blas.py`. Training still uses level 1.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ladder-dark.svg">
  <img src="assets/ladder-light.svg" width="100%" alt="Bar chart: matrix multiply on the Apple M5 Max GPU, eight ways. C = A·B with square N = 2048 float32 matrices, GFLOP/s, the same timing for every bar (20 calls submitted back to back, one wait at the end, wall clock divided by 20), ×N relative to level 1. Anti-example, level 0 uncoalesced: 657, ×0.6. Level 1 naive: 1,107, the baseline. Level 2 smem: 2,504, ×2.3. Level 3 reg1d: 3,923, ×3.5. Level 4 reg2d: 6,168, ×5.6. Level 5 simdgroup: 8,112, ×7.3. Level 6 mpp: 12,306, ×11.1. Level 7 mpp_half: 32,581, ×29.4; it rounds A and B to half precision on the GPU, the conversion is included, and its use of the Neural Accelerators is inferred from throughput, not observed. Reference points, not ladder levels: MLX on the same GPU 11,884, ×10.7; numpy on the CPU 2,489, ×2.2.">
</picture>

### The numbers

Every number below is from `assets/build/ladder_summary.json`, the same file the figure is drawn from, using its `batch_wall_ms` timing. Higher is faster.

| Level | Backend | The one new idea | GFLOP/s at N = 2048 | Slowest–fastest batch | × naive |
|:-:|:--|:--|--:|--:|--:|
| 0 | `uncoalesced` | Level 1 with the thread layout flipped: threads side by side read memory far apart. A deliberately bad example, not a starting point. | 657 | 645–667 | 0.6 |
| 1 | `naive` | One thread per output element; threads side by side read memory side by side. | 1,107 | 1,107–1,108 | 1.0 |
| 2 | `smem` | Each block first copies 32×32 tiles into fast on-chip memory and shares them. | 2,504 | 2,504–2,505 | 2.3 |
| 3 | `reg1d` | Each thread computes 8 outputs, so every value it loads is used 8 times. | 3,923 | 3,907–3,934 | 3.5 |
| 4 | `reg2d` | Each thread computes a 4×4 block of outputs. | 6,168 | 6,159–6,175 | 5.6 |
| 5 | `simdgroup` | 32 threads make one 8×8 matrix multiply-accumulate call together (CUDA: wmma). | 8,112 | 8,032–8,176 | 7.3 |
| 6 | `mpp` | Metal 4's `matmul2d`: the kernel names the tile of C, the library does the rest. | 12,306 | 12,291–12,320 | 11.1 |
| 7 | `mpp_half` | Level 6 on half-precision copies of A and B, conversion time included. | 32,581 | 32,083–32,898 | 29.4 |
| ref | MLX (GPU) | `mx.matmul` in MLX 0.29.3 on the same GPU | 11,884 | 10,960–12,121 | 10.7 |
| ref | numpy (CPU) | `np.matmul` in numpy 2.0.2, on the CPU through Apple Accelerate | 2,489 | 2,485–2,494 | 2.2 |

How these were measured:

- **Machine.** Apple M5 Max (`Mac17,14`), macOS 27.2.1, Python 3.9.13, measured on 2026-12-03. The GPU utilization read 0% before and after both runs.
- **Data.** A, B and C are float32 in memory. Level 7 rounds A and B to half on the GPU, and its time includes that conversion.
- **Timing.** 20 calls are submitted back to back, with one wait at the end; the wall clock is divided by 20. For the eight levels this is 0.1–2.7% below their GPU time, which is the benchmark's main metric.
- **Samples.** Each number is the median of 6 batches: 2 full runs × 3 batches, with 0.3 s of warm-up before each point. numpy is synchronous, so its value is the mean of 20 timed calls per run, 2 values in all.
- **Reference points.** MLX and numpy are other software timed the same way, not ladder levels. MLX's 20 calls are independent of each other and may overlap on the GPU, while the ladder's 20 calls all write the same C and run one after another. So don't read the figure as "mpp beats MLX". Timed one call at a time, waiting after each, the order flips: 10,953 for mpp against 10,602 for MLX.

The same timing at every size (GFLOP/s, median):

| Level | N = 256 | 512 | 1024 | 2048 | 4096 |
|:--|--:|--:|--:|--:|--:|
| 0 `uncoalesced` | 408 | 606 | 729 | 657 | skipped |
| 1 `naive` | 630 | 913 | 1,097 | 1,107 | skipped |
| 2 `smem` | 1,124 | 2,163 | 2,351 | 2,504 | 2,510 |
| 3 `reg1d` | 884 | 2,930 | 3,718 | 3,923 | 3,946 |
| 4 `reg2d` | 726 | 2,954 | 5,503 | 6,168 | 6,280 |
| 5 `simdgroup` | 503 | 2,091 | 7,944 | 8,112 | 8,528 |
| 6 `mpp` | 1,178 | 7,428 | 11,036 | 12,306 | 12,531 |
| 7 `mpp_half` | 467 | 3,740 | 28,394 | 32,581 | 39,098 |
| MLX (GPU) | 2,411 | 8,328 | 11,300 | 11,884 | 11,933 |
| numpy (CPU) | 1,267 | 1,500 | 2,573 | 2,489 | 2,461 |

"Skipped" means the benchmark estimated a single call at over 100 ms from the previous size and didn't run it. Small sizes measure Python more than the GPU: one call takes tens of microseconds to submit, longer than the GPU needs at N = 256, so the GPU sits idle between calls. That is how `mpp_half`, which submits three launches per call, ends up slower than `naive` at N = 256: in its batches there, the benchmark found the GPU idle more than 80% of the time.

### What each level changes

**Level 0 vs level 1** differ in two lines. In `matmul_naive.metal` the x index picks the column:

```cpp
    uint col = gid.x;
    uint row = gid.y;
```

In `matmul_uncoalesced.metal` it picks the row:

```cpp
    uint row = gid.x;
    uint col = gid.y;
```

The 32 threads of a SIMD-group are consecutive in x, and they issue their memory reads together. When x picks the column, they read neighbouring numbers of B and write neighbouring places in C. When x picks the row, they read rows of A that are K floats apart. Same arithmetic, 0.6× the speed.

**Level 2** (`matmul_smem.metal`) stops every thread from reading the same numbers from global memory again and again. A 32×32 block copies a 32×32 tile of A and one of B into shared memory, each thread copying two numbers, then every thread does 32 multiply-adds from the tiles:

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

The first barrier makes sure the whole tile has arrived before anyone reads it. The second makes sure nobody overwrites the tile while others are still reading. Positions past the edge load 0, so the inner loop needs no bounds checks.

**Levels 3 and 4** (`reg1d`, `reg2d`) keep partial sums in registers. One thread computes 8 outputs, then a 4×4 block, so each number read from shared memory is used several times.

**Level 5** (`simdgroup`) lets a whole SIMD-group call `simdgroup_multiply_accumulate` on 8×8 matrices, CUDA's `wmma` by name.

**Level 6** (`mpp`) hands the tile to Metal 4's `mpp::tensor_ops::matmul2d`. The kernel only says which part of C this threadgroup computes (`matmul_mpp.metal`):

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

The comments say: wrap each whole matrix as a tensor, with its shape written as (columns, rows); compute one TM × TN tile, reading K from the tensor shapes, with no transposes; `row0`, `col0` is the top-left corner of this group's tile; `a` is A from row `row0` with all K columns, `b` is B with all K rows from column `col0`; all 128 threads of the group must reach `run()`.

**Level 7** (`mpp_half`) converts A and B to half precision on the GPU first, then runs the same `matmul2d` with half inputs and float results. half has an 11-bit significand (relative rounding error about 5×10⁻⁴), and the results are off by that order relative to |A|·|B|. The error bound is derived in the docstring of `tests/test_matmul_ladder.py`.

### Run it yourself

```sh
python3 bench/matmul_ladder.py --quick
python3 bench/matmul_ladder.py --sizes 2048 --backends naive,mpp,mpp_half --out bench/results/mine.json
python3 -m pytest tests/test_matmul_ladder.py -q
```

- **`--quick`** runs sizes 256 to 1024 in a few seconds. Without it, the benchmark runs 256 to 4096, which takes about 40 seconds, and writes `bench/results/matmul_ladder.json`. That file is one of the two sources of the figure, so pass `--out` if you want to keep the committed data.
- **Options.** `--sizes`, `--backends` and `--iters` select part of the ladder, and `--max-ms` (default 100) sets the skip threshold.
- **Close other GPU programs first.** Games or another benchmark slow the GPU time down too. The benchmark prints the GPU utilization before it starts; if it isn't 0, something else is using the GPU.
- **What gets printed.** Three tables: GPU time (the main metric), wall clock waiting after each call, and wall clock per batch. The timing method and its limits are explained at the top of `bench/matmul_ladder.py`.

### Where the Apple GPU behaves differently from NVIDIA

Levels 2 to 4 carried over from the CUDA world in the same order, and from N = 512 up each one is faster than the one before (at N = 512 only just: level 4 is less than 1% ahead of level 3). These are the places where the CUDA experience didn't carry over as-is, or where the cause is still unknown. Everything here comes from the headers of the `.metal` files and the docstring of `bench/matmul_ladder.py`.

- **Uncoalesced reads cost much less.** In siboehm's worklog, fixing the thread layout made the kernel about 6 times faster on an A6000. Here, by GPU time, `naive` is 1.5 to 1.7 times faster than `uncoalesced` (N = 256 to 2048). With 16×16 blocks instead of 32×32, the gap shrinks to 0–8% (measured in a scratch script that is not in the repo). **Cause unknown:** Apple doesn't publish how the GPU merges memory accesses or how large its caches are.
- **8×8 outputs per thread is slower, not faster.** siboehm's 2D tiling has each thread compute 8×8 outputs, which means 64 accumulators. Here that was slower than level 3. With 256 threads, 16, 32 or 36 accumulators per thread run at about the same speed, while 48, 56 or 64 drop to between a sixth and a quarter of that (N = 2048 and 4096). The maximum threads per threadgroup reported by the pipeline stayed 1024 throughout. So level 4 uses 4×4. **Cause unknown:** running out of registers is the usual explanation, but there was no tool to confirm it, and Apple doesn't publish the register count per GPU core.
- **`simdgroup_matrix` is not `wmma`, except by name.** The names map one to one (`simdgroup_float8x8` ↔ `wmma::fragment`, `simdgroup_multiply_accumulate` ↔ `mma_sync`, and so on), but the hardware and precision don't. `wmma` runs on Tensor Cores, the matrix units of NVIDIA GPUs, and has no float × float: float inputs go through tf32, a format with float's range but less precision. `simdgroup_float8x8` is real float, 8×8×8 only. Apple's tech talk [*Accelerate your machine learning workloads with the M5 and A19 GPUs*](https://developer.apple.com/videos/play/tech-talks/111432/) says every GPU core of the M5 has a Neural Accelerator next to its ALUs (the ordinary arithmetic units), and in one of its demos a simdgroup_matrix kernel shows 0% Neural Accelerator utilization: it runs on the ALUs.
- **Unrolling is not optional at level 5.** Without fully unrolled loops the `simdgroup` kernel was an order of magnitude slower. The guess is that the arrays of 8×8 matrices were moved out of registers once their indices weren't compile-time constants. **Not confirmed:** Metal reports no register or spill statistics.
- **`matmul2d` corresponds to cuBLASDx, not `cublasSgemm`.** It is a block-level matrix multiply that the threads of one block call together inside a kernel. `cublasSgemm`, one host call for the whole product, corresponds to MPS's `MPSMatrixMultiplication` on the Apple side.
- **Neural Accelerators: inferred, not observed.** With float inputs, `mpp` runs at about the throughput of plain float FMA instructions (about 12 against 11 TFLOP/s), so no acceleration is visible. With half inputs, the multiply kernel alone ran at about 45 TFLOP/s against about 21 for half FMA (N = 2048 and 4096; unlike the tables above, this leaves out the two conversions). That is about twice as fast, which suggests M5's Neural Accelerators are being used. Both comparisons come from a separate microbenchmark that is not in the repo and may not reach peak, and no system interface reports accelerator use.
- **Timing oddities, causes unknown.** If each call writes its own C, the command buffers of levels 0 to 4 overlap on the GPU, while those of `simdgroup` and `mpp` don't. During development, timing one call at a time at N = 256 once varied by more than 4× between rounds; it didn't happen again during review.

## Lesson 4 · The CUDA dialect shim

`opencuda/layer1_cuda_dialect.py` translates a small subset of CUDA C++ into MSL, and the runtime compiles the result: as long as you stay inside that subset, you write the kernel in CUDA and it runs on the Apple GPU. After this lesson you'll know how few words actually change between a CUDA kernel and an MSL kernel, and why the shim refuses some code rather than translate it quietly.

```sh
python3 examples/04_cuda_dialect.py
```

The example translates two `__global__` kernels and one `__device__` function and prints the result line by line: 6 of the 24 lines change. Below is an excerpt from the start of the output, without its first two lines (a note in Chinese about the header) and without everything after the first kernel. `+` marks generated MSL and `-` the CUDA it replaces:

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

The first three lines are what the shim puts in front of every translation:

- `#include <metal_stdlib>`, MSL's standard library.
- `using` declarations for only the names the translated code needs: the six math functions and the barrier that the rules below produce. There is deliberately no `using namespace metal`. With it, MSL library functions that CUDA doesn't have (`sign`, `clamp`, …) would join overload resolution next to a user's `__device__` function of the same name, and whichever matched the argument types better would win, silently changing what the code means.
- `#line 1`, so that Metal's error messages carry the line numbers of the CUDA source.

The Chinese line says: line by line, `-` is CUDA, `+` is the translated MSL, and unchanged lines are printed once. In the kernel, the body doesn't change at all. `threadIdx`, `blockIdx` and `blockDim` become parameters of type `uint3` with the same names, so `threadIdx.x` still works. The example then runs the translated `saxpy` against lesson 1's handwritten MSL `saxpy` on the same input, and the two results are bit for bit identical.

**What the shim translates.** The rules are listed at the top of `layer1_cuda_dialect.py`, each tied to a row of the CUDA ↔ MSL table in `opencuda/layer1_kernels/README.md`:

- `__global__` → `kernel`. Pointer parameters get `device` and a `[[buffer(i)]]` slot. Scalar parameters become `constant` references.
- `threadIdx`, `blockIdx`, `blockDim`, `gridDim` become `uint3` parameters with attributes, added only for the ones the kernel uses.
- `__shared__` → `threadgroup`, allowed only inside a `__global__` body. `__syncthreads()` → `threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)`, the strict equivalent.
- `__device__` functions become plain functions. They can't use `threadIdx` and the other three directly, because in MSL those exist only as kernel parameters; the kernel has to pass them in.
- Pointers to `float`, `int` and `unsigned`, wherever they appear (parameters, local variables, casts, `#define`), get `device`, and references to them get `thread`. Every such pointer is taken to point to global memory, so a pointer to a `__shared__` array or a local array, or a reference bound to global memory, fails to compile in Metal with a type error. Other pointer types are refused as parameters and left alone elsewhere, where Metal reports that they need an explicit address space.
- `expf`, `logf`, `sqrtf`, `fabsf`, `fmaxf`, `fminf` drop the `f`. These six are the only math functions available: since there is no `using namespace metal`, any other (`powf`, `floor`, `isnan`, `abs`, …) is an undeclared identifier to Metal. With an integer argument, MSL's float and half versions match equally well and Metal reports an ambiguous call, so convert to `float` first.
- `#define` and local arrays stay as they are; the rewrites above still apply to the text inside a `#define`.
- Parameters may be `float`, `int`, `unsigned int`, `unsigned`, pointers to them, and in `__device__` functions also references; return types are `void` or one of those scalars. Comments, spacing and line breaks are kept, so the output lines up with the input line for line.

**What it refuses.** It raises `CudaDialectError` with the line number and that line's text. The first group is the most important: code that Metal would compile without complaint while it means something different.

- A decimal constant without `f`, such as `0.1`, `1e-3` or the hexadecimal `0x1p-3`: it is a double in CUDA and computed in fp64; MSL has no double and silently treats it as float.
- `max` and `min`: for floats CUDA means `fmaxf` and `fminf`, while MSL's `max` and `min` leave NaN handling unspecified.
- `volatile`, which usually goes with old code that relies on warps running in lockstep.
- `sizeof` and `alignof`: a three-component vector such as `uint3`, `threadIdx` included, has size 12 and alignment 4 in CUDA, but 16 and 16 in MSL.
- `assert`: on the test machine Metal compiles it to nothing, while in CUDA a failed assertion stops the kernel.

The second group is code that could slip past those checks, or replace words the shim itself writes:

- `#` and `##` inside `#define`, and the digraphs `%:`, `<%`, `%>`. `ma##x` is `max`.
- Trigraphs such as `??/`. The Metal compiler on the test machine replaces them, CUDA doesn't support them, and a `??/` at the end of a comment makes Metal read the next line as part of the comment.
- A backslash that joins two lines, except inside a `#define` with a space before it. A backslash followed by spaces or `\r` is refused too, so Windows line endings don't work there. A backslash at the end of a line inside a comment is refused as well.
- A macro or function named after something the translation itself uses: the six math function names (`exp`, `log`, …), `threadgroup_barrier`, `uint3`, `buffer` and the four attribute names (`thread_position_in_threadgroup` and so on). `#define log(msg)` would also replace the `log` that `logf` turns into.

Also refused:

- Code that Metal would reject with a confusing message: `warpSize`, and MSL keywords used as names (`device`, `thread`, `half`, `vertex`, …).
- Code outside the subset: `double`, `printf`, strings, templates, classes, `using` and similar C++; `extern` (dynamic shared memory); preprocessor directives other than `#define` (such as `#include <mma.h>`); double-underscore keywords outside the subset (`__constant__`, `__restrict__`, `__shfl_sync`, …); host code (a `<<<>>>` launch is layer 2's `Kernel.launch`).

Anything on neither list (atomics, textures, …) is passed to the Metal compiler as it is. If Metal can't compile it, you get a `CompileError`.

```python
translate("__global__ void scale(float* y)\n{\n    y[threadIdx.x] *= 0.1;\n}")
```

```text
第 3 行:小数常量 0.1 在 CUDA 里是 double,按 fp64 算;MSL 没有 double,会悄悄当成 float。请写成 0.1f
    y[threadIdx.x] *= 0.1;
```

(Line 3: the decimal constant 0.1 is a double in CUDA and computed in fp64; MSL has no double and would silently treat it as float. Write `0.1f`.)

**Why refuse instead of guessing.** A translation that compiles but means something else gives numbers that look plausible, and nobody notices. A refusal that names the line costs a minute. So the shim refuses the cases it knows Metal would accept with a different meaning, and leaves the rest to the Metal compiler. A translation that compiles is still not promised to match nvcc's output bit for bit: the shim's docstring lists a few "known non-guarantees" (floating-point differences, C++ undefined behaviour, the size of `long`, user overloads of CUDA math-function names).

**What this verified, and what it didn't.** Every kernel file has the equivalent CUDA in its header comment. `tests/test_cuda_dialect.py` now extracts those snippets (17 kernels in 11 files), translates them, runs them on the GPU, and compares every buffer bit for bit with the handwritten MSL kernel of the same name, fed the same input:

- several sizes that don't divide evenly by the block size, and a 96-thread block for the one-dimensional kernels;
- the `<<<grid, block>>>` line of each snippet is checked separately;
- two files are skipped on purpose: `matmul_simdgroup.metal` (its CUDA is a `wmma` sketch with half inputs, not equivalent to the float kernel) and `matmul_mpp.metal` (a cuBLASDx sketch, not a whole kernel).

The CUDA in those headers has **never been compiled by nvcc** and never run on an NVIDIA GPU. The tests show that the CUDA and the MSL compute the same thing when both go through the Metal compiler, nothing more. The CUDA counterpart of `compile_cuda()` is NVRTC, NVIDIA's library for compiling CUDA source at run time; here the compiler is Metal's.

## Honest limits

Read these before quoting any number from this repo.

- **Neural Accelerators are inferred, never observed.** That `mpp_half` uses M5's Neural Accelerators is inferred only from its throughput against a half-FMA microbenchmark that is not in the repo. On the test machine `MTLDevice.counterSets` offers only timestamps, and no system interface reports accelerator use. Treat it as a guess backed by one measurement.
- **`matmul2d` can silently compute wrong results.** [aditvenk/mpp-bad-examples](https://github.com/aditvenk/mpp-bad-examples) reports that tiles with a side of 256 or 512 give wrong results, or NaN, at some SIMD-group counts, with no error. That was reproduced on the test machine (an M5 Max) with the report's method. This repo only uses a 64×64 tile with 4 SIMD-groups, inside the range the report found correct (both sides ≤ 128), and it ran more than 5,000 times during review without an error. The report did not test this exact style of call, though.
- **All numbers come from one machine.** An M5 Max with macOS 27.2.1, Python 3.9.13, numpy 2.0.2, pyobjc-core 11.1 and MLX 0.29.3. Other chips and systems were not tested. GPU clocks change with temperature and load, and Metal doesn't let an app lock them.
- **Small sizes measure overhead.** At N = 256 submitting a call from Python takes longer than the GPU work, so the numbers are dominated by submission overhead and say little about the kernels.
- **The CUDA side never ran on NVIDIA hardware.** None of the CUDA in this repo was compiled by nvcc or run on an NVIDIA GPU. The `wmma` and cuBLASDx sketches were not compiled at all.

## Repository layout

| Path | What it is |
|:--|:--|
| `opencuda/layer1_kernels/*.metal` | Layer 1: 13 kernel files. Each header has the idea, the equivalent CUDA and the pitfalls. |
| `opencuda/layer1_kernels/README.md` | Cheat sheet: CUDA built-ins, address spaces and barriers next to their MSL names, with sources |
| `opencuda/layer1_cuda_dialect.py` | Layer 1: the CUDA dialect shim (lesson 4) |
| `opencuda/layer2_runtime.py` | Layer 2: runtime |
| `opencuda/layer3_blas.py` | Layer 3: library, including `MATMUL_BACKENDS` |
| `opencuda/layer4_autograd.py`, `opencuda/layer4_nn.py` | Layer 4: `Tensor` and autograd; `Linear`, `MLP`, `SGD` |
| `opencuda/_metal.py` | Plumbing: reaches the Metal API through pyobjc-core |
| `examples/01_saxpy.py`, `examples/02_mnist_mlp.py`, `examples/04_cuda_dialect.py` | Lessons 1, 2 and 4 |
| `bench/matmul_ladder.py` | Lesson 3: the benchmark |
| `bench/results/` | Raw benchmark output; the two full runs feed the figure |
| `assets/` | README figures; `assets/build/gen.py` draws them |
| `tests/` | pytest tests |
| `data/mnist/` | Where you put MNIST (git-ignored) |

## Tests

Every kernel is checked against numpy, and each layer has its own tests.

```sh
python3 -m pytest tests -q
MTL_DEBUG_LAYER=1 python3 -m pytest tests -q
```

On the test machine both commands report 568 passed. The second turns on Metal's API validation layer, a cheap extra check of how the runtime uses Metal.

- **`test_kernels.py`** compares every kernel with numpy, including sizes that don't divide evenly by the block and blocks that aren't a power of two. Output buffers carry a sentinel tail, so a kernel that writes past the end is caught.
- **`test_runtime.py`** covers error paths, asynchronous behaviour and memory. The memory tests watch both GPU memory and the number of live buffers.
- **`test_blas.py`** checks the layer 3 interfaces.
- **`test_matmul_ladder.py`** checks every ladder level against numpy in float64.
- **`test_autograd.py`** checks gradients against a hand-written numpy version and, if installed, MLX. It also covers graph lifetime, memory, and a short training run.
- **`test_cuda_dialect.py`** covers the shim: each translation rule, the header CUDA run on the GPU, and each refusal.

## Regenerating the figures

The four SVGs and `ladder_summary.json` are generated, not drawn by hand:

```sh
python3 assets/build/gen.py
```

It needs only the standard library. It reads the two full benchmark runs in `bench/results/` and writes `assets/hero-{dark,light}.svg`, `assets/ladder-{dark,light}.svg` and `assets/build/ladder_summary.json`; running it again gives byte-identical files. The text in the figures is English for every README language, and the project name is a constant at the top of the script.

To draw the ladder from your own machine, replace both runs and regenerate:

```sh
python3 bench/matmul_ladder.py
python3 bench/matmul_ladder.py --out bench/results/matmul_ladder_run2.json
python3 assets/build/gen.py
```

The script refuses runs from different machines or settings. The tables in this README are copied from `ladder_summary.json`, so update them too.

## Acknowledgements and references

- **siboehm**, [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog*](https://siboehm.com/articles/22/CUDA-MMM), with its code in [*Fast CUDA SGEMM from Scratch*](https://github.com/siboehm/SGEMM_CUDA). Levels 0 to 4 follow its kernels 1 to 5.
- **Apple**, the [Metal Performance Primitives Programming Guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf) (PDF), the tech talk [*Accelerate your machine learning workloads with the M5 and A19 GPUs*](https://developer.apple.com/videos/play/tech-talks/111432/), and the [Metal Shading Language Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) (PDF). The kernel headers quote them where they rely on them.
- **[aditvenk/mpp-bad-examples](https://github.com/aditvenk/mpp-bad-examples)**, the reproducers for `matmul2d`'s silent wrong results. They are why this repo keeps its tiles at 128 or below.
- **[MLX](https://github.com/ml-explore/mlx)**, the second gradient reference in the tests and the reference line in the benchmark. Its source was also checked for the fast-math settings this repo compares against.
- **[llama.cpp's ggml-metal](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal)**, a large set of hand-written Metal kernels used in practice, and good further reading once these make sense.
- **NVIDIA**, the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) and the [cuBLASDx documentation](https://docs.nvidia.com/cuda/cublasdx/), the sources for the CUDA side of the comparisons.
- **[CuMetal](https://github.com/Lulzx/cuda-metal)** and **[mvcc](https://github.com/doximity/mvcc)**, for when you want to actually run CUDA code on a Mac.

## License

[MIT](LICENSE)
