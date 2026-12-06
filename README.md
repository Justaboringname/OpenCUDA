<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" width="100%" alt="OpenCUDA, a CUDA-like stack for Apple silicon, written from scratch on Metal: pre-training and RL on your own Mac. The four layers and what CUDA calls them: 4 framework, PyTorch; 3 library, cuBLAS; 2 runtime, libcudart; 1 kernel, a __global__ function.">
</picture>

<br>

[![License: MIT](https://img.shields.io/badge/license-MIT-788c5d?style=flat-square)](LICENSE)
![Python 3.9](https://img.shields.io/badge/python-3.9-788c5d?style=flat-square)
![Dependencies: numpy, pyobjc-core](https://img.shields.io/badge/deps-numpy%20%C2%B7%20pyobjc--core-788c5d?style=flat-square)
![Tested on M5 Max, macOS 27.2.1](https://img.shields.io/badge/tested%20on-M5%20Max%20%C2%B7%20macOS%2027.2.1-788c5d?style=flat-square)
![CUDA-like stack for Apple silicon](https://img.shields.io/badge/CUDA--like%20stack-for%20Apple%20silicon-d97757?style=flat-square)
![Written by Claude Mythos 5.2](https://img.shields.io/badge/written%20by-Claude%20Mythos%205.2-788c5d?style=flat-square)

**English** · [简体中文](README.zh.md)

</div>

OpenCUDA is an open-source, CUDA-like GPU stack for Apple silicon, written from scratch: its own infrastructure for small-scale pre-training and reinforcement learning on the Apple GPU. It has the same four layers as the CUDA stack (kernels, a runtime, libraries, a framework), built on Metal. On an M5 Max it trains an MNIST classifier to 96.12% in about a second, pre-trains a character-level GPT in about 8 seconds, and teaches a policy to balance CartPole in about 12 seconds with 4,096 environments simulated in parallel on the GPU.

Written by Claude Mythos 5.2; see [Who wrote this](#who-wrote-this).

The code's comments, docstrings and program output are in Chinese. This README is the English guide to them.

## What you can do with it

- **Train an MNIST classifier.** A 784 → 128 → 10 network trains for one epoch in about a second and reaches 96.12% test accuracy, with the forward pass, backward pass and updates all on the GPU. See [Train an MNIST classifier](#train-an-mnist-classifier).
- **Pre-train a small GPT.** A character-level GPT with 624,081 parameters trains on 2.6 million characters of Plato and Aristotle for 3,000 steps in 7.2 seconds and reaches a validation loss of 1.2206 nats, against 1.5704 for a table that counts what follows each 3 characters. Training uses mixed precision by default: the two inputs of each matrix multiply are converted to half precision and multiplied with Metal 4's `matmul2d`, and everything else stays float32. See [Pre-train a small GPT](#pre-train-a-small-gpt) and [Training speed](#training-speed).
- **Reinforcement learning with the environments on the GPU.** 4,096 CartPole environments run in parallel on the GPU, and a policy learns with REINFORCE. With seed 0, the average episode first passes 475 steps (the reward threshold Gymnasium registers for CartPole-v1) at update 30, and after 60 updates, about 12 seconds, the policy taking its most likely action keeps the pole up for the full 500 steps in all 4,096 fresh test episodes; seeds 1 and 2 pass 475 at updates 39 and 36. See [Reinforcement learning](#reinforcement-learning-4096-cartpole-environments).
- **Write your own kernels,** in Metal Shading Language, or in a small subset of CUDA C++ that a shim translates into it. See [Write a kernel](#write-a-kernel-saxpy) and [Write kernels in CUDA C++](#write-kernels-in-cuda-c-the-dialect-shim).
- **Multiply matrices at up to 32,581 GFLOP/s.** Eight versions of the same matrix multiply go from 1,107 GFLOP/s for the plain kernel to 32,581 for Metal 4's `matmul2d` on half-precision inputs (N = 2048, M5 Max). That the fastest one uses M5's Neural Accelerators is inferred from its throughput, not observed. See [Performance](#performance-eight-ways-to-multiply-matrices).

## What it is, and what it doesn't do

It is an open-source GPU compute stack for Apple silicon, organized in the same layers as CUDA, with what it takes to pre-train small models and to do reinforcement learning on the GPU. It is an independent implementation written from scratch: it shares no code with NVIDIA's CUDA, and it cannot run existing CUDA binaries.

- **What it is.** Kernels written in Metal Shading Language (MSL, the C++-based language Metal kernels are written in), a runtime built on the Metal API, libraries of operations, and a framework with autograd, layers and optimizers; on top of them, a small GPT, a CartPole environment that runs on the GPU for reinforcement learning, and mixed precision that lets matrix multiplies use half-precision inputs. Counting comments but not tests, examples or the benchmark, the four core layers are about 2,760 lines of Python and MSL, the GPT parts about 980, the RL parts about 570 and the mixed-precision parts about 2,610. That is enough to train three models end to end on the GPU: a two-layer network on MNIST, a small GPT and a CartPole policy. Every kernel file shows the equivalent CUDA next to the Metal code, and every runtime function says which CUDA call it stands for, so the code is easy to follow for anyone who knows CUDA, and meant to be read top to bottom.
- **What it doesn't do.** It can't run existing CUDA programs: neither CUDA binaries nor unmodified CUDA projects (PyTorch's CUDA backend, for example). The CUDA dialect shim translates only a deliberately small subset of CUDA C++, to show how thin the difference is, not to run real programs. If you want existing CUDA code to run on a Mac, look at [CuMetal](https://github.com/Lulzx/cuda-metal), which compiles supported CUDA C++ and PTX into Metal kernels, and [mvcc](https://github.com/doximity/mvcc), an nvcc-compatible compiler plus a CUDA runtime built on Metal 4. OpenCUDA is also small on purpose: only a handful of operations, float32 only, one GPU.
- **The name.** *Open* means open source: everything from the kernels up is in this repository, under the MIT license. The Python package is `opencuda`.
- **Trademarks.** CUDA is a trademark of NVIDIA Corporation; the name uses it only to say which stack this project's layers mirror. The project is not affiliated with or endorsed by NVIDIA or Apple.

## Quick start

You need a Mac and Python with numpy and pyobjc-core; the MNIST example also needs the MNIST files, and the GPT a text file to train on (optional: without one it uses the zsh manual on your Mac). Everything was tested on one machine only, so apart from the Metal 4 line, the list below says what was tested, not what is known to be the minimum.

- **Mac.** Tested only on an Apple-silicon Mac: an M5 Max (`Mac17,14`) with macOS 27.2.1. Other Macs were not tried.
- **Metal 4 for the two fastest matrix multiplies and for the GPT example's default training.** Levels 6 and 7 of the [matrix-multiply benchmark](#performance-eight-ways-to-multiply-matrices), and the mixed-precision matrix multiply the GPT example trains with by default (`--matmul half`), compile as Metal Shading Language 4.0, which needs macOS 26.0 or later: [Apple's documentation](https://developer.apple.com/documentation/metal/mtllanguageversion/version4_0) lists it as introduced in macOS 26.0, and the macOS SDK header `MTLLibrary.h` marks `MTLLanguageVersion4_0` as `API_AVAILABLE(macos(26.0))`. Older systems were not tested; to train the GPT on one, add `--matmul naive`.
- **Python 3.9.** Tested with 3.9.13; the code avoids newer language features. Newer Pythons were not tested.
- **Packages.** numpy (tested 2.0.2) and pyobjc-core (tested 11.1, `import objc`). The Metal bindings from `pyobjc-framework-Metal` are not needed: `_metal.py` loads Metal.framework itself. The tests need pytest. MLX is optional: the tests that use it as a reference are skipped without it (one for the MNIST network's gradients; several for the GPT, among them the check of the whole model; two for RL, among them the check of a whole update; and one for mixed precision, the check of the whole GPT under half), and the benchmark adds an MLX reference line when it can import it.

```sh
python3 -m pip install numpy pyobjc-core pytest
python3 -m pytest tests -q
```

`_metal.py` hand-registers which Metal methods return objects that are already retained, and that registration was written against pyobjc-core 11.1. After upgrading pyobjc-core, run the leak test first:

```sh
python3 -m pytest tests/test_runtime.py -q -k test_malloc_free_does_not_leak
```

### Run the examples

Times are from the M5 Max above.

| Example | Command | Time | What you get |
|:--|:--|:--|:--|
| [Write a kernel: SAXPY](#write-a-kernel-saxpy) | `python3 examples/saxpy.py` | about 0.2 s | `y = a·x + y` on a million floats, checked against numpy |
| [Train an MNIST classifier](#train-an-mnist-classifier) | `python3 -I examples/mnist_mlp.py` | about 1 s of training | 96.12% test accuracy after one epoch |
| [Pre-train a small GPT](#pre-train-a-small-gpt) | `python3 -I examples/tiny_gpt.py --text data/philosophy.txt` | about 7 s of training | a validation loss of 1.2206 nats, and 500 generated characters |
| [Reinforcement learning](#reinforcement-learning-4096-cartpole-environments) | `python3 -I examples/cartpole.py` | about 12 s | a policy that balances CartPole for the full 500 steps |
| [Write kernels in CUDA C++](#write-kernels-in-cuda-c-the-dialect-shim) | `python3 examples/cuda_dialect.py` | about 0.2 s | CUDA translated into MSL line by line, run, and compared with the handwritten MSL |
| [Draw the Mandelbrot set](#draw-the-mandelbrot-set) | `python3 -B examples/mandelbrot.py` | under a second | two 1920×1280 PNGs in `examples/out/` |
| [A model that makes up words](#a-model-that-makes-up-words) | `python3 -B examples/words.py` | about a minute | 30 made-up words |
| [Matrix-multiply benchmark](#performance-eight-ways-to-multiply-matrices) | `python3 bench/matmul_ladder.py --quick` | a few seconds | GFLOP/s of the eight versions at N = 256 to 1024 |

`-I` (isolated mode) is explained under [MNIST data](#mnist-data); `-B` only stops Python from writing `.pyc` files. `examples/out/` is git-ignored.

### MNIST data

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

**Why the MNIST example runs with `-I`.** These files come from the internet. `-I` (isolated mode) starts Python without the script's folder on the import path, ignores `PYTHON*` environment variables and leaves out user site-packages. That narrows what the process that opens downloaded data can import: the standard library, installed packages, and the repo root, which the script adds itself so that it can find `opencuda`. The loader itself only uses `gzip` and `np.frombuffer`: no pickle, nothing that can run code. One side effect: packages installed with `pip install --user` are invisible under `-I`.

### Text for the GPT

The repo ships no text to train on. There are two ways to get some:

- **Offline.** Run `examples/tiny_gpt.py` without `--text`. It looks for `data/tinyshakespeare.txt` first; if that isn't there, it saves this Mac's zsh manual (`man zshall | col -b`) as `data/zsh_manual.txt` and trains on that.
- **To reproduce the GPT numbers below.** Download five public-domain English translations of Plato and Aristotle from MIT's [Internet Classics Archive](https://classics.mit.edu/) and clean them up with `examples/prepare_philosophy.py`:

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

- **What you get.** On 2026-12-03 the five files were 680,821, 764,021, 467,402, 619,107 and 82,726 bytes, in the order above. The cleaned text has 2,563,790 characters, 81 of them different.
- **What the preparation script does.** It removes the site's header and copyright footer, and Jowett's own introduction in front of the *Republic*, keeping only the works themselves; it drops the rules between books and squeezes runs of blank lines. Then it puts the first 90% of every work first and the last 10% of every work at the end. `tiny_gpt.py` keeps the last 10% of the file for validation, so the validation text is roughly the last 10% of each of the five works, not just the end of the last one.
- **Translators and copyright.** Jowett translated the *Republic* and the *Laws*, W. D. Ross the *Nicomachean Ethics* and the *Metaphysics*, S. H. Butcher the *Poetics*. All five translations were published in 1908 or earlier and are in the public domain in the United States. The site claims copyright on its own formatting, so the text stays out of the repo (`data/` is git-ignored).
- **Why `-I` again.** Both scripts read downloaded files, so they run in isolated mode for the same reason as the MNIST example.

## Architecture

### The four layers

A GPU program has a part that runs on the GPU and a part that runs on the CPU and tells the GPU what to do. CUDA's stack has four layers. This repo builds its own version of each, and each layer only calls the one directly below it. The GPT, RL and mixed-precision parts are separate files on the same four layers.

| Layer | In plain words | In CUDA | In this repo |
|:--|:--|:--|:--|
| **1 kernel** | The function that runs on the GPU. The GPU starts thousands of copies at once; each copy is a *thread* and uses its index to pick the element it works on. | a `__global__` function in CUDA C++ | `opencuda/layer1_kernels/*.metal` (20 files), plus the CUDA dialect shim `opencuda/layer1_cuda_dialect.py` |
| **2 runtime** | CPU-side calls that reserve GPU memory (memory no longer in use stays in a cache for the next request), copy data in and out, launch a kernel and wait for it. | libcudart: `cudaMalloc`, `cudaMemcpy`, `kernel<<<grid, block>>>(...)`, `cudaDeviceSynchronize` | `opencuda/layer2_runtime.py` |
| **3 library** | Ready-made operations built from kernels, so the layers above never think about threads: matrix multiply, add, ReLU, sums, softmax cross-entropy; for the GPT also batched matrix multiply, causal softmax, LayerNorm and an AdamW step; for RL the CartPole step, action sampling, returns and a weighted cross-entropy; for mixed precision a matrix multiply with half-precision inputs, and a `Linear` that adds the bias, the residual and ReLU before writing its output. | cuBLAS (linear algebra), cuDNN (neural-network operators) | `opencuda/layer3_blas.py`; GPT: `opencuda/layer3_transformer.py`; RL: `opencuda/layer3_rl.py`; mixed precision: `opencuda/layer3_half.py` |
| **4 framework** | Tensors that remember how they were computed, so `loss.backward()` can find every gradient, with layers and optimizers on top. | PyTorch | `opencuda/layer4_autograd.py`, `opencuda/layer4_nn.py`; GPT: `opencuda/layer4_transformer.py`; RL: `opencuda/layer4_rl.py`; the matrix-multiply backend switch and mixed precision: `opencuda/layer4_half.py` |

`opencuda/_metal.py` is plumbing, not a layer: it is the only file that talks to Objective-C (through pyobjc-core) to reach the Metal API.

Words used in the rest of this README:

- **Thread, block, grid.** A kernel launch starts a *grid* of *blocks*. A block is a group of threads that can share fast on-chip memory and wait for each other. Metal calls a block a *threadgroup*.
- **Warp, SIMD-group.** 32 threads of a block that execute instructions together. CUDA says warp, Metal says SIMD-group. It is 32 wide on the M5 Max these numbers come from, too.
- **Global memory, shared memory.** Global memory is the large GPU memory every thread can reach (Metal: the `device` address space). Shared memory is a small on-chip memory private to one block (Metal: `threadgroup`). On Apple silicon the CPU and GPU use the same physical memory (*unified memory*), so "copying to the GPU" is an ordinary memory copy.

### Rules the code keeps

- Each layer calls only the one below it: 4 → 3 → 2 → 1.
- Nothing on the compute path uses MLX, MPS (Metal Performance Shaders), Accelerate or PyTorch. numpy only loads data on the CPU and serves as the reference in tests; in the GPT example it also computes the count-table baselines and picks each generated character from the scores the GPU returns, and in the RL example it generates the random numbers that are uploaded to the GPU.
- Tensors, parameters and gradients are float32 throughout, because Apple GPUs have no 64-bit floating point. float64 input gets an error that says so. The one place lower precision appears is mixed precision: the two inputs of a matrix multiply are converted to half on the GPU for the multiply, and the result is still float32 (see [Training speed](#training-speed)).

## Examples

### Write a kernel: SAXPY

SAXPY computes `y = a·x + y` over a million floats with one kernel and one launch. The kernel is `opencuda/layer1_kernels/saxpy.metal`, and every step of `examples/saxpy.py` has the CUDA version in a comment beside it.

<table>
<tr><th>CUDA (<code>examples/cuda_dialect.py</code>)</th><th>MSL (<code>opencuda/layer1_kernels/saxpy.metal</code>)</th></tr>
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

The CUDA column is the source string in `examples/cuda_dialect.py`; the header comment of `saxpy.metal` has the same kernel. The body is the same on both sides. The differences, as that header lists them:

1. `__global__` becomes `kernel`.
2. Every pointer names its address space. `device` is CUDA's global memory. Scalars such as `n` and `a` become `constant` references, which the CPU fills in with `setBytes`; a struct passed by value (`constant S& s`, used by the AdamW that updates several parameters in one launch) is copied in whole the same way, as long as it is under 4 KB. Each parameter gets a numbered slot, `[[buffer(i)]]`, and the CPU binds arguments by slot.
3. `threadIdx`, `blockIdx` and `blockDim` are not global variables but parameters with attributes, and a kernel declares only the ones it uses. The Chinese comment on the index line says that `block_idx * block_dim + thread_idx` already exists as the attribute `[[thread_position_in_grid]]`, which the other kernels use directly.

`if (i < n)` is there because the grid is rounded up to whole blocks: the last block can have threads past the end of the array, and they do nothing.

On the CPU side the launch looks like this (`examples/saxpy.py`):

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
| `cudaMalloc(&d_x, nbytes)` | `d_x = rt.malloc(nbytes)` | A Metal buffer in shared storage, visible to CPU and GPU. Taken from the cache when one of the same size is there, with old data in it |
| `cudaMemcpy(d_x, x, nbytes, cudaMemcpyHostToDevice)` | `rt.memcpy_htod(d_x, x)` | Waits for earlier kernels, then an ordinary copy |
| `cudaMemcpy(y, d_y, nbytes, cudaMemcpyDeviceToHost)` | `rt.memcpy_dtoh(y, d_y)` | Waits for the GPU, then copies |
| `saxpy<<<grid, block>>>(n, a, d_x, d_y)` | `saxpy.launch(grid, block, np.uint32(n), a, d_x, d_y)` | Asynchronous, like `<<<>>>`: recorded into the open command buffer, committed in batches; returns a `Launch` |
| `cudaDeviceSynchronize()` | `rt.synchronize()` | Commits the pending launches, then waits; kernel errors are reported here |
| `cudaEventElapsedTime(&ms, start, stop)` | `launch.elapsed_ms()` | From the GPU start and end timestamps of the command buffer the launch is in: the whole batch, unless you call `rt.set_launch_batch(1)` first |
| `cudaFree(d_x)` | `rt.free(d_x)` | Really gives the memory back; it doesn't go into the cache |
| `cudaMemPoolTrimTo` (on the memory pool of `cudaMallocAsync`) | `rt.empty_cache()` | Gives back every unused buffer in the cache; in PyTorch, `torch.cuda.empty_cache()` |
| nvcc or NVRTC, then `cuModuleGetFunction` | `rt.load_module("saxpy.metal").kernel("saxpy")` | Compiled from source at run time |

The output (in Chinese: device, sizes, largest difference from numpy, GPU time, check passed):

```text
设备: Apple M5 Max
n = 1048576,grid = 4096 个 block,block = 256 个线程
和 numpy 的最大误差:0
GPU 耗时:0.166 ms
对拍通过
```

The GPU time changes from run to run: it is a single launch, and the GPU may not have clocked up yet. The [matrix-multiply benchmark](#performance-eight-ways-to-multiply-matrices) does timing properly. The difference from numpy is exactly 0, and the reason is worth knowing. The GPU compiler may turn `a * x[i] + y[i]` into one FMA (fused multiply-add: multiply and add with a single rounding at the end), while numpy rounds after the multiply and again after the add. Here `a` is 2, and multiplying by 2 never rounds, so both give bit for bit the same result. With `a = 1.7` the difference would be around 1e-7.

What differs from CUDA at the runtime layer (each point is written up in the docstrings of `layer2_runtime.py`):

- **Unified memory.** `memcpy_htod` is an ordinary copy within unified memory; nothing goes over PCIe, the bus between a CPU and a separate graphics card. It still waits for earlier kernels first, as `cudaMemcpy` does on the default stream (a stream is CUDA's queue of GPU work that runs in order).
- **Record, then commit.** CUDA's `<<<>>>` goes straight into a stream. In Metal you take a command buffer from a queue, record the pipeline, the buffers and the threadgroup counts into it, and commit it. Here one command buffer stays open: each launch records one dispatch into it and returns, and the command buffer is committed every 16 launches. A launch whose buffers add up to 16 MB or more is committed right away, so that large kernels can still overlap on the GPU (`rt.set_isolate_large(True)` also keeps it out of the command buffer that holds the small kernels pending before it; which is faster depends on the workload, and it is off by default). Whatever is pending is also committed whenever the host waits for results (`synchronize()`, `memcpy_*`, `view()`). Creating and committing a command buffer for every launch cost so much host time that the GPU sat idle half the time when training small models. `rt.set_launch_batch(1)` (or the environment variable `OPENCUDA_LAUNCH_BATCH=1`) goes back to one command buffer per launch. CUDA's public API has no such automatic batching; its way to submit a series of kernels at once is a CUDA Graph, which you record explicitly first.
- **Order.** CUDA runs the operations of one stream one after another. Within one command buffer, the dispatches also run one after another, in the order they were recorded (the encoder is the default serial kind). Between command buffers, a Metal queue only promises that they *start* in commit order. That a kernel sees the previous kernel's writes comes from hazard tracking on the buffers: Metal notes which command writes a buffer and makes later commands that use that buffer wait until the write is done. So results match CUDA, but the timings of independent launches can overlap.
- **Errors.** `rt.synchronize()` reports a failed kernel and then clears the error. The report lists the kernels in the failed command buffer; with batching it can't tell which of them failed. In CUDA, errors such as an illegal address are sticky: every later CUDA call returns the same error, and only restarting the process clears it.
- **Floating point.** Metal compiles with fast math by default, which lets the compiler bend the IEEE 754 rules for speed. This repo switches to safe math and precise math functions, to match nvcc's defaults. That still doesn't make results bit for bit identical to what nvcc would produce, for more than one reason: the two compilers may fuse different multiply-adds into FMAs, the math functions have different error bounds (counted in ULPs, units in the last place), and the rules for denormal numbers (the tiny values closest to zero) and for rounding differ; the Metal Shading Language Specification, for one, allows denormals to be flushed to zero. The CUDA dialect shim lists these under "known non-guarantees" in its docstring.
- **A caching allocator.** `cudaMalloc` itself doesn't cache; PyTorch's caching allocator lives in the framework. Here it is in layer 2, because only the destructor of a `DeviceBuffer` knows for certain that nobody uses it any more: when the last Python reference to a `DeviceBuffer` goes away, its Metal buffer goes into the cache, and the next `malloc` of the same number of bytes takes it from there. An explicit `free()` really gives the memory back. `empty_cache()` gives back everything in the cache, like `torch.cuda.empty_cache()`; the closest thing in the CUDA runtime is calling `cudaMemPoolTrimTo` on the memory pool of `cudaMallocAsync`. `memory_allocated()` includes the cache, so it corresponds to `torch.cuda.memory_reserved()`. Why cache at all: the output of every operation is a freshly `malloc`ed buffer, and a kernel writes into newly allocated memory at only about 50 GB/s (for a 100 MB buffer, 2.3 ms when new, 0.35 ms when reused); without the cache, training the GPT with half precision was only 7–10% faster than with float32 `mpp` on the largest configuration, and slower than it on the smaller ones.
- **Reused memory holds old data, and may still be in use.** `cudaMalloc` doesn't clear memory either (its documentation: "The memory is not cleared"), so every kernel writes its whole output and never counts on it starting at 0. A reused buffer may still be read or written by kernels in the queue. On the GPU, the new reads and writes run after them (in recording order within a command buffer, through hazard tracking between command buffers), so results are right; on the host, `view()` calls `synchronize()` before handing out a view, and a buffer that has handed out a view never goes into the cache. The cost is that kernels that could have overlapped on the GPU now run one after another. That is why a single buffer over 256 MB isn't cached (otherwise CartPole is 13% slower), and training the GPT with the `naive` matrix multiply is still 5% to 9% slower. The cache holds at most a quarter of the GPU's recommended working set (7.0 GiB on the test machine). It doesn't evict sizes that go unused, and a failed allocation doesn't empty the cache and try again.

### Train an MNIST classifier

A 784 → 128 → 10 network learns to read handwritten digits, with the forward pass, backward pass and parameter updates all on the GPU. This section shows what each layer does during one training step, and what autograd does.

```sh
python3 -I examples/mnist_mlp.py
```

```text
训练样本 60000,测试样本 10000,batch 64,lr 0.1,epochs 1
epoch 1:平均 loss 0.2636,训练 0.5 秒(119349 样本/秒)
测试集准确率:96.12%(9612 / 10000)
```

In English: 60,000 training and 10,000 test images, batch 64, learning rate 0.1, one epoch; mean loss 0.2636, 0.5 s of training (about 119,000 images per second); test accuracy 96.12% (9,612 of 10,000).

- **Result.** On the M5 Max one epoch (one pass over the training set) trains in about 1 second and reaches 96.12% on the test set. The seconds vary a little from run to run.
- **Input normalization.** The inputs are normalized exactly as in [PyTorch's official MNIST example](https://github.com/pytorch/examples/blob/main/mnist/main.py), `Normalize((0.1307,), (0.3081,))`: subtract the mean pixel value of the training set and divide by its standard deviation. With only the division by 255, the same run gives 92.86%. To be clear about the order: the normalization was added after seeing 92.86%.
- **Options.** `--epochs` (default 1), `--limit N` (use only the first N training images), `--lr` (default 0.1), `--data` (default `data/mnist`).

The training loop reads almost like PyTorch. Each line on the left is from `examples/mnist_mlp.py`, and the right column is the PyTorch line written next to it in the file:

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
| 2 runtime | Launches are recorded into one command buffer and committed 16 at a time. Within a command buffer they run in recording order; between command buffers, order comes from hazard tracking: the update of a weight waits until every kernel that reads that weight has finished. `item()` waits for every kernel submitted so far. | `layer2_runtime.py` |
| 1 kernel | The kernels in `matmul_naive.metal`, `bias.metal`, `elementwise.metal` (ReLU, its backward, and the fill that starts the backward pass at 1), `softmax_xent.metal`, `reduce_sum.metal`, `transpose.metal` and `saxpy.metal`. | `layer1_kernels/` |

Where this differs from PyTorch on purpose (each one is written next to the code):

- **`.grad` is replaced, not accumulated.** `backward()` creates fresh gradients, and `SGD.step()` sets `.grad` to `None` after using it, so there is no `zero_grad()`. Together that matches PyTorch's `zero_grad(set_to_none=True)`, `backward()`, `step()`, except that PyTorch keeps `.grad` after the step.
- **One backward per graph.** The graph is taken apart as `backward()` walks it, so memory is freed at once. There is no `retain_graph`.
- **No version check on in-place updates.** Calling `step()` after building a graph and before its `backward()` silently computes gradients with the updated weights.
- **`relu(NaN)` is 0**, as with CUDA's `fmaxf`, while `torch.relu(NaN)` stays NaN. NaN can therefore hide inside the network; the script checks that the loss is finite.
- **`Linear` stores its weight as `[in, out]`**, the transpose of PyTorch's `[out, in]`, so the forward pass is plain `x @ W`.
- **Labels are `uint32`** (PyTorch uses int64). A label out of range gives a NaN loss, and NaN gradients for that row.

### Pre-train a small GPT

A character-level GPT learns to continue English text one character at a time. GPT here means the decoder-only transformer of GPT-2, made much smaller: the model reads a stretch of text and, at every position, scores each possible next character. As with the MNIST classifier, the forward pass, the backward pass and the parameter updates all run on the GPU, through the same four layers. This section covers the operations a transformer needs beyond the MNIST network, how attention breaks down into a few ordinary kernels, what AdamW does on the GPU, and what makes training fast.

```sh
python3 -I examples/tiny_gpt.py --text data/philosophy.txt
```

How to get `data/philosophy.txt` is under [Text for the GPT](#text-for-the-gpt). The code is in `examples/tiny_gpt.py` (the training script), `opencuda/layer4_transformer.py` (the model), `opencuda/layer3_transformer.py` (the library calls under it) and three kernel files, `attention.metal`, `layernorm.metal` and `adamw.metal`, whose headers explain each kernel.

After training, the weights are saved to `examples/out/tiny_gpt.npz` (about 2.5 MB with the default settings; `--save` picks another path, and every training run overwrites it). From then on there is no need to train again. Load them and continue from an opening of your own; generating 500 characters takes about a second:

```sh
python3 -I examples/tiny_gpt.py --load examples/out/tiny_gpt.npz --prompt "What is justice?"
```

The loaded weights are bit-identical to the ones training ended with: with the same seed, the text it writes matches what the training run generated, character for character. The model continues text; it doesn't answer questions. It knows only the characters that occur in the training text (81 for this one), and a `--prompt` with any other character is an error. The file holds the model's shape, its character table and every parameter, and not the optimizer's state.

Words used in this section:

- **Character-level.** The model's vocabulary is the set of characters that occur in the text, 81 for this corpus. It sees each character as a number from 0 to 80 and outputs 81 scores (*logits*) for the next one.
- **Loss in nats.** The loss is the cross-entropy of the next character, computed with the natural logarithm, so its unit is the nat. Guessing uniformly among 81 characters gives ln 81 = 4.3944. Lower is better.
- **Attention.** Each position takes a weighted average of information from positions before it, with weights computed from the data. *Causal* means a position sees only itself and earlier positions, so the model can't peek at the character it is supposed to guess. *Heads* are independent attention computations run side by side, each on a slice of the vector.
- **LayerNorm.** Rescales each position's vector to mean 0 and variance 1, then multiplies it by a learned γ and adds a learned β.
- **AdamW.** An optimizer that keeps two running averages per parameter, of the gradient and of its square, scales each step by them, and shrinks the weights a little every step (*weight decay*). The formulas are at the top of `adamw.metal`.

#### The model and the training loop

Default settings: context 64 characters, width 128, 4 heads, 3 layers, an MLP of width 512 inside each layer, 624,081 parameters. Batch 64. AdamW with a peak learning rate of 0.003: it rises linearly over the first 100 steps, then follows a cosine down to a tenth of the peak; weight decay 0.01. 3,000 steps.

Each line on the left is from `examples/tiny_gpt.py`, and the right column is the PyTorch equivalent, as the comments in the file write it where they do:

| Step | This repo | PyTorch |
|:--|:--|:--|
| Model | `model = GPT(V, T, width=args.width, heads=args.heads, layers=args.layers, seed=0)` | `model = GPT(...).to("cuda")` |
| Optimizer | `opt = AdamW(model.parameters(), lr=args.lr)` | `opt = torch.optim.AdamW(model.parameters(), lr=...)` |
| Forward | `loss = cross_entropy(model(x), Tensor.from_numpy(y))` | `F.cross_entropy(model(x).view(-1, V), y.view(-1))` |
| Backward | `loss.backward()` | `opt.zero_grad(); loss.backward()` |
| Update | `opt.step()` | `opt.step()` |
| Next character | `logits = model(np.array([ids[-T:]])).numpy()[-1].astype(np.float64) / args.temperature`, then softmax and a draw with numpy on the host | `logits = model(idx)[:, -1, :] / temperature`; `idx_next = torch.multinomial(F.softmax(logits, -1), 1)` |

The model itself, `GPT.__call__` in `layer4_transformer.py`:

```python
x = one_hot(idx, self.vocab) @ self.token_table             # [B·T × C]
x = add_position(x, self.position_table, batch)
for block in self.blocks:
    x = block(x, batch)
return self.head(self.ln_f(x))
```

Each block is pre-LN, as in GPT-2: `x = x + attention(LN1(x))`, then `x = x + MLP(LN2(x))`, where the MLP is Linear(C, 4C) → ReLU → Linear(4C, C).

- **Options.** `--text`, `--steps` (default 3000), `--lr` (peak, default 3e-3), `--batch`, `--context`, `--width`, `--heads`, `--layers`, `--eval-every` (default 500), `--chars` (how many characters to generate at the end, default 500), `--temperature` (default 0.8), `--seed` (the sampling seed for generation, default 3), `--prompt` (the text to continue from; a single newline if omitted), `--save` (where the weights go after training, default `examples/out/tiny_gpt.npz`; an empty string turns saving off), `--load` (skip training and generate from saved weights), `--matmul` (the matrix-multiply backend for training, default `half`, see [Training speed](#training-speed); the backends of the matrix-multiply benchmark are also accepted, such as `naive` and `mpp`, which stay float32 throughout; `half` and `mpp` need macOS 26 or later).
- **`--matmul` is for training only.** It covers training and the evaluations during training; the generation at the end always uses `naive`. Generation computes one sequence at a time, so its time goes into the number of kernel launches, and the extra conversions make half slower (measured when mixed precision first went in: 2,000 characters took 6.7 seconds with half and 4.5 with `naive`; both are faster now and have not been measured again). Because generation ignores `--matmul`, the text generated from loaded weights matches what the training run generated, byte for byte, whichever backend trained them.
- **Validation split.** The first 90% of the text is for training, the last 10% for validation, cut as one piece, not shuffled.

#### Attention as ordinary kernels

PyTorch does multi-head causal attention in one call, `F.scaled_dot_product_attention(q, k, v, is_causal=True)`. Here it is spelled out (`Block.attention` in `layer4_transformer.py`):

```python
q, k, v = (split_heads(f(h), batch, self.heads) for f in (self.query, self.key, self.value))
scores = bmm(q, k, transpose_b=True)                       # (B·H, T, T)
weights = causal_softmax(scores, 1.0 / math.sqrt(q.shape[2]))
return self.proj(merge_heads(bmm(weights, v), batch))      # (B·H, T, D) → [B·T × C]
```

Activations are kept as 2-D arrays `[B·T × C]`: B sequences of T positions, C numbers per position. Only inside attention are they `(B·H, T, D)`, one group per sequence and head, with D = C / H. Step by step:

1. Three `Linear` layers (the same matrix multiply and bias kernels as the MNIST network) make the queries q, keys k and values v.
2. `split_heads` rearranges `[B][T][H][D]` into `[B][H][T][D]` with the `permute0213` kernel, which swaps the middle two of four axes.
3. `bmm(q, k, transpose_b=True)` computes the T×T table of scores for all B·H groups in one launch. The transpose is not a copy: the kernel reads k with different strides.
4. `causal_softmax` scales the scores by 1/√D and turns each row into weights that add up to 1, over the positions up to and including the row's own. The other entries are written as exact zeros.
5. `bmm(weights, v)` mixes the values, `merge_heads` puts the heads back side by side with the same `permute0213`, and a last `Linear` projects the result.

That is how the float32 backends do it. Under mixed precision (`--matmul half`, the default for training in the GPT example) the whole stretch becomes a single operation in the graph; with the switches described under "Only half for some intermediates" turned off it computes bit for bit the same numbers as the steps above, and with them on (the default) its backward pass rounds two more things to half. See "Attention as one operation" under "Mixed precision" below.

#### What the GPT parts add

Seven kernels in three files, one file in layer 3 and one in layer 4; these five files come to 731 lines (not counting `adamw_multi.metal`, added later; see the last row of the table). Everything else is shared with the MNIST network: `Linear`'s matrix multiply and bias, the residual `add`, ReLU, cross-entropy, and `column_sum` for LayerNorm's backward pass. The CUDA and PyTorch counterparts below are copied from the kernel headers and the docstrings, which were checked against the official documentation.

| Kernel (file) | What it does | Counterpart |
|:--|:--|:--|
| `permute0213` (`attention.metal`) | Swaps the middle two of four axes: `[n0][n1][n2][n3]` → `[n0][n2][n1][n3]`. Splits and merges heads; its backward pass is the same swap the other way. | PyTorch: `x.permute(0, 2, 1, 3).contiguous()`. No cuBLAS function. Closest in cuDNN: `cudnnTransformTensor`, with the input's strides written in the swapped order; it is deprecated as of cuDNN 9.0. |
| `bmm` (`attention.metal`) | A batch of matrix multiplies, `C[g] = op(A[g])·op(B[g])`; the grid's z coordinate picks the group g. Transposes by changing strides. This is the float32 path; with mixed precision, layer 4's `bmm` goes to `half.metal` instead. | `cublasSgemmStridedBatched`; PyTorch: `torch.bmm` |
| `causal_softmax_forward`, `causal_softmax_backward` (`attention.metal`) | Softmax of scale·x along each row, where row r sees only its first r % T + 1 entries and the rest are 0. The backward pass uses the forward pass's output instead of recomputing it. | No single cuDNN call for the forward pass: `cudnnSoftmaxForward` has no mask, and its alpha scales the output, not the input. The backward pass corresponds to `cudnnSoftmaxBackward` with alpha = scale and beta = 0. PyTorch: `(x * scale).masked_fill(mask, float("-inf")).softmax(-1)`. |
| `layernorm_forward`, `layernorm_backward` (`layernorm.metal`) | LayerNorm of each row with ε = 1e-5. The forward pass saves each row's mean and 1/√(variance + ε) for the backward pass, which writes dy·x̂ per element and leaves the sums for γ and β to `column_sum`. | PyTorch: `torch.native_layer_norm`, which also returns (y, mean, rstd), and the aten operator `native_layer_norm_backward`. No cuBLAS counterpart. The legacy cuDNN API's `cudnnNormalizationForwardTraining` has only per-activation and per-channel modes, so no direct counterpart there either. |
| `adamw` (`adamw.metal`) | One AdamW step, in place, one thread per element of a parameter. | The `step()` of `torch.optim.AdamW`. cuBLAS and cuDNN have no optimizers. |
| `adamw_multi` (`adamw_multi.metal`) | The same step for up to 7 parameters in one launch, each with its own step count; every element is computed exactly as in `adamw`, bit for bit. `AdamW` uses it by default. | The `step()` of `torch.optim.AdamW(..., fused=True)`. |

Two of these are derived from the documentation's definitions rather than stated in it: `cudnnTransformTensor` used as a permute, and `cudnnSoftmaxBackward` with alpha = scale.

Layer 3, `layer3_transformer.py`, has one function per kernel above (`permute0213`, `bmm`, `causal_softmax`, `causal_softmax_backward`, `layer_norm`, `layer_norm_backward`, `adamw_step`). Like `layer3_blas.py`, each picks the kernel, works out the grid and launches it. Layer 4, `layer4_transformer.py`, builds the operations, modules and optimizer on top, named after their PyTorch counterparts:

| This repo | PyTorch |
|:--|:--|
| `add(a, b)`, for the residual connections | `a + b` |
| `add_position(x, table, batch)` | `x + pos_emb(torch.arange(T))` |
| `layer_norm`, `LayerNorm` | `F.layer_norm`, `nn.LayerNorm` |
| `split_heads`, `merge_heads` | `x.view(B, T, H, D).transpose(1, 2)`; `y.transpose(1, 2).contiguous().view(B, T, C)` |
| `bmm(a, b)`, `bmm(a, b, transpose_b=True)` | `torch.bmm(a, b)`, `torch.bmm(a, b.transpose(1, 2))` |
| `causal_softmax(x, scale)` | `(x * scale).masked_fill(mask, float("-inf")).softmax(-1)` |
| `one_hot(indices, classes)` | `F.one_hot(idx, classes).float()` |
| `Block` | No such class. Closest: `nn.TransformerEncoderLayer(C, H, 4C, dropout=0, norm_first=True)` with a causal mask. |
| `GPT` | No such class. The structure follows GPT-2 and nanoGPT. |
| `AdamW` | `torch.optim.AdamW`, with the same defaults |

#### Where it differs from PyTorch and nanoGPT

- **The embeddings need no new kernel.** PyTorch's `nn.Embedding` looks rows up in a table, and its backward pass adds each position's gradient back into the row it came from. When one character occurs many times, many threads add into the same row, which on a GPU needs atomic adds, or sorting first. Here the token embedding is `one_hot(idx) @ table`: the forward pass picks out the same rows, and the backward pass is an ordinary matrix multiply, with no race. The cost is vocab-times more multiplications, mostly by zero, and the one-hot array is built on the host, which adds a sync point to every forward pass. The position embedding reuses the `add_bias` kernel. The position table gets a gradient only when the sequence is exactly as long as the context, which is always the case in training.
- **Structure.** Pre-LN, ReLU where GPT-2 uses GELU, no dropout, and the output layer doesn't share its weights with the token embedding.
- **AdamW decays every parameter**, LayerNorm's γ and β and all biases included; nanoGPT leaves those out of weight decay. PyTorch's `AdamW` does the same as here when handed one list of parameters. Each parameter counts its own steps, like PyTorch's `state["step"]`, and `step()` sets `.grad` to `None` afterwards, like `SGD` in `layer4_nn.py`. By default `step()` updates up to 7 parameters per launch (`adamw_multi`; turning off `layer4_transformer.FUSE_ADAMW` goes back to one launch per parameter), bit for bit the same either way.
- **LayerNorm's variance takes two passes**, first the mean, then the mean of the squared differences. The one-pass formula, the mean of the squares minus the square of the mean, subtracts two large numbers when the mean is large compared with the spread, and the significant digits cancel. Its ε is fixed at 1e-5.

#### GPT results

Measured on the M5 Max (macOS 27.2.1) with `data/philosophy.txt`. Losses are in nats, and lower is better.

**Default settings** (the command above, training with the default `--matmul half`). The 3,000 training steps took 7.2 seconds, not counting the evaluations in between: 419.6 steps, or about 1.72 million characters, per second. The whole command, with the evaluations and the generation, takes about 8 seconds. On the whole validation set, the same characters for every row:

| Model | Validation loss |
|:--|--:|
| Uniform guess among 81 characters | 4.3944 |
| Count table of the previous 1 character | 2.3496 |
| Count table of the previous 3 characters | 1.5704 |
| GPT, default settings | 1.2206 |

A count table is the simplest model that learns from data: for each context of 1 or 3 characters, it counts how often each character followed that context in the training text. Every count starts at 1, so no character gets probability 0. The GPT looks up to 64 characters back.

During training the script prints the validation loss on a fixed 32,768-character slice of the validation set every 500 steps. Because it is a slice, the last value is not the 1.2206 above:

| Step | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 |
|:--|--:|--:|--:|--:|--:|--:|
| Validation loss on the slice | 1.5481 | 1.3882 | 1.3210 | 1.2780 | 1.2533 | 1.2362 |

The start of the generated text, at temperature 0.8 (the scores are divided by 0.8 before the softmax, which makes likely characters a little more likely), unedited:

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

Running the same command twice gives byte-identical output apart from the reported timings. With float32 backends instead, also 3,000 steps: `--matmul mpp` trains in 26.1 seconds to a loss of 1.2202, and `--matmul naive` in 81.6 seconds to 1.2202.

**Larger settings**, `--steps 6000 --context 128 --width 192 --heads 6 --layers 4`: 1,835,601 parameters, 47.3 seconds of training (126.8 steps per second), validation loss 1.1323 on the whole validation set; the same command with `--matmul mpp` takes 204.9 seconds and reaches 1.1298. Its windows are 128 characters long, so its validation set leaves out the last 64 of the characters the count tables above were scored on. It starts to overfit after about 4,000 steps: on the fixed validation slice the loss was 1.1837 at step 4,000 and rose to 1.2094 by step 6,000, while the training loss kept falling. This overfitting stretch is sensitive to differences in the last bits: with the same settings, splitting the weight gradients along K into 1, 2, 4, 8 or 16 segments (which only changes the order of the additions; 8 is the default) moves the final loss on the whole validation set between 1.1295 and 1.1340. The script doesn't keep the best weights seen along the way. A passage it generated, unedited:

```text
But none of the sort: in order to make us the assent shall be more
to use the same whenever in the property is in a sense the happy and
been determined by you, by you ought to produce under the latter and
preserve at the procreation of the city shall command what is the
sort of any court or friends, as the inference of the hool deed in
such a principle, but the one is the man not of the things that are
prior in no respect of capacity, but movement in something that cannot
```

To be clear about what this is: a small character-level model. It has learned spelling, sentence shapes and the style of the translations, not meaning. What it writes is plausible-looking nonsense.

#### Training speed

On 2026-12-03, with everything in float32 and the level-1 `naive` matrix multiply, the default command trained in 101.3 seconds (validation loss 1.2218). On 2026-12-04, once mixed precision was in, it took 37.7 seconds (1.2206); after seven more rounds of optimization it takes 7.2 seconds (1.2206). The larger settings went 846.8 seconds (1.1311), 113.3 seconds (1.1292), 47.3 seconds (1.1323). Three changes did the first part: `column_sum` now sums in segments, matrix multiplies use mixed precision, and layer 2 has a caching allocator. The second part is in "Seven rounds of optimization" below and the nine points about mixed precision.

The table below is training speed measured separately (the script that measured it is not in the repo): batch 64, random data, steps per second. "Before" is `naive` with the old `column_sum`; the last three columns are the current code with only the matrix-multiply backend changed.

| Settings | Parameters | Before | `naive` | `mpp` | `half` |
|:--|--:|--:|--:|--:|--:|
| context 64, width 128, 4 heads, 3 layers (default) | 624,081 | 28.4 | 36.7 | 114.8 | 419.6 |
| context 128, width 192, 6 heads, 4 layers | 1,835,601 | 7.0 | 7.81 | 29.1 | 127.5 |
| context 256, width 384, 6 heads, 6 layers | 10,808,145 | about 0.8 | 0.74 | 3.66 | 16.91 |

In the three rows half is 3.7, 4.4 and 4.6 times as fast as `mpp`.

**Seven rounds of optimization.** When mixed precision first went in, the `half` column above read 82.4 / 53.5 / 9.42. The rounds after that were each measured in one process against the previous round's code, taking turns, and counted only once every test passed and the loss on the real corpus agreed. The table below was measured after the last round (2026-12-05) with the code of every round loaded into one process: same method as the table above, steps per second, the factor over the start in parentheses, and the three columns are the three settings above. What each round did is in the nine points about mixed precision below and at the end of [the SAXPY section](#write-a-kernel-saxpy).

| Round | What it did | Default settings | Second row's settings | Third row's settings |
|:--|:--|--:|--:|--:|
| start | mixed precision just wired in | 83.2 (1.00×) | 54.9 (1.00×) | 9.45 (1.00×) |
| 1 | layer 2 records launches into one command buffer, committed 16 at a time | 175.3 (2.11×) | 56.8 (1.03×) | 9.25 (0.98×) |
| 3 | bias, residual and ReLU inside the matrix multiply; weight gradients split along K | 219.8 (2.64×) | 70.1 (1.28×) | 10.60 (1.12×) |
| 4 | the backward pass reads and writes the gradients fewer times | 270.6 (3.25×) | 90.8 (1.65×) | 11.97 (1.27×) |
| 5 | attention as one operation | 323.2 (3.88×) | 111.2 (2.03×) | 15.45 (1.63×) |
| 6 | fewer launches | 397.7 (4.78×) | 111.8 (2.04×) | 15.38 (1.63×) |
| 7 | only half for some intermediates; the MLP as one operation | 424.6 (5.10×) | 127.6 (2.32×) | 16.97 (1.80×) |

Round 2 changed only the RL example (its matrix multiply now defaults to `mpp`, 43 seconds of training → 12), so the GPT numbers did not move and it is not in the table. Rounds 1, 4, 5 and 6 change no value at all: the training loss and the parameters are bit-identical. Round 3 changed the order in which the weight gradients are added up; round 7 added three places that round to half. The smallest size was limited by the number of kernel launches (about 440 per step then, 138 now): round 1 doubled its speed, and every round after that added another 7% to 25%. The larger sizes are limited by memory bandwidth (at the largest size the buffers bound per step add up to 12 GB, down from 34 GB): rounds 1 and 6 did almost nothing for them, and their gain came from rounds 3, 4, 5 and 7.

**`column_sum` in segments.** The gradients of LayerNorm's γ and β and of every bias add up all the rows, column by column: in the GPT there are B·T rows, 4,096 to 16,384; in RL, 2,048,000. It used to be one thread walking down each whole column, so only as many threads as there are columns had work, and this kernel took 32% to 46% of the GPU time in GPT training. Now each column is cut into segments of 256 rows, one thread adds up one segment and writes a partial sum, and further rounds add those up until one segment is left, the way `sum_all` works (`bias.metal`, `layer3_blas.column_sum`). With 256 rows or fewer the result is bit for bit the same as before, so the MNIST and word-model numbers haven't changed; with more rows the order of the additions is different, and the GPT and RL numbers differ from before in the last digit or two.

**Mixed precision.** With `--matmul half`, every matrix multiply in layer 4 (`matmul` for `Linear` and the token embedding, `bmm` for attention, and their backward passes) converts its two inputs to half precision (16-bit floating point), multiplies them with Metal 4's `matmul2d`, accumulates in float and outputs float32. LayerNorm, softmax, additions, cross-entropy and AdamW, as well as the parameters and gradients, all stay float32. The kernel is in `half.metal`: the same `matmul2d` as level 7 of the matrix-multiply benchmark, with the same safe configuration, plus transpose flags and batching. The switch is `layer4_half.set_matmul(name)`; the library default is still `naive`, and only the GPT example turns `half` on for training by default. Nine things about how it is wired:

- **Convert once, use many times.** An activation computed in the graph is converted to half once, and the copy is kept on the Tensor: the same copy feeds the q, k and v `Linear` layers and serves both the forward and the backward pass. The gradient coming into the backward pass is also converted once and shared by dA and dB. Parameters and input data are converted at every forward pass and the copy is never kept on the parameter, because the optimizer changes parameters in place and a stored copy would go stale; the backward pass of the same step reuses the copy its forward pass made, which is also the value the forward pass actually used.
- **No explicit transposes in the backward pass.** dA = dC·Bᵀ and dB = Aᵀ·dC read the same half copy through `matmul2d`'s transpose flags; the float32 path first makes a transposed copy with `transpose`. Attention's `bmm` goes through `matmul2d` too, with one launch per batch.
- **Gradient scaling.** The loss is the mean over B·T positions, so its gradient carries a factor of 1/(B·T), and the gradients in the backward pass are all small. The smallest normal half value is 6.1e-5; below it are the denormals, which keep fewer and fewer significant digits. Without scaling, every gradient converted to half lands among the denormals: at B·T = 16,384, up to 99.8% of the nonzero elements of a gradient block become 0, and the parameter gradients are off by up to 0.92 relative. So the backward pass starts from a loss gradient of 2¹⁴, and the parameters divide it back out when they receive their `.grad`. For a parameter that gets a single gradient, the division is folded into the last round of the sum that produces it (the bias, LayerNorm and split weight gradients are all sums), instead of costing one extra launch per parameter; a parameter used twice still has its gradients added up first and divided afterwards. Dividing after the last addition is the same multiplication as before, so the results are bit for bit the same.
- **Bias, residual and ReLU inside the matrix multiply.** Each `Linear` in the GPT is one kernel launch (`linear_half*` in `half.metal`): `matmul2d` leaves its result in a `cooperative_tensor`, spread over the registers of the threadgroup's 128 threads, and each thread adds the bias, adds the residual where there is one (the attention output projection and the second MLP layer) and applies ReLU (the first MLP layer) to its own elements before writing them out. The first MLP layer also writes a half copy of its output in the same kernel, which the second one multiplies with directly (since the MLP became one node, below, it writes only the half copy). Done separately, the multiply, the bias, the ReLU, the residual add and the conversion to half each read and write the whole activation once more. The arithmetic is the same as doing the steps one by one, bit for bit; the backward pass uses the output as ReLU's mask, which lets through exactly what the input would have.
- **Weight gradients split along K.** The weight gradient dW = xᵀ·dC of a `Linear` has a small output (128×128 to 384×1536 in the GPT, 4 to 144 tiles of 64×64, one threadgroup each) and a long K = B·T (4,096 to 16,384), too few threadgroups to fill the GPU. When K divides by 8 and the output is at most 48 tiles (and only for single matrix multiplies, not attention's batched ones; with more tiles the GPU is already full and splitting is slower), K is cut into 8 pieces, computed as a batch of 8 multiplies on the same memory, and the 8 partial results are added up by a column sum. The order of the additions changes, so the gradients differ from before in the last digits.
- **Fewer passes over the gradients.** The backward pass is limited by memory bandwidth at the larger sizes and by kernel launches at the smallest, so several of its steps are merged, each bit for bit the same as before and each with its own switch in `layer4_half` for comparison. The first pass of a `Linear`'s backward is one kernel (`linear_grad*` in `half.metal`): it reads the incoming gradient (and, for the ReLU layer, the forward output as the mask), writes the half copy that both backward matrix multiplies read, and adds up the first round of the bias gradient on the way; before, ReLU's backward, the conversion to half and the column sum each read or wrote the whole gradient again. LayerNorm's backward no longer writes out dy·x̂ for a column sum to read back: one kernel recomputes it while summing the γ and β gradients. Where a residual connection sends two gradients to the same activation, the addition happens inside the kernel that produces the second one (LayerNorm's backward, or the `matmul2d` epilogue of the dx multiply where q, k and v share their input) instead of in a separate `add`. Every column sum in the backward pass loads 16 rows into registers before adding them in the original order: with few threads (4,096 rows by 128 columns is 2,048 threads), a thread that loads one value at a time spends most of its time waiting on memory.
- **Attention as one operation.** Attention used to be a dozen operations (the q, k and v `Linear` layers, three head splits, `bmm`, softmax, `bmm`, the head merge and the output projection), each writing a float result that the next one read back and converted to half; at the largest size the score matrix alone is 100 MB per layer. Now the whole stretch is one node in the graph (`layer4_half.attention`). Intermediates are not Tensors, and only the copy the next step actually reads is written: q, k and v are written in half only, and are not split into heads but stay in the `[B·T × C]` layout; attention's batched multiplies take each head's submatrix straight from that layout (the `matmul2d` tensors carry a row stride: head h of sequence b is the T rows and D columns starting at row b·T and column h·D); the scores are never written out, as one kernel computes them block by block along the columns and does the causal softmax on the spot, writing the float weights the backward pass needs and the half copy the next multiply reads (with `HALF_P`, below, only the half copy); the weighted sum of the values is written in half only, straight into its place after the head merge. The backward pass doesn't split or merge heads either: dP is folded into softmax's backward, dS is written in half only, dQ, dK and dV are written straight in `[B·T × C]` (in half only with `HALF_DQKV`, below), and the gradients the q, k and v paths send to their shared input are added up in one kernel. Not a single permute is launched. With the switches of the next-but-one item off, two things keep it bit for bit the same: the step of softmax that takes each row's max and sum is still one thread walking along the row in the original order, and each input receives its gradients in the same order as before (the residual and output projection first, then the v, k and q paths). When a LayerNorm's output goes on to a matrix multiply, the same kernel also writes its half copy. Each piece has a switch in `layer4_half` (`FUSE_ATTENTION` and four more).
- **Fewer launches.** The smallest size is limited by the number of launches: each one costs the host a few microseconds. So a few places that only split work across launches now do it in one, with the same algorithm and the same order of additions, bit for bit: the column sums for the bias, γ and β gradients used to take two launches (partial sums per segment, then one more round); with up to 4,096 rows one threadgroup now takes all the segments of a few columns, keeps the partial sums in threadgroup memory and adds them up in the same kernel (with more rows a group can't hold all the segments, so either the reads are less contiguous or there are too few threadgroups, which is slower, and it stays at two rounds); in the attention node's backward pass the first pass of the v, k and q `Linear` layers is one launch, and so is adding up the split-K parts of the four weight gradients; AdamW updates up to 7 parameters per launch (see the GPT section above). `layer4_half` has two switches (`COLSUM_ONE_LAUNCH`, `BATCH_NODE_GRADS`); AdamW's is `layer4_transformer.FUSE_ADAMW`.
- **Only half for some intermediates (not bit for bit).** At the larger sizes a few float intermediates were still written although nothing but a matrix multiply read them (and the multiply converted them to half first), or they served only as a mask or as softmax's y in the backward pass. They are now stored in half only, behind four switches in `layer4_half`, all on by default. Unlike the rounds before, this changes the last bits of the numbers, because values are rounded to half in three more places; with the four switches off the results are bit for bit those of the previous version. `HALF_P`: the attention node no longer writes the float softmax weights (100 MB per layer at the largest size), and softmax's backward uses the half weights as y. `FUSE_MLP`: the MLP (fc, ReLU, out plus residual) becomes one node like attention; fc's output is written in half only, and ReLU's mask in the backward pass reads that half copy, so it tests half(y) > 0 instead of y > 0, which differs only for 0 < y ≤ 2⁻²⁵ (such values round to 0 in half). `HALF_DC`: inside that node, the gradient dc = g·W_outᵀ gets the mask in the `matmul2d` epilogue and is written in half only. `HALF_DQKV`: the attention node writes dV, dQ and dK in half only. In the last two, the bias gradients of fc, q, k and v are summed from the half values (before, from the float ones; same segments, same order of additions). The half values are the same ones the weight and input gradients were already computed from; with the gradient scale of 2¹⁴, on the real corpus at most about 0.1% of the nonzero values round to 0. Where the error is: rounding y to half also means each row of y no longer sums to exactly 1, so the rows of dS no longer sum to exactly 0, and that error is amplified in the q and k gradients by whatever K and the input have in common; on the real corpus the q and k parameter gradients differ from the same half backend with the four switches off (intermediates kept in float) by up to about 3.5e-3 (relative norm), the others by about 5e-4, and on random data, where the true q and k gradients are almost entirely cancellation, by up to 1e-1. How it was checked: each new kernel bit for bit against the old kernel fed the same values rounded to half, and against float64 with a bound derived from the roundings; each switch on its own changes exactly the gradients it should (the rest stay bit for bit the same), and the ones that change equal a reference rounded in the same places or stay within the derived bound; the whole small GPT against MLX in float64 with the same roundings; and validation loss on the real corpus within 0.005 of the run with the switches off.

The counterparts in PyTorch and CUDA, from the docstrings of `layer4_half.py` and `layer3_half.py`:

| This repo | Counterpart | Difference |
|:--|:--|:--|
| `layer4_half.set_matmul("half")` | `torch.set_float32_matmul_precision("medium")` | The closest one: both are global switches, inputs and outputs stay float32, and the inside uses lower precision. PyTorch uses bfloat16, this repo half. |
| the same | `torch.autocast("cuda", dtype=torch.float16)` | Also runs matmul, bmm and linear in float16, but those operations output float16; here the output is float32. autocast caches the conversion of the weights; here it is the other way round: activations are cached and parameters converted at every forward pass (the backward pass of the same step reuses that copy). |
| `layer3_half.matmul` | `cublasGemmStridedBatchedEx` with `CUDA_R_16F` for A and B, `CUDA_R_32F` for C and `CUBLAS_COMPUTE_32F` | Both compute a whole batch in one host call: half inputs, float accumulation, float32 output. |
| `layer3_half.matmul(..., split=8)` | cuBLASLt's `CUBLASLT_ALGO_CONFIG_SPLITK_NUM` with `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE` | Both compute the K pieces in parallel, keep the partial results in the compute type and add them up in a separate step. Here the caller decides when to split. |
| `layer3_half.linear` | `cublasLtMatmul` with the epilogue `CUBLASLT_EPILOGUE_BIAS` or `CUBLASLT_EPILOGUE_RELU_BIAS`; the residual is `beta = 1` with C holding the residual and D the output | The cuBLASLt documentation doesn't say in which order beta·C, the bias and ReLU are applied; here it is bias, residual, then ReLU. Writing a half copy of the output at the same time has no counterpart we found. |
| `layer3_half.attention_scores`, `attention_mix` (heads taken as submatrices of `[B·T × C]`) | A batched GEMM with pointer arrays: in `cublasSgemmBatched`, `Aarray` and the others are "arrays of pointers to matrices" and `lda` is each matrix's leading dimension; the half-input, float-accumulate variant should be `cublasGemmBatchedEx` (its section is in the documentation's table of contents; its body was not checked) | Pointing group g at the start of its submatrix with `lda` = C is how heads are taken here (derived from the documentation's definitions, not quoted). The strided-batched family can't do it: the distance between the starts of consecutive groups isn't constant. |
| `layer3_half.linear_grad` | cuBLASLt's epilogue `CUBLASLT_EPILOGUE_DRELU_BGRAD` ("Apply independently ReLu and Bias gradient to matmul output") | Both produce the ReLU gradient and the bias gradient together. cuBLASLt does it on the output of a matrix multiply, with the ReLU mask as an extra input; here it is a separate pass before the two backward multiplies, masked by the forward output. The documentation doesn't say whether its bias gradient is taken before or after the mask; here it is after. |
| the backward pass starts at 2¹⁴, and parameter gradients are divided back | `torch.amp.GradScaler` | Without the dynamic part: no check for inf or NaN in the gradients, no skipped steps, no change of the scale. |

**Neural Accelerators: inferred, not observed.** Timed on their own, the `matmul2d` kernels with half inputs run at 35 to 50 TFLOP/s, against about 12 with float inputs. As in the [matrix-multiply section](#where-the-apple-gpu-behaves-differently-from-nvidia), that M5's Neural Accelerators are used can only be inferred from the throughput; no system interface reports accelerator use.

**The caching allocator.** The output of every operation is a freshly `malloc`ed buffer, and writing into newly allocated memory is slow; without the cache, training with half was only 7–10% faster than with float32 `mpp` on the largest configuration in the table, and slower than it on the other two. Now buffers no longer in use stay in a cache in layer 2, and the next request for the same size takes one from there. How it works, how it compares with CUDA and PyTorch, and what it costs are at the end of [the SAXPY section](#write-a-kernel-saxpy), under what differs from CUDA at the runtime layer.

**Compared with nanoGPT.** nanoGPT's README says its shakespeare-char configuration (6 layers, 6 heads, width 384, context 256, batch 64, about 10.65 million parameters) trains 5,000 steps in about 3 minutes on one A100, about 28 steps per second, using PyTorch 2's compilation and bf16. That is its own published figure, not something measured here. The third row of the table is about the same size (10.81 million parameters; no dropout, no weight sharing between the output layer and the embedding, a vocabulary of 81), and runs at 16.97 steps per second, about 60% of that; it was 9.4 when mixed precision first went in, and about 0.8 before. The data, the vocabulary and the details of the structure differ, so read it only as an order of magnitude.

**Compared with MLX on the same machine.** The same architecture was also trained in MLX, written the usual way (`mlx.nn` layers, MLX's built-in fast attention with a causal mask, its AdamW, and `mx.compile` over the whole update), with the same parameter counts. Both ran in one process and were timed in turn, five rounds per size: batch 64, random data, steps per second. The MLX version matters: MLX has supported M5's Neural Accelerators since 0.30.0 (November 2025), through the same `matmul2d` primitive. The first table is against MLX 0.32.5, the current release when it was measured (December 6, 2026). The second is against 0.29.3, the version this comparison was first made with, which predates that support.

Against MLX 0.32.5 (Python 3.14.6, numpy 2.5.5):

| Variant | Default settings | Second row's settings | Third row's settings |
|:--|--:|--:|--:|
| OpenCUDA, `half` (mixed precision) | 430.2 | 127.2 | 16.39 |
| OpenCUDA, `mpp` (float32) | 113.6 | 28.6 | 3.61 |
| MLX 0.32.5, float32 | 242.0 | 58.5 | 9.67 |
| MLX 0.32.5, float32, compiled | 317.7 | 65.6 | 9.99 |
| MLX 0.32.5, bfloat16, compiled | 397.7 | 110.0 | 16.50 |
| MLX 0.32.5, float16, compiled (the loss becomes NaN) | 403.3 | 110.9 | 16.64 |

Against MLX 0.29.3 (Python 3.9.13, numpy 2.0.2):

| Variant | Default settings | Second row's settings | Third row's settings |
|:--|--:|--:|--:|
| OpenCUDA, `half` (mixed precision) | 422.0 | 125.7 | 16.57 |
| OpenCUDA, `mpp` (float32) | 113.9 | 28.4 | 3.63 |
| MLX 0.29.3, float32 | 114.4 | 34.0 | 5.53 |
| MLX 0.29.3, float32, compiled | 134.7 | 36.7 | 6.20 |
| MLX 0.29.3, bfloat16, compiled | 153.0 | 45.9 | 7.66 |
| MLX 0.29.3, float16, compiled (the loss becomes NaN) | 156.7 | 46.4 | 7.68 |

Against current MLX in 16 bits, the `half` path is slightly faster at the two smaller sizes and level at the largest: over the two runs it is 1.08 to 1.11, 1.15 to 1.16 and 0.99 to 1.01 times as fast as MLX in bfloat16. In float32, compiled MLX is 2.7 to 2.8, 2.3 and 2.8 times as fast as `mpp`. Against the old MLX 0.29.3 the 16-bit ratios were 2.76, 2.74 and 2.16. That gap is gone with the current version: MLX's own bfloat16 speed here is 2.2 to 2.6 times what it was in 0.29.3. The releases in between added MLX's Neural Accelerator support, which is the likely reason; that was not isolated here. The `half` rows read a little lower than in the tables above (16.4 to 16.6 against 16.97 at the largest size, in all four runs); the cause was not isolated either.

The float32 rows should not be read as like for like. MLX 0.32.5 calls `matmul2d` with its `relaxed_precision` option on, which OpenCUDA leaves off. Measured on this machine ([`paper/bench/mlx_matmul_error.py`](paper/bench/mlx_matmul_error.py)), the float32 product of two random 2048 × 2048 matrices has a relative error of 7.7e-4 in MLX 0.32.5, against 8.1e-7 in MLX 0.29.3 and in numpy on the CPU; rounding both inputs to half before an exact product gives 2.9e-4. Only these square products were measured, not the shapes that occur in training, and how much of the float32 gap this accounts for was not measured. `mpp` is also the less optimized of OpenCUDA's two paths: its attention uses the plain batched multiply, and most of the later fusions exist only on the half path.

This comparison has limits of its own. The two are not numerically the same: MLX stores the parameters in 16 bits, while OpenCUDA keeps parameters, optimizer state and parameter gradients in float32, rounds the inputs of matrix multiplies to half and keeps some intermediates in half only; MLX's AdamW applies no bias correction by default, and OpenCUDA's does. The MLX code was written by the same model that wrote OpenCUDA, not tuned by MLX's developers. PyTorch's Metal backend was not measured. The scripts and the raw results of two full runs per MLX version are in [`paper/bench/`](paper/bench/); the 0.32.5 table is the first of its two runs (the two agree within 4.4%), and the 0.29.3 table is the second of its two (within 2.5%). A draft paper about the whole project is in [`paper/opencuda.pdf`](paper/opencuda.pdf).

Costs and limits:

- **The cache slows `naive` down.** Training the GPT with the `naive` matrix multiply is 5% to 9% slower with the cache than without: a reused buffer may still be in use by kernels in the queue, new reads and writes wait behind them, and kernels that could have overlapped run one after another.
- **Generation doesn't use half.** It is slower for one sequence at a time; see the `--matmul` item above.
- **No overflow check.** The scale is fixed. A gradient that leaves half's range after the multiplication by 2¹⁴ becomes inf, and nothing checks for that or skips the step; the "loss is finite" check in `tiny_gpt.py` only reports it one step later.
- **Measured only in this range.** The error of the gradient scaling was measured only on GPTs with B·T between 4,096 and 16,384. MNIST and RL have not been run with half.

#### How the GPT was checked

`tests/test_transformer.py`, from the bottom up:

- Every GPT kernel against numpy in float64, with sizes that don't divide evenly by the block, blocks that aren't a power of two, and a sentinel tail on every output buffer.
- The output and the backward pass of every new layer-4 operation against MLX, whose vector-Jacobian product gives the reference gradients.
- The whole GPT: the loss and the gradient of every parameter against a separately written MLX reference computed in float64. The largest difference, relative to the largest reference value, is about 1e-6. The bias of the key layer is checked on its own, because its gradient is exactly 0 in theory: adding the same number to every key adds the same amount to a whole row of scores, which softmax ignores. This is the most important test, and it is skipped without MLX.
- AdamW over several steps against numpy; overfitting one small batch; a check that no position sees later ones and that the sequences in a batch don't affect each other; a short training run that must not leak GPU memory.
- Saving the weights and loading them back: the parameters, the logits and one more training step are bit-identical, and files that don't fit the model are rejected.

Mixed precision is tested in `tests/test_half.py`, the caching allocator in `tests/test_runtime.py`:

- The half matrix-multiply kernels: all four transpose combinations, batches, sizes that don't divide by 64 and K from 1 to 5,000, against a float64 reference whose inputs are first rounded to half, with γ_K, the rounding-error bound of a K-term float sum, as the tolerance; output buffers carry a sentinel tail.
- The `Linear` epilogue kernels: all 16 combinations of bias, residual, ReLU and the half copy, against numpy and bit for bit against the separate kernels they replace, with sentinels before and after the outputs, 100 launches in a row, and output buffers taken from the cache with stale data in them.
- Splitting K: when it happens (only for single multiplies with K divisible by 8 and outputs of at most 48 tiles), and the split results against a float64 reference and against the unsplit ones.
- The fused `Linear` against the unfused one: outputs, half copies and every gradient bit for bit, including ReLU inputs that are NaN or ±inf; training the GPT gives bit-identical losses at every step either way.
- The merged backward kernels (column sums that load 16 rows at a time, the first pass of a `Linear`'s backward, LayerNorm's backward without dy·x̂, the residual additions): bit for bit against the kernels they replace on random floats, against numpy on small integers, with row counts that don't divide by 16 or 256, sentinel tails, 100 launches in a row and stale output buffers from the cache; the gradient-scale division landing only on the last round of a sum. In layer 4, each of the six switches changes which kernels are launched and not a single bit of the gradients, and training with all of them on or off gives bit-identical losses.
- The new kernels behind attention as one operation (batched multiplies on row-strided submatrices, scores folded into softmax, softmax and LayerNorm writing half, and the ones that do several launches' work in one): each bit for bit against the chain of old kernels it replaces (head split, multiply, softmax, head merge, conversion to half), with NaN, ±inf and ±0 in the inputs, shapes including T = 1, 17 and both sides of 64 and 256, D = 5 and 65, sentinel tails, and, for those writing into `[B·T × C]`, a single-group launch that must leave every other head's columns untouched; 100 launches in a row and stale output buffers from the cache. In layer 4, each of the five switches changes which kernels are launched and not a single bit of the gradients, and, with the switches that store intermediates in half only turned off, the fused attention matches the step-by-step one bit for bit in its output and every gradient, including a parameter used twice, the residual being the input, some inputs not requiring gradients, the input used elsewhere as well, and `no_grad()`.
- The new kernels that cut launches (column sums finished in one launch, several pieces in one launch): each bit for bit against what it replaces (a first round plus a second one, or several separate launches), with NaN, ±inf and ±0 in the inputs and exact agreement with numpy on small integers; 1, 2, 16, 17, 64 and 256 segments, row counts not divisible by 16 or 256, column counts not divisible by the columns per group, one extra group in the grid, sentinel tails, and unused slots that must not be touched at all; 100 launches in a row and stale output buffers from the cache. In layer 3, when the sums are done in one launch and when they fall back (above 256 segments the old way takes three rounds, so it must fall back). In layer 4, each of the two switches changes which kernels are launched and not a single bit of the gradients, and the attention node with each switch on and off matches the step-by-step version in all the wirings, with K split and not split. The AdamW that updates several parameters per launch is in `tests/test_transformer.py`: the kernel bit for bit against one `adamw` per parameter (parameters of size 1 and sizes not divisible by 256, each with its own step count), and `step()` bit for bit against one launch per parameter with 11 parameters, some steps without gradients, a learning rate that changes every step, the same parameter listed twice and two parameters sharing one buffer.
- The loss and the gradient of every parameter of the whole GPT under half, against a float64 MLX reference rounded to half at the same places. This is a consistency check, not a strict rounding-error bound.
- Storing intermediates in half only (`HALF_P`, `FUSE_MLP`, `HALF_DC`, `HALF_DQKV`, which do change the last bits): each new kernel bit for bit against the old kernel fed the same values rounded to half, and against float64 with a bound derived from the roundings (the matrix multiply's γ_K plus one rounding to half), with sentinel tails, one extra block in the grid, a single-group launch for the ones writing into `[B·T × C]`, 100 launches in a row and stale output buffers from the cache. In layer 4, each switch on its own changes the launched kernels and exactly the gradients it should, the rest bit for bit the same: the softmax switch matches a step-by-step reference that rounds y to half in the same place, bit for bit, in every wiring; the bias gradients summed from half values stay within the derived bound in every wiring; the merged MLP matches the two separate `Linear` layers bit for bit with the half switch for its gradient off, in the same wirings as the attention node, plus a constructed case with 0 < y ≤ 2⁻²⁵ where the mask really differs and nothing else does. The whole small GPT is compared with MLX in float64 rounded in the same places, with the same 2D + ε criterion as before.
- The caching allocator: buffers coming out of the cache are filled with 0xFF before they are handed out, and the results of MNIST, the GPT (`naive` and half) and RL must be bit for bit the same as with the cache off. A kernel that leaves part of its output unwritten can't hide that way.

Beyond the tests:

- An independent review injected 55 bugs into the code. The tests caught 54; the one they missed doesn't change any result.
- After the segmented sums, mixed precision and the caching allocator were added, another independent review injected 17 bugs into a copy, and the tests caught 15. The two they missed (`column_sum` doing only two rounds, and the default gradient scale set to 1) each got a test afterwards. That review also found that writing through a host view into a buffer just taken from the cache could change data that a queued kernel was about to read; this was fixed (`view()` synchronizes first) and is tested.
- On the same machine, running the same command twice gives bit for bit the same losses and the same generated text (with the default half too).
- The CUDA in the three GPT kernel headers goes through the dialect shim's check like all the others, and like them it has never been compiled by nvcc.

#### GPT limits

- **One thread per row.** `causal_softmax` and the LayerNorm kernels give a whole row to one thread; on the float32 path `bmm` works like level 1 (`naive`) of the matrix-multiply benchmark, while in half mode `bmm` goes through `matmul2d`. That is enough for T = 64 and C = 128; with rows thousands long, a row should get a whole block and be reduced inside it.
- **The limits of mixed precision.** The gradient scale is fixed and overflow isn't checked; the error was measured only for B·T from 4,096 to 16,384; MNIST and RL have not been run with half. See [Training speed](#training-speed).
- **The caching allocator has a cost.** Training with the `naive` matrix multiply is 5% to 9% slower; the cache doesn't evict sizes that go unused and relies only on its total limit.
- **Generation recomputes everything.** Each new character runs the model again over the latest characters, as many as the context holds; there is no cache of earlier keys and values.
- **One machine, one text.** All the GPT numbers come from the M5 Max above and `data/philosophy.txt`.
- **Only the final weights are saved.** The file written after training holds the weights from the last step, not the best ones along the way, so the larger run's saved weights do worse on the validation slice than the model did around step 4,000.

### Reinforcement learning: 4,096 CartPole environments

A small policy network learns to balance a pole on a cart. The environments, the policy and the training all run on the GPU: 4,096 CartPole environments are simulated in parallel, one GPU thread per environment, and no data goes back to the host in the middle of a rollout.

```sh
python3 -I examples/cartpole.py
```

The code is in `examples/cartpole.py` (the training script), `opencuda/layer4_rl.py`, `opencuda/layer3_rl.py` and two kernel files, `cartpole.metal` and `reinforce.metal`, whose headers explain the physics and each kernel.

Words used in this section:

- **CartPole.** A pole stands on a cart, joined by a hinge. At every step the policy pushes the cart left or right (±10 N). Each step earns a reward of 1, and the episode ends when the pole leans more than 12° from vertical or the cart leaves ±2.4; CartPole-v1 caps an episode at 500 steps, and Gymnasium registers a reward threshold of 475 for it. The problem comes from Barto, Sutton and Anderson (1983); the physics here follows Gymnasium's CartPole-v1 (its default Euler integration).
- **Environment, episode, policy.** An environment is one simulated cart and pole. An episode is one run of it, from a random start until it ends or reaches 500 steps. The policy is the network that picks the push from the 4 numbers of the state: cart position, cart velocity, pole angle and angular velocity.
- **REINFORCE.** The simplest policy-gradient method (Williams, 1992): play whole episodes with the current policy, then make the actions that were followed by a better-than-average return more likely. There is no value network (critic), and it is not PPO.
- **Return, advantage.** The return of a step is its reward plus the discounted return of the next step, with discount γ = 0.99. The advantage is the return minus a baseline, here the average return of the environments still running at that step, divided by the standard deviation.

#### One update, all on the GPU

Default settings: 4,096 environments, at most 500 steps per episode; a 4 → 64 → 2 policy network with ReLU (the `MLP` class the MNIST classifier uses); AdamW with learning rate 0.01 and weight decay 0, which makes it Adam; γ = 0.99; 60 updates; seed 0. The training loop in `examples/cartpole.py`:

```python
episodes = rollout(policy, start(rng, N), T, rng.random((N, T), dtype=np.float32))
loss = reinforce_loss(policy, episodes, args.discount)
loss.backward()
opt.step()
```

1. **Rollout.** All 4,096 environments start from random states (each of the 4 numbers uniform in ±0.05, as in CartPole-v1) and run the full 500 steps. An environment that has ended stays where it is and gets reward 0; nothing is reset automatically, so each row of the record is exactly one episode. At every step the policy's forward pass gives the logits, `sample_actions` draws an action from their softmax, and `cartpole_step` moves every environment, all on the GPU. One rollout is about 3,500 kernel launches with no trip back to the host in between.
2. **Loss.** Still on the GPU: the discounted returns, the baseline subtracted step by step, the division by the standard deviation, and a cross-entropy of the chosen actions weighted by these advantages.
3. **Backward pass and AdamW**, as for the other models.

The host only generates the random numbers (the starting states and one uniform number per environment and step, uploaded once per update) and reads back a few sums: the mean episode length, and the two numbers that give the standard deviation.

#### RL results

Seed 0, M5 Max. Average episode length in each update's batch:

| Update | 1 | 10 | 20 | 30 | 40 | 60 |
|:--|--:|--:|--:|--:|--:|--:|
| Average steps per episode | 21.6 | 76.7 | 258.1 | 476.2 | 497.3 | 499.9 |

- **Learning.** Update 30 is the first above 475. Over the 60 updates the environments actually took 84,585,639 steps; the steps after an episode had ended don't count. With seeds 1 and 2 the average first passes 475 at updates 39 and 36. The same seed gives bit for bit the same run.
- **Evaluation.** After training, 4,096 fresh environments, no more updates. *Greedy* takes the action with the larger logit; *sampled* draws actions the way training does.

| Seed | Greedy actions | Sampled actions |
|:--|:--|:--|
| 0 | 500.00 steps on average; 4,096 of 4,096 episodes reach 500 | 499.97 on average; 4,095 of 4,096 reach 500 |
| 1 | 499.95 on average; 4,093 of 4,096 reach 500 | 500.00 on average; 4,095 of 4,096 reach 500 |
| 2 | 499.95 on average; 4,084 of 4,096 reach 500 | 4,096 of 4,096 reach 500 |

- **Time.** The 60 updates take about 12 seconds: 12.2 seconds in each of two runs with seed 0 and one run each with seeds 1 and 2. With seed 0, update 30 comes at 6.1 seconds. The example's matrix multiply defaults to level 6, `mpp` (`--matmul` picks another); with `naive` it took 42.8 seconds (measured 2026-12-04) and printed the same numbers line for line. The difference is the weight gradient dW = Aᵀ·dC in the backward pass: it has 2,048,000 rows, and `naive` adds two million terms on one thread, so those 5 multiplies took 0.60 s of a 0.74 s update. An earlier speedup came from `column_sum` summing in segments (see [Training speed](#training-speed)).
- **Throughput, read with care.** One evaluation rollout, 2,048,000 environment steps, takes about 0.03 s. That speed is limited mostly by the cost of launching kernels (about 3,500 per rollout), so it says little about how fast the GPU can simulate.

#### What the RL parts add

Seven kernels in two files, one file in layer 3 and one in layer 4; these four files come to 574 lines. The policy network, its backward pass and AdamW are shared with the other models. cuBLAS and cuDNN have no environments, sampling or returns, so most kernels here have no CUDA library counterpart; the table gives what does the same job in PyTorch or Gymnasium, from the docstrings of `layer3_rl.py` and `layer4_rl.py`.

| Kernel (file) | What it does | Counterpart |
|:--|:--|:--|
| `cartpole_step` (`cartpole.metal`) | Moves every environment one step, one thread each: records the state the action was chosen from, applies the force, takes one Euler step, checks the limits and writes the reward. An environment that has ended stays put with reward 0. | No CUDA library function. Gymnasium: `env.step(action)`, one environment at a time, on the CPU, in float64; its `CartPoleVectorEnv` steps a batch with numpy, also on the CPU. |
| `sample_actions` (`reinforce.metal`) | Draws an action from the softmax of each row of logits by inverse CDF, with a uniform random number generated on the host. | `torch.distributions.Categorical(logits=logits).sample()`: the same distribution, but different random numbers, so not the same actions. No CUDA library function. |
| `greedy_actions` (`reinforce.metal`) | Takes the action with the largest logit, the lower index on a tie. Used for evaluation. | `logits.argmax(dim=1)`, which also returns the first maximum. cuBLAS's `cublasIsamax` finds the largest absolute value, which is not the same thing. |
| `discounted_returns` (`reinforce.metal`) | G_t = r_t + γ·G_{t+1}, walking each episode backwards. | No CUDA library function and nothing in PyTorch; the usual code loops backwards over one episode's rewards on the CPU. |
| `center_returns` (`reinforce.metal`) | Subtracts the baseline, the average return at step t of the environments still running, one thread per step. | No direct counterpart. |
| `weighted_xent_forward`, `weighted_xent_backward` (`reinforce.metal`) | The cross-entropy of each row times a per-row weight, here the advantage; the weight is a constant, with no gradient. | `F.cross_entropy(logits, labels, reduction="none") * weights * scale`. `F.cross_entropy`'s own `weight` argument weighs classes, not rows, so there is no direct counterpart. No cuDNN call. |

Layer 3 also has `dot`, which corresponds to `cublasSdot` (an element-wise multiply, then a sum). Layer 4 has `weighted_cross_entropy` (an autograd operation), `rollout`, which returns the whole batch of episodes, and `reinforce_loss`.

Design notes, each written next to the code:

- **Environments on the GPU.** PyTorch has no environments. The usual setup steps Gymnasium environments on the CPU, copies each observation to the GPU for the policy and copies the action back. Here the environments are on the GPU too. NVIDIA's Isaac Gym (Makoviychuk et al., 2021) describes the same idea: physics simulation and policy training both on the GPU, with the data not passing through the CPU.
- **A baseline per step, for a whole batch.** The common PyTorch version (`reinforce.py` in pytorch/examples) goes one episode at a time: returns computed backwards on the CPU, normalized, then `loss = (-log_prob * returns).sum()`. Here a batch of 4,096 episodes is on the GPU, and each step subtracts its own average.
- **Why `center_returns` subtracts the column maximum first.** Adding up 4,096 returns of about 100 in float32 leaves a rounding error around 1e-3. When every episode runs the full 500 steps, the advantages should all be exactly 0, but that error would remain, and dividing it by a standard deviation made of the same error turns it into a push of order 1. Subtracting the column maximum first makes identical returns give exactly 0.
- **The records are ordered by environment.** Observations, actions, rewards and random numbers are `[n, steps]` tables, with environment i, step t at position i·steps + t. The reward doubles as the mask of steps that count, which only works because CartPole pays exactly 1 per step.

#### How the RL code was checked

- **Physics.** Checked term by term against the source of Gymnasium's CartPole-v1 (main branch, 2026-12-03): constants, formulas, the order of the Euler step, the end conditions, the reward, the starting distribution and the 500-step cap all match. It was not compared with Gymnasium's output, because Gymnasium isn't installed on the test machine.
- **Kernels.** Each kernel against a float64 numpy reference; the environment step by step, feeding the reference the GPU's state before each step.
- **A whole update.** The loss and the gradients of one complete update against an independent reference that runs the environments with numpy and lets MLX compute the gradients. The largest relative difference in the gradients is about 5e-7.
- **Injected bugs.** Two rounds of deliberately injected bugs, 12 and then 24. The tests caught all of them except one that only makes a difference when a state lands exactly on a limit.
- **Reproducible.** Two runs with the same seed are bit for bit the same.
- `tests/test_rl.py` also checks that the policy learns, that training doesn't leak GPU memory, that a batch where every episode is full gives exactly zero gradient, and that the CUDA in the header of `cartpole.metal` reaches both end conditions. As with every other kernel header, that CUDA has never been compiled by nvcc.

The limits of the RL code are under [Honest limits](#honest-limits).

### Write kernels in CUDA C++: the dialect shim

`opencuda/layer1_cuda_dialect.py` translates a small subset of CUDA C++ into MSL, and the runtime compiles the result: as long as you stay inside that subset, you write the kernel in CUDA and it runs on the Apple GPU. This section shows how few words actually change between a CUDA kernel and an MSL kernel, and why the shim refuses some code rather than translate it quietly.

```sh
python3 examples/cuda_dialect.py
```

The example translates two `__global__` kernels and one `__device__` function and prints the result line by line: 6 of the 24 lines change. Below is an excerpt from the start of the output, without its first two lines (a note in Chinese about the header) and without everything after the first kernel. `+` marks generated MSL and `-` the CUDA it replaces:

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

The first three lines are what the shim puts in front of every translation:

- `#include <metal_stdlib>`, MSL's standard library.
- `using` declarations for only the names the translated code needs: the eight math functions and the barrier that the rules below produce. There is deliberately no `using namespace metal`. With it, MSL library functions that CUDA doesn't have (`sign`, `clamp`, …) would join overload resolution next to a user's `__device__` function of the same name, and whichever matched the argument types better would win, silently changing what the code means.
- `#line 1`, so that Metal's error messages carry the line numbers of the CUDA source.

The Chinese line says: line by line, `-` is CUDA, `+` is the translated MSL, and unchanged lines are printed once. In the kernel, the body doesn't change at all. `threadIdx`, `blockIdx` and `blockDim` become parameters of type `uint3` with the same names, so `threadIdx.x` still works. The example then runs the translated `saxpy` against the handwritten MSL `saxpy` from `saxpy.metal` on the same input, and the two results are bit for bit identical.

**What the shim translates.** The rules are listed at the top of `layer1_cuda_dialect.py`, each tied to a row of the CUDA ↔ MSL table in `opencuda/layer1_kernels/README.md`:

- `__global__` → `kernel`. Pointer parameters get `device` and a `[[buffer(i)]]` slot. Scalar parameters become `constant` references.
- `threadIdx`, `blockIdx`, `blockDim`, `gridDim` become `uint3` parameters with attributes, added only for the ones the kernel uses.
- `__shared__` → `threadgroup`, allowed only inside a `__global__` body. `__syncthreads()` → `threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)`, the strict equivalent.
- `__device__` functions become plain functions. They can't use `threadIdx` and the other three directly, because in MSL those exist only as kernel parameters; the kernel has to pass them in.
- Pointers to `float`, `int` and `unsigned`, wherever they appear (parameters, local variables, casts, `#define`), get `device`, and references to them get `thread`. Every such pointer is taken to point to global memory, so a pointer to a `__shared__` array or a local array, or a reference bound to global memory, fails to compile in Metal with a type error. Other pointer types are refused as parameters and left alone elsewhere, where Metal reports that they need an explicit address space.
- `expf`, `logf`, `sqrtf`, `fabsf`, `fmaxf`, `fminf`, `sinf`, `cosf` drop the `f`. These eight are the only math functions available: since there is no `using namespace metal`, any other (`powf`, `floor`, `isnan`, `abs`, …) is an undeclared identifier to Metal. With an integer argument, MSL's float and half versions match equally well and Metal reports an ambiguous call, so convert to `float` first.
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
- A macro or function named after something the translation itself uses: the eight math function names (`exp`, `log`, …), `threadgroup_barrier`, `uint3`, `buffer` and the four attribute names (`thread_position_in_threadgroup` and so on). `#define log(msg)` would also replace the `log` that `logf` turns into.

Also refused:

- Code that Metal would reject with a confusing message: `warpSize`, and MSL keywords used as names (`device`, `thread`, `half`, `vertex`, …).
- Code outside the subset: `double`, `printf`, strings, templates, classes, `using` and similar C++; `extern` (dynamic shared memory); preprocessor directives other than `#define` (such as `#include <mma.h>`); double-underscore keywords outside the subset (`__constant__`, `__restrict__`, `__shfl_sync`, …); host code (a `<<<>>>` launch is layer 2's `Kernel.launch`).

Anything on neither list (atomics, textures, …) is passed to the Metal compiler as it is. If Metal can't compile it, you get a `CompileError`.

**One known gap: assigning to a scalar parameter.** In CUDA a scalar parameter is a copy, so a kernel may change it (`a *= 2.0f`, `n--`). The shim turns scalar parameters into `constant` references (rule 3 at the top of `layer1_cuda_dialect.py`), so Metal rejects such an assignment with a const error. The error points at the right line of the CUDA source, but it comes from Metal as a `CompileError`, not from the shim as one of the refusals above. Assigning a new value to a pointer parameter (`x += offset`) works.

```python
translate("__global__ void scale(float* y)\n{\n    y[threadIdx.x] *= 0.1;\n}")
```

```text
第 3 行:小数常量 0.1 在 CUDA 里是 double,按 fp64 算;MSL 没有 double,会悄悄当成 float。请写成 0.1f
    y[threadIdx.x] *= 0.1;
```

(Line 3: the decimal constant 0.1 is a double in CUDA and computed in fp64; MSL has no double and would silently treat it as float. Write `0.1f`.)

**Why refuse instead of guessing.** A translation that compiles but means something else gives numbers that look plausible, and nobody notices. A refusal that names the line costs a minute. So the shim refuses the cases it knows Metal would accept with a different meaning, and leaves the rest to the Metal compiler. A translation that compiles is still not promised to match nvcc's output bit for bit: the shim's docstring lists a few "known non-guarantees" (floating-point differences, C++ undefined behaviour, the size of `long`, user overloads of CUDA math-function names).

**What this verified, and what it didn't.** Every kernel file has the equivalent CUDA in its header comment. `tests/test_cuda_dialect.py` extracts those snippets (31 kernels in 16 files), translates them, runs them on the GPU, and compares every buffer bit for bit with the handwritten MSL kernel of the same name, fed the same input:

- several sizes that don't divide evenly by the block size, and a 96-thread block for the one-dimensional kernels;
- the `<<<grid, block>>>` line of each snippet is checked separately;
- four files are skipped on purpose: `matmul_simdgroup.metal` (its CUDA is a `wmma` sketch with half inputs, not equivalent to the float kernel), `matmul_mpp.metal` (a cuBLASDx sketch, not a whole kernel), `adamw_multi.metal` (it takes a struct passed by value and 7 groups of pointers, outside the dialect subset; `test_transformer.py` pins it bit for bit to `adamw.metal`) and `half.metal` (`matmul2d` has no CUDA kernel form; its host-side counterparts, `cublasGemmStridedBatchedEx` and, for the `Linear` epilogue, `cublasLtMatmul`, are written out in the docstrings of `layer3_half.matmul` and `layer3_half.linear`).

The CUDA in those headers has **never been compiled by nvcc** and never run on an NVIDIA GPU. The tests show that the CUDA and the MSL compute the same thing when both go through the Metal compiler, nothing more. The CUDA counterpart of `compile_cuda()` is NVRTC, NVIDIA's library for compiling CUDA source at run time; here the compiler is Metal's.

### Draw the Mandelbrot set

```sh
python3 -B examples/mandelbrot.py
```

`examples/mandelbrot.py` draws the Mandelbrot set with a kernel written in CUDA, which the dialect shim translates, and writes two PNGs to `examples/out/`. Both are 1920×1280, and each takes about 1 ms of GPU time. Before drawing, the script checks the kernel against a numpy version on a 252×168 test image: 195 of the 42,336 pixels get a different iteration count, all at the edge of the set, where a difference in the last bit can change when a point escapes. A second kernel that writes every multiplication as its own statement matches numpy bit for bit. So the difference most likely comes from the compiler fusing a multiply and an add within one statement into a single FMA. That is an inference, not something the compiler reported.

### A model that makes up words

```sh
python3 -B examples/words.py
```

`examples/words.py` trains a small MLP on `/usr/share/dict/words`, the word list that comes with macOS, to guess the next letter from the previous three, then makes up 30 words letter by letter. Its validation loss, 2.0519, ties the 2.0520 of a count table over the same three letters: the network doesn't beat counting.

## Performance: eight ways to multiply matrices

The same matrix multiply, written eight ways, goes from 1,107 GFLOP/s (level 1) to 32,581 (level 7) at N = 2048 on the M5 Max. Each level adds one idea to the one before, and the notes at the end say which pieces of CUDA experience carried over to the Apple GPU and which didn't.

**GFLOP/s** is billions of floating-point operations per second. Multiplying two N×N matrices takes N³ multiply-adds, and a multiply-add counts as two operations, so GFLOP/s = 2·N³ ÷ time. Levels 0 to 4 follow the order of siboehm's worklog [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM) (its kernels 1 to 5); levels 5 to 7 use Apple's own matrix functions and library, which the worklog doesn't cover. Each level's explanation and equivalent CUDA are at the top of its `opencuda/layer1_kernels/matmul_*.metal` file, and the levels are registered in `MATMUL_BACKENDS` in `opencuda/layer3_blas.py`. The MNIST, word-model and RL examples train with level 1; the GPT example trains with mixed precision by default, whose `half.metal` is the same `matmul2d` as level 7 plus transpose flags and batching (see [Training speed](#training-speed)).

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
- **Reference points.** MLX and numpy are other software timed the same way, not ladder levels. MLX's 20 calls are independent of each other and may overlap on the GPU, while the ladder's 20 calls all write the same C and run one after another. So don't read the figure as "mpp beats MLX". Timed one call at a time, waiting after each, the order flips: 10,953 for mpp against 10,602 for MLX. All of this is MLX 0.29.3. Timed one call at a time, MLX 0.32.5 measures 28,019 in float32, with `relaxed_precision` on and a larger error (see [Training speed](#training-speed)), and 36,050 in bfloat16.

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

- **`--quick`** runs sizes 256 to 1024 in a few seconds and writes `bench/results/matmul_ladder_quick.json`, replacing the copy in the repo; the figure doesn't use that file. Without `--quick`, the benchmark runs 256 to 4096, which takes about 40 seconds, and writes `bench/results/matmul_ladder.json`. That file is one of the two sources of the figure, so pass `--out` if you want to keep the committed data.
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

## Honest limits

Read these before quoting any number from this repo.

- **Neural Accelerators are inferred, never observed.** That `mpp_half` uses M5's Neural Accelerators is inferred only from its throughput against a half-FMA microbenchmark that is not in the repo. The `half.metal` that GPT training uses by default is the same `matmul2d`, so the same goes for it. On the test machine `MTLDevice.counterSets` offers only timestamps, and no system interface reports accelerator use. Treat it as a guess backed by one measurement.
- **The GPT training-speed table was measured separately.** The steps-per-second table under [Training speed](#training-speed) uses random data, and the script that measured it is not in the repo; the comparison with nanoGPT uses the figure from its README, and the data, vocabulary and structure differ.
- **`matmul2d` can silently compute wrong results.** [aditvenk/mpp-bad-examples](https://github.com/aditvenk/mpp-bad-examples) reports that tiles with a side of 256 or 512 give wrong results, or NaN, at some SIMD-group counts, with no error. That was reproduced on the test machine (an M5 Max) with the report's method. This repo only uses a 64×64 tile with 4 SIMD-groups, inside the range the report found correct (both sides ≤ 128), and it ran more than 5,000 times during review without an error. The report did not test this exact style of call, though.
- **All numbers come from one machine.** An M5 Max with macOS 27.2.1, Python 3.9.13, numpy 2.0.2, pyobjc-core 11.1 and MLX 0.29.3; the one exception is the comparison with MLX 0.32.5, which ran in Python 3.14.6 with numpy 2.5.5 and pyobjc-core 11.1. Other chips and systems were not tested. GPU clocks change with temperature and load, and Metal doesn't let an app lock them.
- **Small sizes measure overhead.** At N = 256 submitting a call from Python takes longer than the GPU work, so the numbers are dominated by submission overhead and say little about the kernels.
- **The CUDA side never ran on NVIDIA hardware.** None of the CUDA in this repo was compiled by nvcc or run on an NVIDIA GPU. The `wmma` and cuBLASDx sketches were not compiled at all.
- **RL: one environment, one algorithm.** Only CartPole and REINFORCE: no other environments, no critic, no PPO.
- **RL: float32 physics.** Gymnasium computes CartPole in float64; here it is float32, so trajectories slowly drift apart from Gymnasium's. How much that changes the statistics was not measured, and the physics was checked against Gymnasium's source, not against its output.
- **RL: memory and speed.** The loss is computed over all 4,096 × 500 rows, including the steps after an episode ended, which takes about 1.6 GB of GPU memory. Before `column_sum` was changed to sum in segments, the backward pass was the bottleneck, about 80% of each update; it has not been broken down again since. The kernels index with 32-bit integers, so 4 × environments × steps must stay below 2³², which the code doesn't check.
- **RL: a zero gradient still moves the weights.** When every episode in a batch runs the full 500 steps, the gradient is exactly 0, but AdamW still takes a small step from its momentum, as PyTorch's Adam does.
- **RL: the rollout speed is launch-bound.** About 0.03 s for 2,048,000 environment steps is limited by launching about 3,500 kernels per rollout, so it is not a measure of how fast the GPU can simulate.

## Repository layout

| Path | What it is |
|:--|:--|
| `opencuda/layer1_kernels/*.metal` | Layer 1: 20 kernel files (`attention.metal`, `layernorm.metal`, `adamw.metal` and `adamw_multi.metal` for the GPT; `cartpole.metal` and `reinforce.metal` for RL; `half.metal` for mixed precision). Each header has the idea, the equivalent CUDA and the pitfalls. |
| `opencuda/layer1_kernels/README.md` | Cheat sheet: CUDA built-ins, address spaces and barriers next to their MSL names, with sources |
| `opencuda/layer1_cuda_dialect.py` | Layer 1: the CUDA dialect shim |
| `opencuda/layer2_runtime.py` | Layer 2: runtime, including the caching allocator and `empty_cache` |
| `opencuda/layer3_blas.py` | Layer 3: library, including `MATMUL_BACKENDS` |
| `opencuda/layer3_transformer.py`, `opencuda/layer3_rl.py` | Layer 3: the library functions of the GPT and RL parts |
| `opencuda/layer3_half.py` | Layer 3: the library functions of mixed precision, float32-to-half conversion, a batched matrix multiply with half inputs (optionally split along K) and the fused `Linear`, and the merged backward passes (column sums, the first pass of a `Linear`'s backward, LayerNorm's backward) |
| `opencuda/layer4_autograd.py`, `opencuda/layer4_nn.py` | Layer 4: `Tensor` and autograd; `Linear`, `MLP`, `SGD` |
| `opencuda/layer4_transformer.py` | Layer 4: the GPT's operations, `LayerNorm`, `Block`, `GPT`, `AdamW` |
| `opencuda/layer4_rl.py` | Layer 4: `weighted_cross_entropy`, `rollout`, `reinforce_loss` |
| `opencuda/layer4_half.py` | Layer 4: the matrix-multiply backend switch `set_matmul`, and the mixed-precision `matmul`, `bmm`, fused `Linear` and gradient scaling |
| `opencuda/_metal.py` | Plumbing: reaches the Metal API through pyobjc-core |
| `examples/` | `saxpy.py`, `mnist_mlp.py`, `tiny_gpt.py` and `prepare_philosophy.py`, `cartpole.py`, `cuda_dialect.py`, `mandelbrot.py`, `words.py` |
| `examples/out/` | Images the examples write (git-ignored) |
| `bench/matmul_ladder.py` | The matrix-multiply benchmark |
| `bench/results/` | Raw benchmark output; the two full runs feed the figure |
| `assets/` | README figures; `assets/build/gen.py` draws them |
| `tests/` | pytest tests |
| `data/` | Where you put MNIST and the GPT's text (git-ignored) |

## Tests

Every kernel is checked against numpy, and each layer has its own tests.

```sh
python3 -m pytest tests -q
MTL_DEBUG_LAYER=1 python3 -m pytest tests -q
```

On the test machine both commands report 2029 passed. The second turns on Metal's API validation layer, a cheap extra check of how the runtime uses Metal.

- **`test_kernels.py`** compares every kernel with numpy, including sizes that don't divide evenly by the block and blocks that aren't a power of two. Output buffers carry a sentinel tail, so a kernel that writes past the end is caught.
- **`test_runtime.py`** covers error paths, asynchronous behaviour and memory. The memory tests watch both GPU memory and the number of live buffers. It also covers the caching allocator: buffers no longer in use are reused; freed buffers, buffers that handed out a view and oversized ones stay out of the cache; a reused buffer waits for queued kernels; and "poisoning" the cache leaves the results of every model bit for bit unchanged. It also covers launch arguments that pass a struct by value.
- **`test_blas.py`** checks the layer 3 interfaces, including row counts that take `column_sum` several rounds.
- **`test_matmul_ladder.py`** checks every ladder level against numpy in float64.
- **`test_autograd.py`** checks gradients against a hand-written numpy version and, if installed, MLX. It also covers graph lifetime, memory, and a short training run.
- **`test_cuda_dialect.py`** covers the shim: each translation rule, the header CUDA run on the GPU, and each refusal.
- **`test_transformer.py`** covers the GPT: its kernels against numpy, its operations and the whole model against MLX, AdamW against numpy and the several-parameters-per-launch AdamW bit for bit against the per-parameter one, causality and memory (see [How the GPT was checked](#how-the-gpt-was-checked)).
- **`test_half.py`** covers mixed precision: the half matrix-multiply kernels and the `Linear` epilogue kernels against numpy, the layer 3 interface, splitting K and thread count, and in layer 4 the switch, when K is split, the fused `Linear` against the unfused one, converting each half copy only once, gradient scaling, the merged backward kernels and their six switches, attention as one operation and its five switches, the kernels that cut launches and their two switches, the whole small GPT against MLX, reproducible training and no GPU memory leaks (see [How the GPT was checked](#how-the-gpt-was-checked)).
- **`test_rl.py`** covers RL: each kernel against numpy, the environment step by step, the weighted cross-entropy against MLX, one whole update against an independent reference, learning, reproducibility, memory, and the zero gradient of a batch where every episode is full (see [How the RL code was checked](#how-the-rl-code-was-checked)).

## Regenerating the figures

The four SVGs and `ladder_summary.json` are generated, not drawn by hand:

```sh
python3 assets/build/gen.py
```

It needs only the standard library. It reads the two full benchmark runs in `bench/results/` and writes `assets/hero-{dark,light}.svg`, `assets/ladder-{dark,light}.svg` and `assets/build/ladder_summary.json`; running it again gives byte-identical files. The text in the figures is English for every README language, and the project name and the banner text are constants at the top of the script.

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
- **NVIDIA**, the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/), the [cuBLASDx documentation](https://docs.nvidia.com/cuda/cublasdx/) and the cuBLAS and cuDNN documentation, the sources for the CUDA side of the comparisons.
- **[nanoGPT](https://github.com/karpathy/nanoGPT)** and GPT-2, whose structure the GPT follows, and the PyTorch documentation, the source for the PyTorch side of the comparisons.
- **MIT's [Internet Classics Archive](https://classics.mit.edu/)**, where the GPT's text comes from.
- **[Gymnasium](https://github.com/Farama-Foundation/Gymnasium)**, whose CartPole-v1 source the physics was checked against; **Barto, Sutton and Anderson (1983)**, where the CartPole problem comes from; **Williams (1992)**, where REINFORCE comes from; and **Makoviychuk et al. (2021)**, [Isaac Gym](https://arxiv.org/abs/2108.10470), for the idea of keeping both the simulation and the training on the GPU.
- **[CuMetal](https://github.com/Lulzx/cuda-metal)** and **[mvcc](https://github.com/doximity/mvcc)**, for when you want to actually run CUDA code on a Mac.

## Who wrote this

Written by Claude Mythos 5.2. The code, the tests and this README were written by Anthropic's Claude Mythos 5.2 working in Claude Code: it planned the work, checked the results, and handed most of the implementation and the independent reviews to Claude Opus 5.5 subagents. [@Justaboringname](https://github.com/Justaboringname) set the direction. How the work went, round by round, is in [HOW_IT_WAS_BUILT.md](HOW_IT_WAS_BUILT.md).

## License

[MIT](LICENSE)
