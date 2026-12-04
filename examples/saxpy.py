"""在 Apple GPU 上跑 SAXPY(y = a*x + y)。

从上往下读。每一步的注释里并排写了 CUDA 版本会怎么写。
kernel 本身在 opencuda/layer1_kernels/saxpy.metal,先去看一眼。

运行:python3 examples/saxpy.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 让脚本找到 opencuda 包
from opencuda import layer2_runtime as rt   # 第 2 层:相当于 #include <cuda_runtime.h>

# 0. 看看是哪块 GPU。
#    CUDA: cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0); printf("%s\n", prop.name);
print("设备:", rt.device_name())

# 1. 在主机上准备数据。GPU 只有 float32,所以一开始就用 float32。
#    CUDA: float *x = (float*)malloc(n * sizeof(float)); ...
n = 1 << 20
a = np.float32(2.0)
x = np.random.default_rng(0).uniform(-1, 1, n).astype(np.float32)
y = np.random.default_rng(1).uniform(-1, 1, n).astype(np.float32)

# 2. 在 GPU 上分配内存。
#    CUDA: float *d_x, *d_y; cudaMalloc(&d_x, n * sizeof(float)); cudaMalloc(&d_y, n * sizeof(float));
d_x = rt.malloc(n * 4)
d_y = rt.malloc(n * 4)

# 3. 把数据拷到 GPU。在 Apple GPU 上这只是一次内存拷贝,CPU 和 GPU 本来就共用内存。
#    CUDA: cudaMemcpy(d_x, x, n * sizeof(float), cudaMemcpyHostToDevice);
#          cudaMemcpy(d_y, y, n * sizeof(float), cudaMemcpyHostToDevice);
rt.memcpy_htod(d_x, x)
rt.memcpy_htod(d_y, y)

# 4. 拿到 kernel。CUDA 里 nvcc 在编译期就把 saxpy 编进了程序,这里是运行时编译 .metal 文件。
#    CUDA: (什么都不用写,saxpy 就是一个 __global__ 函数)
saxpy = rt.load_module("saxpy.metal").kernel("saxpy")

# 5. 发射 kernel:每个 block 256 个线程,block 个数向上取整,保证每个元素都有线程管。
#    标量参数必须带类型:n 是 uint,a 是 float,和 kernel 的声明一一对上。
#    CUDA: saxpy<<<(n + 255) / 256, 256>>>(n, a, d_x, d_y);
block = 256
grid = (n + block - 1) // block
# 第 2 层默认把多次 launch 攒进一个 command buffer 再提交,第 8 步的计时量的是整个 command buffer。
# 这里只想量这一次 launch,先设成每次 launch 一个 command buffer(CUDA 里没有这一步)。
rt.set_launch_batch(1)
launch = saxpy.launch(grid, block, np.uint32(n), a, d_x, d_y)
# launch 是异步的,走到这一行时 GPU 可能还在算。

# 6. 把结果拷回主机。memcpy_dtoh 会先等前面的 kernel 跑完,和 cudaMemcpy 一样。
#    CUDA: cudaMemcpy(y_out, d_y, n * sizeof(float), cudaMemcpyDeviceToHost);
y_out = np.empty(n, dtype=np.float32)
rt.memcpy_dtoh(y_out, d_y)

# 7. 和 numpy 对拍。GPU 编译器可以把 a*x + y 融合成一条 FMA,只舍入一次(nvcc 默认也会这么做),
#    numpy 则是先乘再加、舍入两次,所以只要求在 float32 精度内相等。
#    这里 a = 2,乘 2 不产生舍入,所以误差正好是 0;把 a 换成 1.7 就能看到 1e-7 量级的差。
#    CUDA: for (i...) maxError = fmax(maxError, fabs(y_out[i] - (a * x[i] + y[i])));
want = a * x + y
max_error = float(np.max(np.abs(y_out - want)))
print(f"n = {n},grid = {grid} 个 block,block = {block} 个线程")
print(f"和 numpy 的最大误差:{max_error:.3g}")
assert np.allclose(y_out, want, rtol=1e-6, atol=1e-6)

# 8. GPU 耗时。
#    CUDA: cudaEventRecord(start); saxpy<<<...>>>(...); cudaEventRecord(stop);
#          cudaEventSynchronize(stop); cudaEventElapsedTime(&ms, start, stop);
#    只跑了一次,GPU 可能还没升频,这个数每次会差好几倍。正经的计时见 bench/matmul_ladder.py。
print(f"GPU 耗时:{launch.elapsed_ms():.3f} ms")

# 9. 释放。
#    CUDA: cudaFree(d_x); cudaFree(d_y);
rt.free(d_x)
rt.free(d_y)
print("对拍通过")
