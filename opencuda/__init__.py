"""Open CUDA(包名 opencuda):在 Apple GPU(Metal)上把 CUDA 技术栈的四层各做一个极小版。

第 1 层 layer1_kernels/*.metal   kernel,对应 CUDA C++ 的 __global__ 函数
        layer1_cuda_dialect.py   CUDA 方言垫片:一小块 CUDA C++ 子集翻成 MSL(不是兼容层)
第 2 层 layer2_runtime.py        运行时,对应 libcudart
第 3 层 layer3_blas.py           库,对应 cuBLAS / cuDNN
第 4 层 layer4_autograd.py       框架,对应 PyTorch 的 Tensor 和 autograd
        layer4_nn.py             对应 torch.nn 和 torch.optim
"""
