// saxpy.metal:y = a*x + y(Single-precision A·X Plus Y)。最简单的一个 kernel,所以下标的算法写全了。
//
// 等价的 CUDA 写法:
//
//   __global__ void saxpy(unsigned int n, float a, const float* x, float* y)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i < n) y[i] = a * x[i] + y[i];   // grid × block 可能多于 n,多出来的线程什么都不做
//   }
//
//   // 主机端:每个 block 256 个线程,block 数向上取整
//   saxpy<<<(n + 255) / 256, 256>>>(n, a, d_x, d_y);
//
// 和 CUDA 的三处不同:
// 1. __global__ 换成 kernel。
// 2. 指针要写明地址空间:device 相当于 CUDA 的全局内存(这里是 CPU、GPU 共用的统一内存,
//    storageModeShared 的 MTLBuffer),constant 是只读的小块数据。
//    注意别和 CUDA 的「共享内存」(__shared__)搞混,那个在 MSL 里叫 threadgroup,见 reduce_sum.metal。
//    每个参数用 [[buffer(i)]] 指定槽位,主机端按槽位绑定。
//    n、a 这类标量写成 constant 引用,主机端用 setBytes 把值抄进去。
// 3. threadIdx / blockIdx / blockDim 不是全局变量,是带属性的参数,要哪个就声明哪个。

#include <metal_stdlib>
using namespace metal;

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
