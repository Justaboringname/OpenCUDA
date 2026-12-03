// bias.metal:全连接层的 bias。前向是按行广播的加法,反向是按列求和。
//
// 前向 out[r][c] = x[r][c] + b[c]:b 只有 cols 个数,每一行加的都是同一份,这就是「广播」。
// 反向:out[r][c] 对 b[c] 的导数是 1,而 b[c] 被每一行都用了一次,
// 所以 b[c] 的梯度 = 上游梯度第 c 列所有行之和。
//
// 等价的 CUDA 写法:
//
//   __global__ void add_bias(unsigned int rows, unsigned int cols,
//                            const float* x, const float* b, float* out)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i < rows * cols) out[i] = x[i] + b[i % cols];   // 行主序,i % cols 就是列号
//   }
//   __global__ void column_sum(unsigned int rows, unsigned int cols, const float* in, float* out)
//   {
//       unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;   // 一个线程管一列
//       if (c >= cols) return;
//       float acc = 0.0f;
//       for (unsigned int r = 0; r < rows; ++r) acc += in[r * cols + c];
//       out[c] = acc;
//   }
//
//   add_bias<<<(rows * cols + 255) / 256, 256>>>(rows, cols, d_x, d_b, d_out);
//   column_sum<<<(cols + 255) / 256, 256>>>(rows, cols, d_in, d_out);
//
// column_sum 没用 reduce_sum.metal 那套共享内存树形相加:每列只有 rows 个数(训练时就是 batch 大小),
// 一个线程自己循环就够,不需要线程之间交换数据,也就不需要屏障。相邻线程读同一行的相邻元素,
// 访存是连续的。代价是只有 cols 个线程在干活,cols = 10 时 GPU 几乎全闲着;rows 很大时
// 该换成「每列一个 block 做树形归约」。

#include <metal_stdlib>
using namespace metal;

kernel void add_bias(constant uint&      rows [[buffer(0)]],
                     constant uint&      cols [[buffer(1)]],
                     device const float* x    [[buffer(2)]],
                     device const float* b    [[buffer(3)]],
                     device float*       out  [[buffer(4)]],
                     uint i [[thread_position_in_grid]])
{
    if (i < rows * cols) out[i] = x[i] + b[i % cols];
}

kernel void column_sum(constant uint&      rows [[buffer(0)]],
                       constant uint&      cols [[buffer(1)]],
                       device const float* in   [[buffer(2)]],
                       device float*       out  [[buffer(3)]],
                       uint c [[thread_position_in_grid]])
{
    if (c >= cols) return;
    float acc = 0.0f;
    for (uint r = 0; r < rows; ++r) acc += in[r * cols + c];
    out[c] = acc;
}
