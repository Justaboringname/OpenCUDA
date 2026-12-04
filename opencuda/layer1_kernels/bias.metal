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
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;   // 第 i / cols 段的第 i % cols 列
//       unsigned int segments = (rows + 255) / 256;               // 每段 256 行,最后一段可以不满
//       if (i >= segments * cols) return;
//       unsigned int first = i / cols * 256, c = i % cols;
//       unsigned int end = first + 256;
//       if (end > rows) end = rows;
//       float acc = 0.0f;
//       for (unsigned int r = first; r < end; ++r) acc += in[r * cols + c];
//       out[i] = acc;
//   }
//
//   add_bias<<<(rows * cols + 255) / 256, 256>>>(rows, cols, d_x, d_b, d_out);
//   column_sum<<<((rows + 255) / 256 * cols + 255) / 256, 256>>>(rows, cols, d_in, d_out);
//
// column_sum 一轮把每列切成 256 行一段,一个线程加一段,写出 [段数 × cols] 的部分和;主机端拿部分和再来一轮,
// 像 reduce_sum 那样一轮轮做到只剩一段(layer3_blas.column_sum)。rows ≤ 256 时只有一轮、一个线程管一列,
// 每列从第 0 行加到最后一行,和不分段时逐位相同。线程之间不交换数据,不需要共享内存和屏障;相邻线程读同一行的
// 相邻元素,访存是连续的。不分段的话只有 cols 个线程在干活:GPT 里 rows = B·T 上万、强化学习里两百万,
// 整块 GPU 几乎全闲着,一个线程顺着加几万个数。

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
                       uint i [[thread_position_in_grid]])
{
    uint segments = (rows + 255) / 256;
    if (i >= segments * cols) return;
    uint first = i / cols * 256, c = i % cols;
    uint end = first + 256;
    if (end > rows) end = rows;
    float acc = 0.0f;
    for (uint r = first; r < end; ++r) acc += in[r * cols + c];
    out[i] = acc;
}
