// transpose.metal:out[cols×rows] = in[rows×cols] 的转置,全部行主序。
// 反向传播要它:dA = dC·Bᵀ、dB = Aᵀ·dC,先把 B 或 A 转置成新矩阵,再交给普通的矩阵乘。
// 最朴素的写法:一个线程搬一个元素,二维 grid,和 matmul_naive 一样让 x 方向管列。
//
// 等价的 CUDA 写法:
//
//   __global__ void transpose(unsigned int rows, unsigned int cols, const float* in, float* out)
//   {
//       unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;   // 输入的列
//       unsigned int r = blockIdx.y * blockDim.y + threadIdx.y;   // 输入的行
//       if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
//   }
//
//   dim3 block(16, 16);
//   dim3 grid((cols + 15) / 16, (rows + 15) / 16);
//   transpose<<<grid, block>>>(rows, cols, d_in, d_out);
//
// 读是连续的(相邻线程读同一行的相邻元素),写是跨步的(相邻线程写的地址隔着 rows 个 float)。
// 经典的优化是先把一块读进共享内存,再按转置后的顺序写出去,让读写都连续。这里先不做。

#include <metal_stdlib>
using namespace metal;

kernel void transpose(constant uint&      rows [[buffer(0)]],
                      constant uint&      cols [[buffer(1)]],
                      device const float* in   [[buffer(2)]],
                      device float*       out  [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]])   // (x, y) = (输入的列, 输入的行)
{
    uint c = gid.x;
    uint r = gid.y;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
}
