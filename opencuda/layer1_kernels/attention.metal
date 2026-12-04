// attention.metal:注意力要的三样:换轴(拆头、并头)、批量矩阵乘、带因果掩码的按行 softmax。
//
// 一个头的注意力:S = Q·Kᵀ 是 T×T 的打分表(第 i 行是位置 i 给每个位置的分),P = softmax(scale·S),
// 位置 i 只许看 j ≤ i(因果掩码:猜下一个字符时不能偷看后面),输出 Y = P·V。
// B 个序列、H 个头,就是 B·H 组互不相干的小矩阵乘,一次 launch 全算完,这叫「批量」。
//
// permute0213:in 按 [n0][n1][n2][n3] 存,out 按 [n0][n2][n1][n3] 存,即交换中间两维。拆头是
//   [B][T][H][D] → [B][H][T][D],并头反过来,反向就是再换一次。一个线程搬一个元素,按 out 的顺序编号:
//   写是连续的,读是跳着的(和 transpose.metal 正好相反)。
// bmm:C[g] = op(A[g])·op(B[g]),g 是第几组,grid 的 z 管它。转置不搬数据,只换步长:op(A) 第 i 行第 k 列
//   在 A[i·rs_a + k·cs_a]。不转置时 A 是 M×K,(rs_a, cs_a) = (K, 1);转置时 A 存成 K×M,(rs_a, cs_a) = (1, M)。
//   rs、cs(行步长、列步长)是 BLIS 的叫法;cuBLAS 用 transa 加 lda 说同一件事。其余和 matmul_naive 一样。
// causal_softmax:一个线程管一行。[组数][T][T] 摊平成 rows = 组数·T 行、cols = T 列,第 r 行是位置 r % T。
//   和 softmax_xent.metal 一样先减最大值;最大值从 j = 0 算起,这一格永远不被遮住。被遮住的格子写精确的 0,
//   后面 P·V 的矩阵乘会读到它们。反向:y = softmax(scale·x) 时 dx_j = scale·y_j·(dy_j - Σ_k y_k·dy_k),
//   直接用前向的输出 y,不重算。
//
// 等价的 CUDA 写法:
//
//   __global__ void permute0213(unsigned int n0, unsigned int n1, unsigned int n2, unsigned int n3,
//                               const float* in, float* out)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;   // out 的第 i 个元素
//       if (i >= n0 * n1 * n2 * n3) return;
//       unsigned int d = i % n3;                // 从里往外拆出它在 out 里的四个下标
//       unsigned int r = i / n3 % n1;
//       unsigned int q = i / (n3 * n1) % n2;
//       unsigned int p = i / (n3 * n1 * n2);
//       out[i] = in[((p * n1 + r) * n2 + q) * n3 + d];
//   }
//   __global__ void bmm(unsigned int batch, unsigned int M, unsigned int N, unsigned int K,
//                       unsigned int rs_a, unsigned int cs_a, unsigned int rs_b, unsigned int cs_b,
//                       const float* A, const float* B, float* C)
//   {
//       unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
//       unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
//       unsigned int g = blockIdx.z * blockDim.z + threadIdx.z;   // 第几组
//       if (row >= M || col >= N || g >= batch) return;
//       unsigned int a0 = g * M * K, b0 = g * K * N;   // 各组紧挨着存
//       float acc = 0.0f;
//       for (unsigned int k = 0; k < K; ++k)
//           acc += A[a0 + row * rs_a + k * cs_a] * B[b0 + k * rs_b + col * cs_b];
//       C[(g * M + row) * N + col] = acc;
//   }
//   __global__ void causal_softmax_forward(unsigned int rows, unsigned int cols, float scale,
//                                          const float* x, float* y)
//   {
//       unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
//       if (r >= rows) return;
//       unsigned int last = r % cols;             // 这一行只看 j <= last
//       const float* xr = x + r * cols;
//       float m = scale * xr[0];
//       for (unsigned int j = 1; j <= last; ++j) m = fmaxf(m, scale * xr[j]);
//       float s = 0.0f;
//       for (unsigned int j = 0; j <= last; ++j) s += expf(scale * xr[j] - m);
//       for (unsigned int j = 0; j < cols; ++j)
//           y[r * cols + j] = j <= last ? expf(scale * xr[j] - m) / s : 0.0f;
//   }
//   __global__ void causal_softmax_backward(unsigned int rows, unsigned int cols, float scale,
//                                           const float* y, const float* dy, float* dx)
//   {
//       unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
//       if (r >= rows) return;
//       unsigned int last = r % cols;
//       float dot = 0.0f;
//       for (unsigned int j = 0; j <= last; ++j) dot += y[r * cols + j] * dy[r * cols + j];
//       for (unsigned int j = 0; j < cols; ++j)
//           dx[r * cols + j] = j <= last ? scale * y[r * cols + j] * (dy[r * cols + j] - dot) : 0.0f;
//   }
//
//   permute0213<<<(n0 * n1 * n2 * n3 + 255) / 256, 256>>>(n0, n1, n2, n3, d_in, d_out);
//   bmm<<<dim3((N + 15) / 16, (M + 15) / 16, batch), dim3(16, 16)>>>(batch, M, N, K, K, 1, N, 1, d_A, d_B, d_C);
//   causal_softmax_forward<<<(rows + 255) / 256, 256>>>(rows, cols, scale, d_x, d_y);
//
// 三维 grid:dim3 的第三个数是 z 方向的 block 个数,这里一组一层;block 的 z 是 1。
// causal_softmax 一个线程管一整行,T = 64 时够用;T 上千时该换成一行一个 block、在 block 内做归约。

#include <metal_stdlib>
using namespace metal;

kernel void permute0213(constant uint&      n0  [[buffer(0)]],
                        constant uint&      n1  [[buffer(1)]],
                        constant uint&      n2  [[buffer(2)]],
                        constant uint&      n3  [[buffer(3)]],
                        device const float* in  [[buffer(4)]],
                        device float*       out [[buffer(5)]],
                        uint i [[thread_position_in_grid]])
{
    if (i >= n0 * n1 * n2 * n3) return;
    uint d = i % n3;
    uint r = i / n3 % n1;
    uint q = i / (n3 * n1) % n2;
    uint p = i / (n3 * n1 * n2);
    out[i] = in[((p * n1 + r) * n2 + q) * n3 + d];
}

kernel void bmm(constant uint&      batch [[buffer(0)]],
                constant uint&      M     [[buffer(1)]],
                constant uint&      N     [[buffer(2)]],
                constant uint&      K     [[buffer(3)]],
                constant uint&      rs_a  [[buffer(4)]],
                constant uint&      cs_a  [[buffer(5)]],
                constant uint&      rs_b  [[buffer(6)]],
                constant uint&      cs_b  [[buffer(7)]],
                device const float* A     [[buffer(8)]],
                device const float* B     [[buffer(9)]],
                device float*       C     [[buffer(10)]],
                uint3 gid [[thread_position_in_grid]])   // (x, y, z) = (列, 行, 第几组)
{
    uint col = gid.x;
    uint row = gid.y;
    uint g = gid.z;
    if (row >= M || col >= N || g >= batch) return;
    uint a0 = g * M * K, b0 = g * K * N;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k)
        acc += A[a0 + row * rs_a + k * cs_a] * B[b0 + k * rs_b + col * cs_b];
    C[(g * M + row) * N + col] = acc;
}

kernel void causal_softmax_forward(constant uint&      rows  [[buffer(0)]],
                                   constant uint&      cols  [[buffer(1)]],
                                   constant float&     scale [[buffer(2)]],
                                   device const float* x     [[buffer(3)]],
                                   device float*       y     [[buffer(4)]],
                                   uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    uint last = r % cols;
    device const float* xr = x + r * cols;
    float m = scale * xr[0];
    for (uint j = 1; j <= last; ++j) m = fmax(m, scale * xr[j]);
    float s = 0.0f;
    for (uint j = 0; j <= last; ++j) s += exp(scale * xr[j] - m);
    for (uint j = 0; j < cols; ++j)
        y[r * cols + j] = j <= last ? exp(scale * xr[j] - m) / s : 0.0f;
}

kernel void causal_softmax_backward(constant uint&      rows  [[buffer(0)]],
                                    constant uint&      cols  [[buffer(1)]],
                                    constant float&     scale [[buffer(2)]],
                                    device const float* y     [[buffer(3)]],
                                    device const float* dy    [[buffer(4)]],
                                    device float*       dx    [[buffer(5)]],
                                    uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    uint last = r % cols;
    float dot = 0.0f;
    for (uint j = 0; j <= last; ++j) dot += y[r * cols + j] * dy[r * cols + j];
    for (uint j = 0; j < cols; ++j)
        dx[r * cols + j] = j <= last ? scale * y[r * cols + j] * (dy[r * cols + j] - dot) : 0.0f;
}
