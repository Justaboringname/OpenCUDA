// layernorm.metal:LayerNorm。每一行(一个位置的 C 个数)自己做标准化,再乘 γ、加 β:
//     μ = mean(x),σ² = mean((x - μ)²),rstd = 1 / √(σ² + ε),x̂ = (x - μ)·rstd,y = γ·x̂ + β
// ε = 1e-5,σ² 除以 C(有偏),都和 PyTorch 的 nn.LayerNorm 一样。一个线程管一行,在行内自己循环
// (和 softmax_xent.metal 一样)。方差分两遍算:先求 μ,再求 (x - μ)² 的均值;「平方的均值减均值的平方」
// 在均值远大于波动时会两个大数相减,有效数字全抵消掉。前向顺手把每行的 μ、rstd 存下来,反向直接用。
//
// 反向:记 g = dy·γ(x̂ 收到的梯度),dx = rstd·(g - mean(g) - x̂·mean(g·x̂))。
// γ、β 的梯度要把所有行加起来:dγ = Σ_行 dy·x̂,dβ = Σ_行 dy。一个线程管一行的话,所有线程都要往同一个
// dγ[j] 上加,要么用原子加,要么出数据竞争。这里不在 kernel 里加:反向只把每格的 dy·x̂ 写出来,
// 由第 3 层交给 bias.metal 的 column_sum(一个线程管一列)按列加。
//
// 等价的 CUDA 写法:
//
//   #define EPS 1e-5f
//   __global__ void layernorm_forward(unsigned int rows, unsigned int cols, const float* x,
//                                     const float* gamma, const float* beta,
//                                     float* y, float* mean, float* rstd)
//   {
//       unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
//       if (r >= rows) return;
//       const float* xr = x + r * cols;
//       float mu = 0.0f;
//       for (unsigned int j = 0; j < cols; ++j) mu += xr[j];
//       mu = mu / (float)cols;
//       float var = 0.0f;
//       for (unsigned int j = 0; j < cols; ++j) var += (xr[j] - mu) * (xr[j] - mu);
//       float rs = 1.0f / sqrtf(var / (float)cols + EPS);
//       for (unsigned int j = 0; j < cols; ++j)
//           y[r * cols + j] = gamma[j] * ((xr[j] - mu) * rs) + beta[j];
//       mean[r] = mu;
//       rstd[r] = rs;
//   }
//   __global__ void layernorm_backward(unsigned int rows, unsigned int cols, const float* x,
//                                      const float* gamma, const float* mean, const float* rstd,
//                                      const float* dy, float* dx, float* dy_xhat)
//   {
//       unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
//       if (r >= rows) return;
//       unsigned int o = r * cols;   // 这一行从哪里开始
//       float a = 0.0f, b = 0.0f;    // Σ g、Σ g·x̂
//       for (unsigned int j = 0; j < cols; ++j) {
//           float xhat = (x[o + j] - mean[r]) * rstd[r];
//           a += dy[o + j] * gamma[j];
//           b += dy[o + j] * gamma[j] * xhat;
//       }
//       a = a / (float)cols;
//       b = b / (float)cols;
//       for (unsigned int j = 0; j < cols; ++j) {
//           float xhat = (x[o + j] - mean[r]) * rstd[r];
//           dx[o + j] = rstd[r] * (dy[o + j] * gamma[j] - a - xhat * b);
//           dy_xhat[o + j] = dy[o + j] * xhat;
//       }
//   }
//
//   layernorm_forward<<<(rows + 255) / 256, 256>>>(rows, cols, d_x, d_gamma, d_beta, d_y, d_mean, d_rstd);
//
// 相邻线程读的是相邻的行,地址相隔 cols 个 float,访存不连续。cols = 128 时够用;cols 上千时
// 该换成一行一个 block、在 block 内归约。

#include <metal_stdlib>
using namespace metal;

constant constexpr float EPS = 1e-5f;

kernel void layernorm_forward(constant uint&      rows  [[buffer(0)]],
                              constant uint&      cols  [[buffer(1)]],
                              device const float* x     [[buffer(2)]],
                              device const float* gamma [[buffer(3)]],
                              device const float* beta  [[buffer(4)]],
                              device float*       y     [[buffer(5)]],
                              device float*       mean  [[buffer(6)]],
                              device float*       rstd  [[buffer(7)]],
                              uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    device const float* xr = x + r * cols;
    float mu = 0.0f;
    for (uint j = 0; j < cols; ++j) mu += xr[j];
    mu = mu / (float)cols;
    float var = 0.0f;
    for (uint j = 0; j < cols; ++j) var += (xr[j] - mu) * (xr[j] - mu);
    float rs = 1.0f / sqrt(var / (float)cols + EPS);
    for (uint j = 0; j < cols; ++j)
        y[r * cols + j] = gamma[j] * ((xr[j] - mu) * rs) + beta[j];
    mean[r] = mu;
    rstd[r] = rs;
}

kernel void layernorm_backward(constant uint&      rows    [[buffer(0)]],
                               constant uint&      cols    [[buffer(1)]],
                               device const float* x       [[buffer(2)]],
                               device const float* gamma   [[buffer(3)]],
                               device const float* mean    [[buffer(4)]],
                               device const float* rstd    [[buffer(5)]],
                               device const float* dy      [[buffer(6)]],
                               device float*       dx      [[buffer(7)]],
                               device float*       dy_xhat [[buffer(8)]],
                               uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    uint o = r * cols;
    float a = 0.0f, b = 0.0f;
    for (uint j = 0; j < cols; ++j) {
        float xhat = (x[o + j] - mean[r]) * rstd[r];
        a += dy[o + j] * gamma[j];
        b += dy[o + j] * gamma[j] * xhat;
    }
    a = a / (float)cols;
    b = b / (float)cols;
    for (uint j = 0; j < cols; ++j) {
        float xhat = (x[o + j] - mean[r]) * rstd[r];
        dx[o + j] = rstd[r] * (dy[o + j] * gamma[j] - a - xhat * b);
        dy_xhat[o + j] = dy[o + j] * xhat;
    }
}
