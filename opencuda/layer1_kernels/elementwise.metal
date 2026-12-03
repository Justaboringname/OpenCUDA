// elementwise.metal:逐元素运算 add、mul、relu、relu_backward、fill。每个线程管一个元素。
//
// 等价的 CUDA 写法:
//
//   __global__ void add(unsigned int n, const float* a, const float* b, float* out)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i < n) out[i] = a[i] + b[i];
//   }
//   __global__ void mul(unsigned int n, const float* a, const float* b, float* out)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i < n) out[i] = a[i] * b[i];
//   }
//   __global__ void relu(unsigned int n, const float* x, float* out)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i < n) out[i] = fmaxf(x[i], 0.0f);
//   }
//   __global__ void relu_backward(unsigned int n, const float* x, const float* dy, float* dx)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i < n) dx[i] = x[i] > 0.0f ? dy[i] : 0.0f;
//   }
//   __global__ void fill(unsigned int n, float value, float* out)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i < n) out[i] = value;
//   }
//
//   // 主机端:add<<<(n + 255) / 256, 256>>>(n, d_a, d_b, d_out);
//
// blockIdx.x * blockDim.x + threadIdx.x 在 MSL 里有现成的属性:[[thread_position_in_grid]]。
//
// relu_backward 是 relu 的反向:relu 在 x > 0 处斜率 1,别处斜率 0,所以上游梯度 dy 只在 x > 0 处放行。
// 这里拿前向的输入 x 判断;x = 0 处取斜率 0。x 是 NaN 时 NaN > 0 为假,梯度也是 0。
// fill 把每个元素设成同一个数,反向传播从 1 起步要用。cudaMemset 是按字节填的,填不出 1.0f。

#include <metal_stdlib>
using namespace metal;

kernel void add(constant uint&      n   [[buffer(0)]],
                device const float* a   [[buffer(1)]],
                device const float* b   [[buffer(2)]],
                device float*       out [[buffer(3)]],
                uint i [[thread_position_in_grid]])
{
    if (i < n) out[i] = a[i] + b[i];
}

kernel void mul(constant uint&      n   [[buffer(0)]],
                device const float* a   [[buffer(1)]],
                device const float* b   [[buffer(2)]],
                device float*       out [[buffer(3)]],
                uint i [[thread_position_in_grid]])
{
    if (i < n) out[i] = a[i] * b[i];
}

kernel void relu(constant uint&      n   [[buffer(0)]],
                 device const float* x   [[buffer(1)]],
                 device float*       out [[buffer(2)]],
                 uint i [[thread_position_in_grid]])
{
    if (i < n) out[i] = fmax(x[i], 0.0f);
}

kernel void relu_backward(constant uint&      n  [[buffer(0)]],
                          device const float* x  [[buffer(1)]],
                          device const float* dy [[buffer(2)]],
                          device float*       dx [[buffer(3)]],
                          uint i [[thread_position_in_grid]])
{
    if (i < n) dx[i] = x[i] > 0.0f ? dy[i] : 0.0f;
}

kernel void fill(constant uint&  n     [[buffer(0)]],
                 constant float& value [[buffer(1)]],
                 device float*   out   [[buffer(2)]],
                 uint i [[thread_position_in_grid]])
{
    if (i < n) out[i] = value;
}
