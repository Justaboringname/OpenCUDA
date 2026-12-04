// adamw.metal:AdamW 优化器的一步参数更新,一个线程管一个参数元素。公式和 torch.optim.AdamW 相同:
//     p ← p·(1 - lr·wd)                         权重衰减,和梯度分开算(AdamW 的 W,decoupled weight decay)
//     m ← β1·m + (1 - β1)·g                      梯度的滑动平均
//     v ← β2·v + (1 - β2)·g²                     梯度平方的滑动平均
//     p ← p - (lr / bc1)·m / (√v / √bc2 + ε)    bc1 = 1 - β1^t,bc2 = 1 - β2^t
// m、v 从 0 起步,前几步偏小;除以 bc1、bc2(偏差修正)补回来。t 是这个参数更新到第几步,
// bc1、bc2 在主机上算好传进来。p、m、v 都原地改:每个线程只读写自己那个下标,不碰别人的。
// 每个参数各自除以 √v,所以梯度大的方向步子不会跟着变大,这是它比 SGD 好调的主要原因。
//
// 等价的 CUDA 写法:
//
//   __global__ void adamw(unsigned int n, float lr, float beta1, float beta2, float eps,
//                         float weight_decay, float bc1, float bc2,
//                         float* p, const float* g, float* m, float* v)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i >= n) return;
//       float mi = beta1 * m[i] + (1.0f - beta1) * g[i];
//       float vi = beta2 * v[i] + (1.0f - beta2) * g[i] * g[i];
//       m[i] = mi;
//       v[i] = vi;
//       p[i] = p[i] * (1.0f - lr * weight_decay) - lr / bc1 * mi / (sqrtf(vi) / sqrtf(bc2) + eps);
//   }
//
//   adamw<<<(n + 255) / 256, 256>>>(n, lr, 0.9f, 0.999f, 1e-8f, 0.01f, bc1, bc2, d_p, d_g, d_m, d_v);

#include <metal_stdlib>
using namespace metal;

kernel void adamw(constant uint&      n            [[buffer(0)]],
                  constant float&     lr           [[buffer(1)]],
                  constant float&     beta1        [[buffer(2)]],
                  constant float&     beta2        [[buffer(3)]],
                  constant float&     eps          [[buffer(4)]],
                  constant float&     weight_decay [[buffer(5)]],
                  constant float&     bc1          [[buffer(6)]],
                  constant float&     bc2          [[buffer(7)]],
                  device float*       p            [[buffer(8)]],
                  device const float* g            [[buffer(9)]],
                  device float*       m            [[buffer(10)]],
                  device float*       v            [[buffer(11)]],
                  uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float mi = beta1 * m[i] + (1.0f - beta1) * g[i];
    float vi = beta2 * v[i] + (1.0f - beta2) * g[i] * g[i];
    m[i] = mi;
    v[i] = vi;
    p[i] = p[i] * (1.0f - lr * weight_decay) - lr / bc1 * mi / (sqrt(vi) / sqrt(bc2) + eps);
}
