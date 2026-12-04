// reinforce.metal:策略梯度(REINFORCE)要的 kernel:按策略抽动作、算折扣回报、减基线、带权交叉熵。
// 除了 center_returns 一个线程管一列,都是一个线程管一行(一个环境或一个样本),自己循环。数据按环境排,和 cartpole.metal 一样:
// [n, steps] 的表里,第 i 个环境第 t 步在 k = i·steps + t。
//
// sample_actions:按 softmax(logits) 抽动作(逆 CDF)。u 是主机一次生成、拷上来的 [n, steps] 个 [0, 1) 均匀
// 随机数,第 t 步用第 t 列。p_j = e_j / s(e_j = exp(x_j - 最大值),s = Σ e_j),取第一个让 u < p_0 + … + p_j
// 的 j。两边乘 s 就不用除:u·s < e_0 + … + e_j。累加的顺序和算 s 时一样,加到最后正好是 s,而 u < 1 时
// u·s 舍入后仍小于 s,所以总能选到;万一没选到(u ≥ 1 的时候)就取最后一个。e_j 下溢成 0 的动作累加值
// 不变,不会被选中。随机数只有 24 位,概率小于 2^-24 的动作抽中的频率不准。
// greedy_actions:取 logits 最大的动作(一样大取编号小的),评估时用。
// discounted_returns:每个环境从最后一步倒着加,G_t = r_t + γ·G_{t+1}。
// center_returns:减基线,b_t = 第 t 步活着(mask 为 1)的环境的平均回报,mask 为 0 的格子写 0。一个线程管一列(一个 t),
// 在列里走三遍:找这一列回报的最大值 top;求活着的格子离 top 的平均距离 shift;写 A = (G - top) - shift。数学上就是
// G - b_t,先减 top 是为了舍入:直接把 4096 个约 100 的回报加起来再除,float32 的误差有 1e-3 量级,所有局都走满、
// 回报全一样时,本该全是 0 的优势剩下这么大的噪声,除以同样是噪声的标准差就成了 O(1),策略照样被推着走。走满的局
// 回报逐位相同,也就等于 top,差正好是 0,求和的只有不一样的那些格子;全都一样时优势逐位是 0。top 只是平移,
// 取整列(含 mask 为 0 的格子)的最大值也不改结果的数学值。
// weighted_xent_forward / backward:softmax_xent.metal 的交叉熵,每行多乘一个权重 w[r]:
//     loss[r] = scale·w[r]·(-log softmax(x)[label]),dlogits[r][j] = dloss[0]·scale·w[r]·(softmax(x)_j - [j == label])
// 策略梯度里 label 是抽到的动作,w 是优势;w 当常数,不求它的梯度。label 越界写 NaN,和 softmax_xent 一样。
//
// 等价的 CUDA 写法:
//
//   __device__ void row_max_sum(const float* x, unsigned int classes, float& m, float& s)
//   {
//       m = x[0];
//       for (unsigned int j = 1; j < classes; ++j) m = fmaxf(m, x[j]);
//       s = 0.0f;
//       for (unsigned int j = 0; j < classes; ++j) s += expf(x[j] - m);
//   }
//   __global__ void sample_actions(unsigned int n, unsigned int classes, unsigned int steps, unsigned int t,
//                                  const float* logits, const float* u, unsigned int* actions)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i >= n || t >= steps) return;
//       const float* x = logits + i * classes;
//       float m, s;
//       row_max_sum(x, classes, m, s);
//       float target = u[i * steps + t] * s, acc = 0.0f;
//       unsigned int a = classes - 1;
//       for (unsigned int j = 0; j < classes; ++j) {
//           acc += expf(x[j] - m);
//           if (target < acc) { a = j; break; }
//       }
//       actions[i * steps + t] = a;
//   }
//   __global__ void greedy_actions(unsigned int n, unsigned int classes, unsigned int steps, unsigned int t,
//                                  const float* logits, unsigned int* actions)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i >= n || t >= steps) return;
//       const float* x = logits + i * classes;
//       unsigned int a = 0;
//       for (unsigned int j = 1; j < classes; ++j) a = x[j] > x[a] ? j : a;
//       actions[i * steps + t] = a;
//   }
//   __global__ void discounted_returns(unsigned int n, unsigned int steps, float discount,
//                                      const float* rewards, float* returns)
//   {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i >= n) return;
//       float g = 0.0f;
//       for (unsigned int k = 0; k < steps; ++k) {
//           unsigned int t = steps - 1 - k;   // 倒着走
//           g = rewards[i * steps + t] + discount * g;
//           returns[i * steps + t] = g;
//       }
//   }
//   __global__ void center_returns(unsigned int n, unsigned int steps, const float* returns, const float* mask,
//                                  float* adv)
//   {
//       unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
//       if (t >= steps) return;
//       float top = returns[t];
//       for (unsigned int i = 1; i < n; ++i) top = fmaxf(top, returns[i * steps + t]);
//       float sum = 0.0f, count = 0.0f;
//       for (unsigned int i = 0; i < n; ++i)
//           if (mask[i * steps + t] > 0.0f) { sum += returns[i * steps + t] - top; count += 1.0f; }
//       float shift = sum / count;   // count 是 0 时这一列没有活着的格子,下面用不到 shift
//       for (unsigned int i = 0; i < n; ++i)
//           adv[i * steps + t] = mask[i * steps + t] > 0.0f ? (returns[i * steps + t] - top) - shift : 0.0f;
//   }
//   __global__ void weighted_xent_forward(unsigned int rows, unsigned int classes, float scale, const float* logits,
//                                         const unsigned int* labels, const float* weights, float* loss)
//   {
//       unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
//       if (r >= rows) return;
//       const float* x = logits + r * classes;
//       float m, s;
//       row_max_sum(x, classes, m, s);
//       unsigned int label = labels[r];
//       loss[r] = label < classes ? scale * weights[r] * (logf(s) - (x[label] - m)) : NAN;
//   }
//   __global__ void weighted_xent_backward(unsigned int rows, unsigned int classes, float scale, const float* logits,
//                                          const unsigned int* labels, const float* weights, const float* dloss,
//                                          float* dlogits)
//   {
//       unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
//       if (r >= rows) return;
//       const float* x = logits + r * classes;
//       float m, s;
//       row_max_sum(x, classes, m, s);
//       unsigned int label = labels[r];
//       float g = label < classes ? scale * weights[r] * dloss[0] : NAN;
//       for (unsigned int j = 0; j < classes; ++j)
//           dlogits[r * classes + j] = g * (expf(x[j] - m) / s - (j == label ? 1.0f : 0.0f));
//   }
//
//   sample_actions<<<(n + 255) / 256, 256>>>(n, 2, steps, t, d_logits, d_u, d_actions);
//   center_returns<<<(steps + 255) / 256, 256>>>(n, steps, d_returns, d_mask, d_adv);
//   weighted_xent_forward<<<(rows + 255) / 256, 256>>>(rows, 2, scale, d_logits, d_actions, d_adv, d_loss);

#include <metal_stdlib>
using namespace metal;

static void row_max_sum(device const float* x, uint classes, thread float& m, thread float& s)
{
    m = x[0];
    for (uint j = 1; j < classes; ++j) m = fmax(m, x[j]);
    s = 0.0f;
    for (uint j = 0; j < classes; ++j) s += exp(x[j] - m);
}

kernel void sample_actions(constant uint&      n       [[buffer(0)]],
                           constant uint&      classes [[buffer(1)]],
                           constant uint&      steps   [[buffer(2)]],
                           constant uint&      t       [[buffer(3)]],
                           device const float* logits  [[buffer(4)]],
                           device const float* u       [[buffer(5)]],
                           device uint*        actions [[buffer(6)]],
                           uint i [[thread_position_in_grid]])
{
    if (i >= n || t >= steps) return;
    device const float* x = logits + i * classes;
    float m, s;
    row_max_sum(x, classes, m, s);
    float target = u[i * steps + t] * s, acc = 0.0f;
    uint a = classes - 1;
    for (uint j = 0; j < classes; ++j) {
        acc += exp(x[j] - m);
        if (target < acc) { a = j; break; }
    }
    actions[i * steps + t] = a;
}

kernel void greedy_actions(constant uint&      n       [[buffer(0)]],
                           constant uint&      classes [[buffer(1)]],
                           constant uint&      steps   [[buffer(2)]],
                           constant uint&      t       [[buffer(3)]],
                           device const float* logits  [[buffer(4)]],
                           device uint*        actions [[buffer(5)]],
                           uint i [[thread_position_in_grid]])
{
    if (i >= n || t >= steps) return;
    device const float* x = logits + i * classes;
    uint a = 0;
    for (uint j = 1; j < classes; ++j) a = x[j] > x[a] ? j : a;
    actions[i * steps + t] = a;
}

kernel void discounted_returns(constant uint&      n        [[buffer(0)]],
                               constant uint&      steps    [[buffer(1)]],
                               constant float&     discount [[buffer(2)]],
                               device const float* rewards  [[buffer(3)]],
                               device float*       returns  [[buffer(4)]],
                               uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float g = 0.0f;
    for (uint k = 0; k < steps; ++k) {
        uint t = steps - 1 - k;   // 倒着走
        g = rewards[i * steps + t] + discount * g;
        returns[i * steps + t] = g;
    }
}

kernel void center_returns(constant uint&      n       [[buffer(0)]],
                           constant uint&      steps   [[buffer(1)]],
                           device const float* returns [[buffer(2)]],
                           device const float* mask    [[buffer(3)]],
                           device float*       adv     [[buffer(4)]],
                           uint t [[thread_position_in_grid]])
{
    if (t >= steps) return;
    float top = returns[t];
    for (uint i = 1; i < n; ++i) top = fmax(top, returns[i * steps + t]);
    float sum = 0.0f, count = 0.0f;
    for (uint i = 0; i < n; ++i)
        if (mask[i * steps + t] > 0.0f) { sum += returns[i * steps + t] - top; count += 1.0f; }
    float shift = sum / count;   // count 是 0 时这一列没有活着的格子,下面用不到 shift
    for (uint i = 0; i < n; ++i)
        adv[i * steps + t] = mask[i * steps + t] > 0.0f ? (returns[i * steps + t] - top) - shift : 0.0f;
}

kernel void weighted_xent_forward(constant uint&      rows    [[buffer(0)]],
                                  constant uint&      classes [[buffer(1)]],
                                  constant float&     scale   [[buffer(2)]],
                                  device const float* logits  [[buffer(3)]],
                                  device const uint*  labels  [[buffer(4)]],
                                  device const float* weights [[buffer(5)]],
                                  device float*       loss    [[buffer(6)]],
                                  uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    device const float* x = logits + r * classes;
    float m, s;
    row_max_sum(x, classes, m, s);
    uint label = labels[r];
    loss[r] = label < classes ? scale * weights[r] * (log(s) - (x[label] - m)) : NAN;
}

kernel void weighted_xent_backward(constant uint&      rows    [[buffer(0)]],
                                   constant uint&      classes [[buffer(1)]],
                                   constant float&     scale   [[buffer(2)]],
                                   device const float* logits  [[buffer(3)]],
                                   device const uint*  labels  [[buffer(4)]],
                                   device const float* weights [[buffer(5)]],
                                   device const float* dloss   [[buffer(6)]],
                                   device float*       dlogits [[buffer(7)]],
                                   uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    device const float* x = logits + r * classes;
    float m, s;
    row_max_sum(x, classes, m, s);
    uint label = labels[r];
    float g = label < classes ? scale * weights[r] * dloss[0] : NAN;
    for (uint j = 0; j < classes; ++j)
        dlogits[r * classes + j] = g * (exp(x[j] - m) / s - (j == label ? 1.0f : 0.0f));
}
