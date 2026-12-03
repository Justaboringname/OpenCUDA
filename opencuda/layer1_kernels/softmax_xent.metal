// softmax_xent.metal:softmax 加交叉熵,分类网络的最后一步。
// logits 是 rows×classes(一行一个样本),labels[r] 是第 r 个样本的正确类别。
// 一个线程管一行,在行内自己循环。classes 很小(MNIST 是 10)时这样最简单;
// classes 上千时该换成一行一个 block、在 block 内做归约。
//
// 第 r 行的 loss = -log(softmax(x)[label]) = log(Σ_j exp(x_j)) - x_label。
// 直接算 exp(x_j),x_j 超过 88 左右就溢出成 inf(float32 最大约 3.4e38)。先减掉这一行的最大值 m:
//     log(Σ_j exp(x_j)) - x_label = log(Σ_j exp(x_j - m)) - (x_label - m)
// 每个 exp(x_j - m) 都不超过 1,不会溢出;最大的那项正好是 1,所以和至少是 1,log 也碰不到 0。
//
// 反向:第 r 行的 loss 对 x_j 的导数是 softmax(x)_j - [j == label],即 (softmax - onehot)。
// 反向不存前向的 softmax,而是重新算一遍:每行只有 classes 个数,重算比多存一块 buffer 简单。
//
// scale 乘在每一行上。训练要的是一个 batch 的平均 loss:传 scale = 1/rows,每行先乘 1/rows,
// 再用 reduce_sum 加起来就是平均值;传 scale = 1 就是每行各自的 loss。反向同样乘 scale,
// 还要乘 dloss[0],也就是平均 loss 本身收到的梯度(链式法则;loss 后面没有别的运算时它是 1)。
// dloss 留在 GPU 上用指针传,不用为了一个数拿回主机。
// label 越界(label >= classes)时 loss 写 NaN,不去读 x[label],免得越界访存;反向这一行的梯度
// 也全写 NaN,不然参数会按一个不存在的类别悄悄更新,loss 却已经是 NaN 了。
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
//   __global__ void softmax_xent_forward(unsigned int rows, unsigned int classes, float scale,
//                                        const float* logits, const unsigned int* labels, float* loss)
//   {
//       unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
//       if (r >= rows) return;
//       const float* x = logits + r * classes;
//       float m, s;
//       row_max_sum(x, classes, m, s);
//       unsigned int label = labels[r];
//       loss[r] = label < classes ? scale * (logf(s) - (x[label] - m)) : NAN;
//   }
//   __global__ void softmax_xent_backward(unsigned int rows, unsigned int classes, float scale,
//                                         const float* logits, const unsigned int* labels,
//                                         const float* dloss, float* dlogits)
//   {
//       unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
//       if (r >= rows) return;
//       const float* x = logits + r * classes;
//       float m, s;
//       row_max_sum(x, classes, m, s);
//       unsigned int label = labels[r];
//       float g = label < classes ? scale * dloss[0] : NAN;
//       for (unsigned int j = 0; j < classes; ++j)
//           dlogits[r * classes + j] = g * (expf(x[j] - m) / s - (j == label ? 1.0f : 0.0f));
//   }
//
//   softmax_xent_forward<<<(rows + 255) / 256, 256>>>(rows, classes, 1.0f / rows, d_logits, d_labels, d_loss);
//
// __device__ 函数(在 GPU 上执行、只能从 GPU 代码里调用的普通函数,kernel 和别的 __device__ 函数
// 都能调它)在 MSL 里就是普通的 C++ 函数,
// 下面的 static 是 C++ 的意思:只在本文件里用。指针参数照样要写地址空间,
// 引用参数写 thread(每个线程自己的变量)。

#include <metal_stdlib>
using namespace metal;

static void row_max_sum(device const float* x, uint classes, thread float& m, thread float& s)
{
    m = x[0];
    for (uint j = 1; j < classes; ++j) m = fmax(m, x[j]);
    s = 0.0f;
    for (uint j = 0; j < classes; ++j) s += exp(x[j] - m);
}

kernel void softmax_xent_forward(constant uint&      rows    [[buffer(0)]],
                                 constant uint&      classes [[buffer(1)]],
                                 constant float&     scale   [[buffer(2)]],
                                 device const float* logits  [[buffer(3)]],
                                 device const uint*  labels  [[buffer(4)]],
                                 device float*       loss    [[buffer(5)]],
                                 uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    device const float* x = logits + r * classes;
    float m, s;
    row_max_sum(x, classes, m, s);
    uint label = labels[r];
    loss[r] = label < classes ? scale * (log(s) - (x[label] - m)) : NAN;
}

kernel void softmax_xent_backward(constant uint&      rows    [[buffer(0)]],
                                  constant uint&      classes [[buffer(1)]],
                                  constant float&     scale   [[buffer(2)]],
                                  device const float* logits  [[buffer(3)]],
                                  device const uint*  labels  [[buffer(4)]],
                                  device const float* dloss   [[buffer(5)]],
                                  device float*       dlogits [[buffer(6)]],
                                  uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    device const float* x = logits + r * classes;
    float m, s;
    row_max_sum(x, classes, m, s);
    uint label = labels[r];
    float g = label < classes ? scale * dloss[0] : NAN;
    for (uint j = 0; j < classes; ++j)
        dlogits[r * classes + j] = g * (exp(x[j] - m) / s - (j == label ? 1.0f : 0.0f));
}
