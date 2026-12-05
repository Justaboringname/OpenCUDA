// adamw_multi.metal:AdamW 一次 launch 更新好几个参数(最多 GROUP = 7 个)。每个元素的算式和 adamw.metal 的 adamw 一字不差,
// 每个参数各自的步数、偏差修正 bc1、bc2 也照旧(由主机按各自的步数算好,放进结构体),所以和每个参数各发一次 adamw 逐位相同。
//
// 为什么:小 GPT 最小的配置一步训练受 launch 次数限制,每个参数一次 adamw 就是 54 次 launch(中、大配置 70、102 次),
// 每次只更新几万个数。这里一次 launch 管 7 个参数,54 次变 8 次。
//
// 怎么找到自己属于第几个参数:结构体里的 start[j] 是第 j 个参数的第一个元素排在第几个线程,start[GROUP] 是总数;
// 第 i 个线程往后找到 start[j] ≤ i < start[j+1] 的那个 j,管第 j 个参数的第 i - start[j] 个元素。不满 7 个参数时,
// 后面的槽位 start 都等于总数(0 个元素,不会有线程落进去),buffer 由主机拿最后一个参数的那几块重复绑上(Metal 要求
// kernel 声明的每个 buffer 都绑了)。每个参数的 p、g、m、v 各是一块独立的 buffer,offset 都是 0(第 2 层「一个 Tensor
// 独占一块 buffer」的规矩不变,hazard tracking 照旧管用);7 个参数 × 4 块 + 1 个结构体 = 29 个槽,Metal 一个 compute
// 函数最多 31 个 buffer 槽。
// 结构体 AdamWGroup 按值传:第 2 层的 launch 收一个字节数相同的 numpy 数组,用 setBytes 抄进 command buffer
// (不到 4 KB;布局由 layer3_transformer.adamw_multi_step 排好,改结构体要一起改)。
//
// CUDA 一侧:写法和 adamw.metal 的 CUDA 写法一样,只是参数换成一个按值传的结构体(装着 7 组指针和 start、bc1、bc2,
// CUDA 里指针可以放进结构体,不用占 7 × 4 个参数),kernel 里按 i 找到第 j 组再照抄那三句。这个文件在方言测试的跳过表里
// (方言子集不收结构体参数,自动造输入的测试也造不出合法的 start),那段 CUDA 也就没写出来、没有逐位对过;
// 和 adamw 逐位比的对拍在 tests/test_transformer.py。
// PyTorch 里对应的是 torch.optim.AdamW(..., fused=True):文档说 foreach、fused 两种实现 "are typically faster than the
// for-loop, single-tensor implementation, with fused being theoretically fastest with both vertical and horizontal fusion"
// (PyTorch 2.15 文档;它内部怎么把多个张量打包进一次 launch,这里没有对着源码核)。

#include <metal_stdlib>
using namespace metal;

constant constexpr uint GROUP = 7;   // 一次最多 7 个参数(layer3_transformer.ADAMW_GROUP 要和它一样)

struct AdamWGroup {
    uint  start[GROUP + 1];   // 第 j 个参数管第 start[j] 到 start[j+1] - 1 个线程;start[GROUP] 是元素总数
    float bc1[GROUP];         // 第 j 个参数这一步的 1 - β1^t、1 - β2^t(t 是它自己的步数)
    float bc2[GROUP];
    float lr, beta1, beta2, eps, weight_decay;
};

kernel void adamw_multi(constant AdamWGroup& a  [[buffer(0)]],
                        device float*       p0  [[buffer(1)]],  device const float* g0 [[buffer(2)]],
                        device float*       m0  [[buffer(3)]],  device float*       v0 [[buffer(4)]],
                        device float*       p1  [[buffer(5)]],  device const float* g1 [[buffer(6)]],
                        device float*       m1  [[buffer(7)]],  device float*       v1 [[buffer(8)]],
                        device float*       p2  [[buffer(9)]],  device const float* g2 [[buffer(10)]],
                        device float*       m2  [[buffer(11)]], device float*       v2 [[buffer(12)]],
                        device float*       p3  [[buffer(13)]], device const float* g3 [[buffer(14)]],
                        device float*       m3  [[buffer(15)]], device float*       v3 [[buffer(16)]],
                        device float*       p4  [[buffer(17)]], device const float* g4 [[buffer(18)]],
                        device float*       m4  [[buffer(19)]], device float*       v4 [[buffer(20)]],
                        device float*       p5  [[buffer(21)]], device const float* g5 [[buffer(22)]],
                        device float*       m5  [[buffer(23)]], device float*       v5 [[buffer(24)]],
                        device float*       p6  [[buffer(25)]], device const float* g6 [[buffer(26)]],
                        device float*       m6  [[buffer(27)]], device float*       v6 [[buffer(28)]],
                        uint i [[thread_position_in_grid]])
{
    if (i >= a.start[GROUP]) return;
    uint j = 0;
    while (j + 1 < GROUP && i >= a.start[j + 1]) ++j;   // 空的槽位 start[j] = start[j+1],会被跳过去
    device float* const       ps[GROUP] = {p0, p1, p2, p3, p4, p5, p6};
    device const float* const gs[GROUP] = {g0, g1, g2, g3, g4, g5, g6};
    device float* const       ms[GROUP] = {m0, m1, m2, m3, m4, m5, m6};
    device float* const       vs[GROUP] = {v0, v1, v2, v3, v4, v5, v6};
    device float* p = ps[j];
    device const float* g = gs[j];
    device float* m = ms[j];
    device float* v = vs[j];
    uint k = i - a.start[j];
    float lr = a.lr, beta1 = a.beta1, beta2 = a.beta2, eps = a.eps, weight_decay = a.weight_decay;
    float bc1 = a.bc1[j], bc2 = a.bc2[j];
    // 下面五句照抄 adamw.metal(写法一变,编译器合成乘加的位置就可能不同,末位就不再逐位相同)
    float mi = beta1 * m[k] + (1.0f - beta1) * g[k];
    float vi = beta2 * v[k] + (1.0f - beta2) * g[k] * g[k];
    m[k] = mi;
    v[k] = vi;
    p[k] = p[k] * (1.0f - lr * weight_decay) - lr / bc1 * mi / (sqrt(vi) / sqrt(bc2) + eps);
}
