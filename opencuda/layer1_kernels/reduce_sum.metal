// reduce_sum.metal:求和归约的一轮。每个 block 把自己负责的 blockDim 个元素加成一个部分和,
// 写到 out[blockIdx]。主机端拿这些部分和再 launch 一轮,直到只剩一个数。
// 这是第一个用到 block 内共享内存和 block 内同步的 kernel。
//
// 等价的 CUDA 写法:
//
//   __global__ void reduce_sum(unsigned int n, const float* in, float* out)
//   {
//       __shared__ float partial[1024];               // 本 block 的线程共享,block 结束就没了
//       unsigned int tid = threadIdx.x;
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       partial[tid] = (i < n) ? in[i] : 0.0f;        // 越界线程填 0,也就是加法的单位元
//       __syncthreads();                              // 等全组都写完,才能读别人的槽位
//       // 每轮把后一半加到前一半上。active 是奇数时,正中间那个这轮不动,留到下一轮
//       for (unsigned int active = blockDim.x; active > 1; active = (active + 1) / 2) {
//           unsigned int offset = (active + 1) / 2;   // 后一半从这里开始
//           if (tid + offset < active) partial[tid] += partial[tid + offset];
//           __syncthreads();
//       }
//       if (tid == 0) out[blockIdx.x] = partial[0];
//   }
//
//   // 主机端:block 不超过 1024(partial 的大小),不必是 2 的幂
//   reduce_sum<<<(n + 255) / 256, 256>>>(n, d_in, d_partial);
//
// 常见的教科书写法是 for (s = blockDim.x / 2; s > 0; s >>= 1),它要求 block 是 2 的幂:
// block = 96 时 s 依次是 48、24、12、6、3、1,s = 3 那轮之后 partial[2] 再也没人加,结果悄悄少一截。
// 上面的写法在 block 是 2 的幂时和它完全一样,不是 2 的幂时也对。
//
// 两条规矩,CUDA 和 Metal 一样:
// 1. 越界线程不能提前 return,要把自己的槽位填成 0。树形相加会读 partial[tid + offset],
//    最后一个不满的组里,越界线程的槽位不填,就是没初始化过的值。
//    (MSL 规范 6.10.1 说 Apple 芯片上已结束的线程不会卡住屏障,但别依赖这一点,规范的总规矩
//    仍是组里每个线程都要走到屏障。)
// 2. 屏障放在 if 外面。if 只管加法,所有线程每轮都要走到 threadgroup_barrier。
//    循环次数只取决于 block 大小,组里每个线程都一样,所以每轮的屏障人人都会走到。

#include <metal_stdlib>
using namespace metal;

kernel void reduce_sum(constant uint&      n          [[buffer(0)]],
                       device const float* in         [[buffer(1)]],
                       device float*       out        [[buffer(2)]],
                       uint                block_idx  [[threadgroup_position_in_grid]],   // blockIdx.x
                       uint                block_dim  [[threads_per_threadgroup]],        // blockDim.x
                       uint                tid        [[thread_position_in_threadgroup]]) // threadIdx.x
{
    threadgroup float partial[1024];                     // __shared__ float partial[1024];
    uint i = block_idx * block_dim + tid;
    partial[tid] = (i < n) ? in[i] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);     // __syncthreads();
    for (uint active = block_dim; active > 1; active = (active + 1) / 2) {
        uint offset = (active + 1) / 2;   // 后一半从这里开始
        if (tid + offset < active) partial[tid] += partial[tid + offset];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out[block_idx] = partial[0];
}
