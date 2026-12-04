"""用 CUDA 的写法画 Mandelbrot 集,在 Apple GPU 上跑。

Mandelbrot 集:复平面上的点 c,从 z = 0 开始反复做 z ← z² + c,|z| 一直不超过 2 的点在集合里(涂黑)。
其余的点 |z| 迟早超过 2(「逃逸」),逃逸前迭代了几次决定像素的颜色。像素之间互不相干,正好一个
GPU 线程管一个像素:kernel 用 threadIdx / blockIdx / blockDim 算出自己是哪个像素,和 CUDA 教程里的
二维 grid 写法一样。kernel 用 CUDA 方言写,经 rt.compile_cuda() 翻成 MSL、由 Metal 编译(见 cuda_dialect.py);
上色和写 PNG 在主机上用 numpy 和标准库(zlib + struct)做,不在 GPU 的计算路径上。全程 float32
(Apple GPU 没有 fp64):放大到像素间距接近 float32 能分辨的最小间隔时,图会变成一块块的。

运行:python3 -B examples/mandelbrot.py(想换个地方放大,改下面的 ZOOM)
输出:examples/out/mandelbrot.png(全景)、examples/out/mandelbrot_zoom.png(局部放大)
"""
import os
import struct
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # 让脚本找到 opencuda 包
from opencuda import layer2_runtime as rt

ZOOM = ((-0.7436, 0.1318), 0.006, 2000)   # 放大图的中心 (实部, 虚部)、在复平面上的宽度、最大迭代次数

CUDA_SOURCE = """\
__global__ void mandelbrot(unsigned int width, unsigned int height, float x0, float y0, float step,
                           unsigned int max_iter, unsigned int* iters)
{
    unsigned int px = blockIdx.x * blockDim.x + threadIdx.x;   // 这个线程管第 px 列、第 py 行的像素
    unsigned int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;                   // 图边上多出来的线程什么都不做
    float cx = x0 + px * step;                                 // 像素 → 复平面上的点 c = cx + cy·i
    float cy = y0 + py * step;
    float x = 0.0f, y = 0.0f;                                  // z = x + y·i,从 0 开始
    unsigned int i = 0;
    while (i < max_iter && x * x + y * y <= 4.0f) {            // |z|² > 4 就是 |z| > 2:逃逸了
        float t = x * x - y * y + cx;                          // z² + c 的实部
        y = 2.0f * x * y + cy;                                 // 虚部
        x = t;
        i++;
    }
    iters[py * width + px] = i;
}

// 同一件事,只是乘法都单独成句、乘完不在同一句里加:编译器没机会把乘加融合成一次 FMA(只舍入一次)。
__global__ void mandelbrot_split(unsigned int width, unsigned int height, float x0, float y0, float step,
                                 unsigned int max_iter, unsigned int* iters)
{
    unsigned int px = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;
    float sx = px * step, sy = py * step;
    float cx = x0 + sx, cy = y0 + sy, x = 0.0f, y = 0.0f;
    unsigned int i = 0;
    for (; i < max_iter; i++) {
        float xx = x * x, yy = y * y, xy2 = 2.0f * x * y;
        if (!(xx + yy <= 4.0f)) break;
        x = xx - yy + cx;
        y = xy2 + cy;
    }
    iters[py * width + px] = i;
}"""


def view(width, height, center, span):
    """左下角像素对应的点 (x0, y0) 和像素间距 step(span 是图在复平面上的宽度)。都是 float32,GPU 和参照共用。"""
    step = span / width
    return np.float32(center[0] - step * width / 2), np.float32(center[1] - step * height / 2), np.float32(step)


def launch(kernel, width, height, params, max_iter, out):
    """二维发射:16×16 的 block,grid 向上取整。CUDA: mandelbrot<<<dim3(gx, gy), dim3(16, 16)>>>(...);"""
    grid = ((width + 15) // 16, (height + 15) // 16)
    return kernel.launch(grid, (16, 16), np.uint32(width), np.uint32(height), *params, np.uint32(max_iter), out)


def reference(width, height, params, max_iter):
    """numpy 的逐像素参照,和 kernel 一个式子一个式子对应,全程 float32,只更新还没逃逸的像素。"""
    x0, y0, step = params
    cx, cy = np.meshgrid(x0 + np.arange(width, dtype=np.float32) * step, y0 + np.arange(height, dtype=np.float32) * step)
    x, y = np.zeros_like(cx), np.zeros_like(cx)
    iters, alive = np.zeros(cx.shape, np.int64), np.ones(cx.shape, bool)
    for _ in range(max_iter):
        alive &= x * x + y * y <= np.float32(4)
        xa, ya = x[alive], y[alive]
        x[alive], y[alive] = xa * xa - ya * ya + cx[alive], np.float32(2) * xa * ya + cy[alive]
        iters[alive] += 1
    assert x.dtype == y.dtype == cx.dtype == np.float32   # numpy 2 里 int64 × float32 会悄悄变 float64
    return iters


def colorize(iters, max_iter):
    """直方图均衡:按「比多少比例的像素逃逸得早」取色,每段颜色分到的像素差不多一样多。集合里的点涂黑。"""
    palette = np.array([[0, 7, 100], [32, 107, 203], [237, 255, 255], [255, 170, 0], [0, 2, 0]], np.float64)
    inside = iters >= max_iter
    rank = np.cumsum(np.bincount(iters[~inside], minlength=max_iter)) / max(1, int((~inside).sum()))
    t = rank[np.minimum(iters, max_iter - 1)]
    stops = np.linspace(0, 1, len(palette))
    rgb = np.stack([np.interp(t, stops, palette[:, c]) for c in range(3)], axis=-1).astype(np.uint8)
    rgb[inside] = 0
    return rgb[::-1]   # 第 0 行是虚部最小的一行;PNG 从上往下存,翻过来让虚轴朝上


def write_png(path, rgb):
    """最简单的 PNG:8 位 RGB,一个 IDAT 块,每行开头一个 0 字节(不做行滤波)。"""
    height, width, _ = rgb.shape
    raw = np.hstack([np.zeros((height, 1), np.uint8), rgb.reshape(height, width * 3)]).tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
module = rt.compile_cuda(CUDA_SOURCE, "mandelbrot")   # CUDA 方言 → MSL → Metal 编译器

# 1. 对拍:一张小图,两边都不是 16 的倍数,边上的 block 有一部分线程落在图外。
#    输出 buffer 先填满哨兵、多留 64 个:漏写的像素、越界的写都看得出来。
W, H, ITER, SENTINEL = 252, 168, 500, 0xDEADBEEF
params = view(W, H, (-0.75, 0.0), 3.0)
t0 = time.perf_counter()
want = reference(W, H, params, ITER)
print(f"对拍 {W}×{H},最大迭代 {ITER}。numpy 参照用了 {time.perf_counter() - t0:.2f} 秒")
for name in ("mandelbrot", "mandelbrot_split"):
    buf = rt.to_device(np.full(W * H + 64, SENTINEL, np.uint32))
    launch(module.kernel(name), W, H, params, ITER, buf)
    got = rt.to_host(buf, np.uint32, W * H + 64)
    assert (got[W * H:] == SENTINEL).all() and (got[:W * H] != SENTINEL).all(), "有像素漏写,或写出了界"
    diff = np.abs(got[:W * H].reshape(H, W).astype(np.int64) - want)
    print(f"  {name}:{int((diff > 0).sum())} / {W * H} 个像素和参照不同(差 1 的 {int((diff == 1).sum())} 个,"
          f"差超过 1 的 {int((diff > 1).sum())} 个),最大差 {int(diff.max())}")
    if diff.any():   # 迭代次数越多,离集合越近
        print(f"    这些像素在参照里最少也迭代了 {int(want[diff > 0].min())} 次(全图的中位数是 {int(np.median(want))} 次)")
print("  两个 kernel 是同一串式子。mandelbrot 允许编译器把一句里的 a*b + c 融合成一次 FMA(只舍入一次),numpy 先乘后加、"
      "\n  舍入两次;mandelbrot_split 不给它这个机会。集合边上的迭代是混沌的,差 1 个 ulp 也可能让逃逸时刻差很多步。")

# 2. 两张大图。每张先跑一次预热,再跑 10 次取 GPU 时间的中位数(Launch.elapsed_ms,单个 command buffer)。
#    第 2 层默认把多次 launch 攒进一个 command buffer,elapsed_ms 量的是整个 command buffer;
#    这里先 set_launch_batch(1),每次 launch 一个 command buffer,量到的就是这一次。
rt.set_launch_batch(1)
W, H = 1920, 1280
buf = rt.malloc(4 * W * H)
for filename, (center, span, max_iter) in (("mandelbrot.png", ((-0.75, 0.0), 3.0, 500)), ("mandelbrot_zoom.png", ZOOM)):
    params = view(W, H, center, span)
    launch(module.kernel("mandelbrot"), W, H, params, max_iter, buf).elapsed_ms()
    gpu, wall = [], []
    for _ in range(10):
        t0 = time.perf_counter()
        gpu.append(launch(module.kernel("mandelbrot"), W, H, params, max_iter, buf).elapsed_ms())
        wall.append((time.perf_counter() - t0) * 1e3)
    iters = rt.to_host(buf, np.uint32, (H, W)).astype(np.int64)
    total, ms = int(iters.sum()), float(np.median(gpu))
    ulps = float(params[2] / np.spacing(np.float32(max(abs(center[0]), abs(center[1])))))
    write_png(os.path.join(HERE, "out", filename), colorize(iters, max_iter))
    print(f"\n{filename}:中心 ({center[0]}, {center[1]}),宽 {span},{W}×{H},最大迭代 {max_iter}")
    print(f"  像素间距是 float32 在这里能分辨的最小间隔的 {ulps:.0f} 倍;{(iters >= max_iter).mean():.1%} 的像素在集合里")
    print(f"  GPU 时间中位数 {ms:.2f} ms(墙钟 {float(np.median(wall)):.2f} ms),共 {total / 1e6:.0f} 百万次迭代,"
          f"每秒 {total / ms / 1e6:.1f} 十亿次")
rt.free(buf)
print(f"\n图写在 {os.path.join(HERE, 'out')}")
