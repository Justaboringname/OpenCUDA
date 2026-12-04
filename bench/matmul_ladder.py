"""矩阵乘的性能阶梯。对第 3 层 MATMUL_BACKENDS 里的每个后端、每个方阵尺寸 N 计时,
换算成 GFLOP/s = 2·N³ / 秒(每个乘加算两次浮点运算)。

运行:python3 bench/matmul_ladder.py [--quick] [--sizes 256,512] [--backends naive,smem]
    [--iters 20] [--max-ms 100] [--out 路径]

每个数据点计的是什么(先连续跑满 0.3 秒预热,--quick 0.1 秒;再连续提交 3 批,每批 --iters 次,默认 20):
* GPU 时间(主指标):一批 iters 次矩阵乘连续提交,最后一起等(rt.synchronize)。读每个 launch 的 command
  buffer 在 GPU 上的开始、结束时刻(第 2 层 Launch.gpu_times()),一次矩阵乘的时间 = 它发出的 launch 的
  时间区间的并集长度。只有 mpp_half 一次发三个:A、B 各一次 float→half 转换,加一次乘法,表里的数含转换。
  两次转换互不依赖,在 GPU 上同时跑,直接相加会把重叠的部分算两遍(复核时测得 N = 1024 到 4096 时多算
  12% 到 27%),所以取并集。整个 bench 开头 rt.set_launch_batch(1):第 2 层默认把多次 launch 攒进一个 command buffer,
  那样 gpu_times() 量到的是整批;这里每次 launch 一个 command buffer、只装一次 dispatch,数里含 command buffer 自身的
  少量固定开销。
  同一批的各次写同一个 C,hazard tracking 让后一次等前一次写完,调用之间不重叠(复核实测只发一个 launch 的
  后端,相邻两个 command buffer 的区间最多重叠约 0.4 微秒)。每个点都核对:整批的并集 / 次数和每次并集之和
  / 次数差出 2% 以上就打印。
  小尺寸时 Python 提交一次要几十微秒,比 GPU 算一次还慢,GPU 在两次之间闲着。并集只算 GPU 忙的部分;
  闲着的时间(整批跨度 - 并集)占跨度 5% 以上的点会打印出来,这些点是 GPU 没喂饱时一次次断开跑的,只能当参考。
  复核时(M5 Max)是 N = 256 的 smem、mpp、mpp_half 和 N = 512 的 mpp_half,N = 1024 的 mpp_half 偶尔也有一批
  闲着 8%;其余 N ≥ 1024 的点闲置在 1% 以内。
  mpp_half 一次占三个 command buffer,20 次就是 60 个,接近一个 queue 最多 64 个在途的上限,到了上限
  commandBuffer() 会阻塞等前面的跑完,不会死锁。
  没选的读法(复核时都测过):「整批跨度 / 次数」在 GPU 喂饱时和并集只差 0.1% 以内,喂不饱时把空闲也算进去
  (N = 256 的 mpp_half 算出的 GFLOP/s 低八成多);「每次调完就等,再读 GPU 时间」开发时在 N = 256 见过不同
  轮次差 4 倍多,复核时没复现,原因没查明;各次写不同的 C(互相独立)时,前五级的 command buffer 在 GPU 上会
  同时跑,各自的时长被拉长,N ≥ 512 时相加比并集多出五到八成,测的也不再是「一次矩阵乘」(simdgroup、mpp
  这样跑也不重叠,原因没查明)。
* 墙钟,两种:「每次调完就等」从调用后端(Python 检查参数、录命令、commit)到等到它的 launch 全部结束,
  用 time.perf_counter 计,小尺寸时主要是提交开销;「一批」是上面每批从第一次调用到 synchronize 返回的总时间 / iters。
* 表里是中位数,括号里是全部采样换算的 [最低, 最高] GFLOP/s。JSON 里留全部采样(毫秒)和每个 launch 的原始
  GPU 时间区间(毫秒,相对这一批第一个 launch 的开始),画图时可以换别的读法。
* 慢的写法不跑大尺寸:用上一个尺寸的 GPU 中位数乘 (N / 上一个 N)³ 估这一次要多久,超过 --max-ms 就跳过,
  表里打印估计值。
* 每个数据点顺带和 numpy 的结果比一次,JSON 里记最大绝对误差,只是防「快但算错」,正经对拍在 tests/。
* GPU 利用率:开头和结尾(结尾先停 1 秒)各读一次 ioreg 里 AGXAccelerator 的 Device Utilization %,打印并写进
  JSON。复核时实测自己的负载停下 0.1 秒后仍读到 100,1 秒后读到 0,所以它只反映最近一秒左右;开头不是 0,
  说明有别的程序在用 GPU,数字会偏慢。
参照线(只在 bench/ 里出现,不进计算路径;import 不到就跳过),都只有墙钟:
* numpy:float32 的 np.matmul(A, B, out=C),C 事先分配好(和本项目的后端一样不算分配)。本机 numpy 链接
  Accelerate,跑在 CPU 上。它本来就是同步的,只有「每次调完」一种。
* MLX:每次调完是 mx.matmul 之后 mx.eval 强制求值;一批是先建 iters 个 mx.matmul 再一起 mx.eval。跑在 GPU 上,
  含 MLX 自己的调度开销。一批里的矩阵乘互相独立(本项目的一批写同一个 C),GPU 上可能同时跑,小尺寸时对它
  有利:复核时把本项目的前五级改成各写各的 C,N = 256、512 时 GPU 吞吐最多高出八成(reg2d)。
  浮点选项:MLX 0.29.3 的源码里 Metal kernel 都关了 fast math(预编译的用 -fno-fast-math,见
  mlx/backend/metal/kernels/CMakeLists.txt;运行时编译的 setFastMathEnabled(false),见 device.cpp),
  和本项目的 safe 同一方向;本机装的 wheel 能查到一半:mlx.metallib 里预编译模块的元数据都是 air.compile.fast_math_disable,运行时编译那条路径只能看源码。
局限:同一台机器上别的程序(包括别的进程用 GPU)会让数字变慢、变抖;GPU 频率随温度和负载变,
Metal 不让应用锁频;小尺寸时固定开销占大头,GFLOP/s 偏低是开销,不全是 kernel 慢。
"""
import argparse
import ctypes
import datetime
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # 让脚本找到 opencuda 包
from opencuda import layer2_runtime as rt   # noqa: E402
from opencuda import layer3_blas as blas    # noqa: E402

BATCHES = 3


def sysctl(name):
    """读 macOS 的 sysctl 字符串(机器型号、CPU 名),用 libc 的 sysctlbyname,不另起进程。"""
    libc, size = ctypes.CDLL(None), ctypes.c_size_t(0)
    libc.sysctlbyname(name.encode(), None, ctypes.byref(size), None, 0)
    buf = ctypes.create_string_buffer(size.value)
    libc.sysctlbyname(name.encode(), buf, ctypes.byref(size), None, 0)
    return buf.value.decode()


def gpu_utilization():
    """ioreg 里 GPU 的 Device Utilization %(整数),读不到返回 None。起一个子进程,所以只在开头结尾各读一次。"""
    try:
        text = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"],
                              capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r'"Device Utilization %"=(\d+)', text)
    return int(found.group(1)) if found else None


def union_ms(intervals):
    """若干 (开始, 结束) 时间区间(秒)的并集总长,换成毫秒。重叠的部分只算一次。"""
    total, reached = 0.0, float("-inf")
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, reached))
        reached = max(reached, end)
    return total * 1e3


def time_calls(call, iters, warm_s):
    """同步调用 call(),每次调完就有结果。先连着调满 warm_s 秒,再采 iters 次墙钟(毫秒)。"""
    deadline = time.perf_counter() + warm_s
    while time.perf_counter() < deadline:
        call()
    walls = []
    for _ in range(iters):
        t0 = time.perf_counter()
        call()
        walls.append((time.perf_counter() - t0) * 1e3)
    return walls


def measure_ours(backend, a, b, c, n, iters, warm_s):
    """返回 dict:gpu_ms(每次矩阵乘的并集)、wall_ms、batch_wall_ms 的采样,和每批的统计与原始区间。"""
    deadline = time.perf_counter() + warm_s
    while True:   # 预热也是连续提交,至少一批
        [backend(a, b, c, n, n, n) for _ in range(iters)]
        rt.synchronize()
        if time.perf_counter() >= deadline:
            break
    gpu, batch_wall, batches = [], [], []
    for _ in range(BATCHES):
        t0 = time.perf_counter()
        calls = [backend(a, b, c, n, n, n) for _ in range(iters)]
        rt.synchronize()
        batch_wall.append((time.perf_counter() - t0) * 1e3 / iters)
        times = [[launch.gpu_times() for launch in launches] for launches in calls]   # 都跑完了,不再等
        flat = [t for call in times for t in call]
        first, last = min(t[0] for t in flat), max(t[1] for t in flat)
        gpu += [union_ms(call) for call in times]
        batches.append({"union_ms": union_ms(flat) / iters, "span_ms": (last - first) * 1e3 / iters,
                        "sum_ms": sum(end - start for start, end in flat) * 1e3 / iters,
                        "raw_ms": [[[round((s - first) * 1e3, 4), round((e - first) * 1e3, 4)] for s, e in call]
                                   for call in times]})
    wall = time_calls(lambda: [launch.elapsed_ms() for launch in backend(a, b, c, n, n, n)], iters, 0.0)
    return {"gpu_ms": gpu, "wall_ms": wall, "batch_wall_ms": batch_wall, "batches": batches}


def references(A, B, iters, warm_s):
    """参照线:(名字, 测量函数)。MLX import 不到就只有 numpy。"""
    C = np.empty_like(A)
    refs = [("numpy (CPU)", lambda: {"wall_ms": time_calls(lambda: np.matmul(A, B, out=C), iters, warm_s)})]
    try:
        import mlx.core as mx
    except ImportError:
        return refs
    a, b = mx.array(A), mx.array(B)
    mx.eval(a, b)

    def mlx_batch():
        t0 = time.perf_counter()
        mx.eval(*[mx.matmul(a, b) for _ in range(iters)])
        return (time.perf_counter() - t0) * 1e3 / iters
    refs.append(("mlx (GPU)", lambda: {"wall_ms": time_calls(lambda: mx.eval(mx.matmul(a, b)), iters, warm_s),
                                       "batch_wall_ms": [mlx_batch() for _ in range(BATCHES)]}))
    return refs


def gflops(n, ms):
    return 2.0 * n ** 3 / (ms * 1e-3) / 1e9


def pad(text, width, right=True):
    """按终端显示宽度补空格:中文字符占两格,str.rjust 按一格算,表会歪。"""
    gap = " " * max(0, width - sum(2 if ord(ch) > 0x2E7F else 1 for ch in text))
    return gap + text if right else text + gap


def cell(n, samples):
    if not samples:
        return "-"
    return f"{gflops(n, statistics.median(samples)):.0f} ({gflops(n, max(samples)):.0f}-{gflops(n, min(samples)):.0f})"


def main():
    parser = argparse.ArgumentParser(description="矩阵乘性能阶梯")
    parser.add_argument("--sizes", help="逗号分隔的方阵边长,默认 256,512,1024,2048,4096(--quick:256,512,1024)")
    parser.add_argument("--backends", help=f"逗号分隔,默认全部:{','.join(blas.MATMUL_BACKENDS)}")
    parser.add_argument("--iters", type=int, help="每批的次数,默认 20(--quick:5)")
    parser.add_argument("--quick", action="store_true", help="小尺寸、少采样,几秒跑完,用来试跑")
    parser.add_argument("--max-ms", type=float, default=100.0, help="估计单次矩阵乘超过这么多毫秒就跳过(默认 100)")
    parser.add_argument("--out", help="JSON 路径,默认 bench/results/matmul_ladder.json(--quick:matmul_ladder_quick.json)")
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")] if args.sizes else (
        [256, 512, 1024] if args.quick else [256, 512, 1024, 2048, 4096])
    names = args.backends.split(",") if args.backends else list(blas.MATMUL_BACKENDS)
    unknown = [name for name in names if name not in blas.MATMUL_BACKENDS]
    if unknown:
        parser.error(f"没有这些后端:{unknown},有的是:{', '.join(blas.MATMUL_BACKENDS)}")
    iters = args.iters or (5 if args.quick else 20)
    warm_s = 0.1 if args.quick else 0.3
    out = args.out or os.path.join(ROOT, "bench", "results",
                                   "matmul_ladder_quick.json" if args.quick else "matmul_ladder.json")
    rt.set_launch_batch(1)   # 每次 launch 一个 command buffer:GPU 时间按 launch 量,见开头的说明

    util_before = gpu_utilization()   # 在本进程用 GPU 之前读
    print(f"{rt.device_name()},{sysctl('hw.model')},macOS {platform.mac_ver()[0]};每点预热 {warm_s} 秒,"
          f"再测 {BATCHES} 批 × {iters} 次")
    print(f"开始前 GPU 利用率(ioreg Device Utilization %):{util_before}"
          + ("。不是 0:有别的程序在用 GPU,数字会偏慢" if util_before else ""))
    rng = np.random.default_rng(0)
    points, last, notes = [], {}, []   # last[名字] = (上一个尺寸, GPU 中位数毫秒),给跳过大尺寸用
    for n in sorted(sizes):
        A = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
        B = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
        with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 tests/test_kernels.py
            want = A @ B
            a, b, c = rt.to_device(A), rt.to_device(B), rt.malloc(4 * n * n)
            runs = [(name, "opencuda", lambda be=blas.MATMUL_BACKENDS[name]: measure_ours(be, a, b, c, n, iters, warm_s))
                    for name in names]
            runs += [(name, "reference", run) for name, run in references(A, B, iters, warm_s)]
            for name, kind, run in runs:
                point = {"backend": name, "kind": kind, "n": n}
                if name in last:
                    prev_n, prev_ms = last[name]
                    est = prev_ms * (n / prev_n) ** 3
                    if est > args.max_ms:
                        point.update(status="skipped", est_ms=est)
                        points.append(point)
                        continue
                if kind == "opencuda":   # 先把 C 填成哨兵,免得没写全的后端「继承」上一个后端的正确结果
                    rt.memcpy_htod(c, np.full(n * n, 1e30, np.float32))
                point.update(status="ok", **run())
                if kind == "opencuda":
                    last[name] = (n, statistics.median(point["gpu_ms"]))
                    point["max_abs_err"] = float(np.max(np.abs(rt.to_host(c, np.float32, (n, n)) - want)))
                    batches = point["batches"]
                    overlap = [1 - x["union_ms"] * iters / sum(point["gpu_ms"][i * iters:(i + 1) * iters])
                               for i, x in enumerate(batches)]
                    idle = [1 - x["union_ms"] / x["span_ms"] for x in batches]
                    if max(map(abs, overlap)) > 0.02:
                        notes.append(f"{name} N={n}:调用之间有重叠,整批并集比每次并集之和少 "
                                     + "/".join(f"{x * 100:.0f}%" for x in overlap))
                    if max(idle) > 0.05:
                        notes.append(f"{name} N={n}:GPU 闲着 " + "/".join(f"{x * 100:.0f}%" for x in idle)
                                     + "(三批各自的比例;Python 提交跟不上 GPU)")
                points.append(point)
        print(f"  N = {n} 测完")
    time.sleep(1.0)   # 停一秒再读,免得读到自己(见开头的说明)
    util_after = gpu_utilization()

    names_all = list(dict.fromkeys(p["backend"] for p in points))
    for title, key in [("GFLOP/s,按 GPU 时间(连续提交,每次矩阵乘的 launch 时间区间的并集)", "gpu_ms"),
                       ("GFLOP/s,按墙钟,每次调完就等(含 Python 提交开销)", "wall_ms"),
                       ("GFLOP/s,按墙钟,连续提交一批再一起等,总时间 / 次数(MLX 一批里的各次互相独立)", "batch_wall_ms")]:
        print(f"\n{title}。中位数 (最低-最高)")
        print(pad("后端", 22, False) + "".join(pad(f"N={n}", 22) for n in sorted(sizes)))
        for name in names_all:
            row = pad(name, 22, False)
            for n in sorted(sizes):
                p = next(p for p in points if p["backend"] == name and p["n"] == n)
                text = f"跳过(估 {p['est_ms']:.0f} ms)" if p["status"] == "skipped" else cell(n, p.get(key))
                row += pad(text, 22)
            print(row)
    if notes:
        print("\n这些点的 GPU 时间要打折扣看:\n  " + "\n  ".join(notes))
    errors = {}
    for p in points:
        if "max_abs_err" in p:
            errors[p["backend"]] = max(errors.get(p["backend"], 0.0), p["max_abs_err"])
    print("\n各后端和 numpy 结果的最大绝对误差(各尺寸里最大的;mpp_half 的输入先舍入成 half,误差大几个数量级"
          "是预期的;正经对拍见 tests/test_matmul_ladder.py):")
    print("  " + ",".join(f"{name} {err:.1e}" for name, err in errors.items()))
    print(f"结束后(停 1 秒)GPU 利用率:{util_after}")

    try:
        import mlx.core as mx
        mlx_version = mx.__version__
    except ImportError:
        mlx_version = None
    report = {
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": {"hw_model": sysctl("hw.model"), "cpu": sysctl("machdep.cpu.brand_string"),
                    "gpu": rt.device_name(), "macos": platform.mac_ver()[0], "python": platform.python_version(),
                    "numpy": np.__version__, "mlx": mlx_version},
        "settings": {"sizes": sorted(sizes), "backends": names, "iters": iters, "batches": BATCHES, "warmup_s": warm_s,
                     "max_ms": args.max_ms, "quick": args.quick, "launch_batch": rt.LAUNCH_BATCH},
        "gpu_utilization": {"before": util_before, "after_1s_idle": util_after},
        "method": "见 bench/matmul_ladder.py 开头的 docstring。gpu_ms:连续提交时每次矩阵乘发出的 launch 的 GPU 时间区间"
                  "的并集(mpp_half 含两次 float→half 转换);wall_ms:每次调完就等的墙钟;batch_wall_ms:一批的总墙钟 / 次数;"
                  "batches:每批的 union_ms(整批并集 / 次数)、span_ms(整批跨度 / 次数)、sum_ms(各 launch 时长之和 / 次数)"
                  "和 raw_ms(每次调用的每个 launch 的 [开始, 结束],毫秒,相对这批第一个 launch 的开始)。参照线只有墙钟。",
        "notes": notes,
        "points": points,
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"完整结果:{os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
