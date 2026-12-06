"""MLX matrix-multiply throughput by dtype, to see whether a 16-bit accelerated path is in use.

N x N times N x N, one call evaluated at a time; reports the median over several batches.

Run:  python3 paper/bench/mlx_matmul_probe.py [--n 2048 4096] [--out probe.json]
"""
import argparse
import json
import statistics
import time

import mlx.core as mx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    results = {"mlx": mx.__version__, "calls": args.calls, "batches": args.batches, "gflops": {}}
    print("mlx", mx.__version__)
    for n in args.n:
        for name in ("float32", "bfloat16", "float16"):
            dtype = getattr(mx, name)
            a = mx.random.normal((n, n)).astype(dtype)
            b = mx.random.normal((n, n)).astype(dtype)
            mx.eval(a, b)
            for _ in range(3):                       # warm-up: kernel compilation
                mx.eval(a @ b)
            per_call = []
            for _ in range(args.batches):
                tick = time.perf_counter()
                for _ in range(args.calls):
                    mx.eval(a @ b)                   # MLX is lazy: force each product
                per_call.append((time.perf_counter() - tick) / args.calls)
            gflops = 2 * n ** 3 / statistics.median(per_call) / 1e9
            results["gflops"][f"{n} {name}"] = gflops
            print(f"  N={n:5d} {name:9s} {gflops:10.0f} GFLOP/s")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
