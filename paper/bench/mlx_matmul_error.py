"""How accurate is MLX's float32 matrix multiply on this GPU?

Multiplies two random float32 matrices on the GPU and reports the relative Frobenius error
against a float64 reference, next to two yardsticks computed on the CPU: numpy's float32
product, and a float64 product of the same inputs rounded to half precision first.

Run:  python3 paper/bench/mlx_matmul_error.py [--n 512 2048] [--out error.json]
"""
import argparse
import json

import mlx.core as mx
import numpy as np


def rel(c, ref):
    return float(np.linalg.norm(c.astype(np.float64) - ref) / np.linalg.norm(ref))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    results = {"mlx": mx.__version__, "relative_error": {}}
    print("mlx", mx.__version__)
    rng = np.random.default_rng(0)
    for n in args.n:
        a = rng.standard_normal((n, n)).astype(np.float32)
        b = rng.standard_normal((n, n)).astype(np.float32)
        ref = a.astype(np.float64) @ b.astype(np.float64)
        row = {
            "mlx float32 (GPU)": rel(np.array(mx.array(a) @ mx.array(b)), ref),
            "numpy float32 (CPU)": rel(a @ b, ref),
            "inputs rounded to half, float64 product": rel(
                a.astype(np.float16).astype(np.float64) @ b.astype(np.float16).astype(np.float64), ref),
        }
        results["relative_error"][str(n)] = row
        for k, v in row.items():
            print(f"  N={n:5d} {k:42s} {v:.2e}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
