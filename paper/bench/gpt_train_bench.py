"""Same-machine training-speed comparison: OpenCUDA vs MLX on the same character-level GPT.

One process, variants timed in turn over several rounds; reports the median wall clock per step.
Random data (as in the repository's own speed tables), batch 64, vocabulary 81, AdamW.

Run:  python3 paper/bench/gpt_train_bench.py [--configs S M L] [--rounds 5] [--out results.json]
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

VOCAB, BATCH, LR, WD = 81, 64, 1e-3, 0.01
CONFIGS = {   # context, width, heads, layers, steps per round
    "S": (64, 128, 4, 3, 200),
    "M": (128, 192, 6, 4, 100),
    "L": (256, 384, 6, 6, 30),
}


def batch_for(rng, T):
    x = rng.integers(0, VOCAB, (BATCH, T))
    y = rng.integers(0, VOCAB, BATCH * T).astype(np.uint32)
    return x, y


# ---------------------------------------------------------------- OpenCUDA

def opencuda_variant(backend, T, width, heads, layers):
    from opencuda.layer4_autograd import Tensor, cross_entropy
    from opencuda.layer4_half import set_matmul
    from opencuda.layer4_transformer import GPT, AdamW

    model = GPT(VOCAB, T, width=width, heads=heads, layers=layers, seed=0)
    opt = AdamW(model.parameters(), lr=LR)
    n_params = sum(p.size for p in model.parameters())

    def step(x, y):
        set_matmul(backend)                 # global switch; set every step because variants alternate
        labels = Tensor.from_numpy(y)       # before the forward pass: from_numpy is a synchronization point
        loss = cross_entropy(model(x), labels)
        loss.backward()
        opt.step()
        return loss.item()                  # waits for every kernel of this step

    return step, n_params


# ---------------------------------------------------------------- MLX

def mlx_variant(T, width, heads, layers, compiled, dtype_name):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
            self.query, self.key, self.value, self.proj = (nn.Linear(width, width) for _ in range(4))
            self.fc, self.out = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

        def __call__(self, x):
            B, T_, C = x.shape
            h = self.ln1(x)
            q, k, v = (f(h).reshape(B, T_, heads, C // heads).transpose(0, 2, 1, 3)
                       for f in (self.query, self.key, self.value))
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(C // heads), mask="causal")
            x = x + self.proj(y.transpose(0, 2, 1, 3).reshape(B, T_, C))
            return x + self.out(nn.relu(self.fc(self.ln2(x))))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens, self.positions = nn.Embedding(VOCAB, width), nn.Embedding(T, width)
            self.blocks = [Block() for _ in range(layers)]
            self.ln_f, self.head = nn.LayerNorm(width), nn.Linear(width, VOCAB)   # no weight tying, as in OpenCUDA

        def __call__(self, idx):
            x = self.tokens(idx) + self.positions(mx.arange(idx.shape[1]))
            for block in self.blocks:
                x = block(x)
            return self.head(self.ln_f(x))

    mx.random.seed(0)
    model = GPT()
    if dtype_name != "float32":
        model.set_dtype(getattr(mx, dtype_name))
    mx.eval(model.parameters())
    opt = optim.AdamW(learning_rate=LR, weight_decay=WD)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))

    def loss_fn(x, y):
        logits = model(x).reshape(-1, VOCAB).astype(mx.float32)
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def update(x, y):
        loss, grads = loss_and_grad(x, y)
        opt.update(model, grads)
        return loss

    if compiled:
        state = [model.state, opt.state]
        update = mx.compile(update, inputs=state, outputs=state)

    def step(x, y):
        loss = update(mx.array(x), mx.array(y))
        mx.eval(loss, model.parameters(), opt.state)   # MLX is lazy: force the whole step
        return loss.item()

    return step, n_params


# ---------------------------------------------------------------- driver

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["S", "M", "L"])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    import mlx.core as mx
    results = {"batch": BATCH, "vocab": VOCAB, "rounds": args.rounds, "mlx": mx.__version__, "configs": {}}
    for name in args.configs:
        T, width, heads, layers, steps = CONFIGS[name]
        shape = (T, width, heads, layers)
        variants = {
            "opencuda half": opencuda_variant("half", *shape),
            "opencuda mpp": opencuda_variant("mpp", *shape),
            "mlx float32": mlx_variant(*shape, compiled=False, dtype_name="float32"),
            "mlx float32 compiled": mlx_variant(*shape, compiled=True, dtype_name="float32"),
            "mlx float16 compiled": mlx_variant(*shape, compiled=True, dtype_name="float16"),
            "mlx bfloat16 compiled": mlx_variant(*shape, compiled=True, dtype_name="bfloat16"),
        }
        rng = np.random.default_rng(1)
        times = {k: [] for k in variants}
        last_loss = {}
        failed = {}
        for k, (step, _) in variants.items():           # warm-up: kernel compilation, caches
            try:
                for _ in range(args.warmup):
                    step(*batch_for(rng, T))
            except Exception as e:                      # a variant the framework can't run is reported, not hidden
                failed[k] = f"{type(e).__name__}: {e}"[:200]
        for r in range(args.rounds):
            for k, (step, _) in variants.items():
                if k in failed:
                    continue
                for _ in range(steps):
                    x, y = batch_for(rng, T)
                    tick = time.perf_counter()
                    last_loss[k] = step(x, y)
                    times[k].append(time.perf_counter() - tick)
        out = {}
        print(f"\n== {name}: context {T}, width {width}, {heads} heads, {layers} layers; "
              f"{steps} steps x {args.rounds} rounds per variant")
        for k, (_, n_params) in variants.items():
            if k in failed:
                print(f"  {k:24s} FAILED  {failed[k]}")
                out[k] = {"failed": failed[k]}
                continue
            med = statistics.median(times[k])
            per_round = [statistics.median(times[k][i * steps:(i + 1) * steps]) for i in range(args.rounds)]
            sps = 1.0 / med
            lo, hi = 1.0 / max(per_round), 1.0 / min(per_round)
            finite = math.isfinite(last_loss[k])
            print(f"  {k:24s} {sps:8.2f} steps/s  (rounds {lo:.2f}-{hi:.2f})  params {n_params:,}  "
                  f"last loss {last_loss[k]:.4f}{'' if finite else '  NOT FINITE'}")
            out[k] = {"steps_per_s": sps, "round_min": lo, "round_max": hi, "params": int(n_params),
                      "last_loss": last_loss[k] if finite else None}
        results["configs"][name] = out
        del variants
        mx.clear_cache()
        from opencuda import layer3_blas
        layer3_blas.empty_cache()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
