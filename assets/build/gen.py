#!/usr/bin/env python3
"""Generate the README SVGs (hero / ladder, each dark + light) and ladder_summary.json.

Built on the shared README image kit (same THEMES, fonts, hero geometry and helpers as the
other repos); this repo's own figures are at the bottom. Each figure is ONE layout function
fed a theme dict, so the dark and light variants share geometry exactly and differ only in
colour. Figure text is English, like the other repos (one set of images for every README
language; translate the alt text, not the image).

Every number in the ladder figure is computed here from the two benchmark runs in
bench/results/ (see the docstring of bench/matmul_ladder.py for what each field means),
and the same numbers go to assets/build/ladder_summary.json, so a README table built
from that file matches the figure.

Run from the repo root:  python3 assets/build/gen.py
Writes assets/<name>-dark.svg, assets/<name>-light.svg and assets/build/ladder_summary.json.
Standard library only, Python 3.9. Re-running gives byte-identical output.
"""
import json
import os
import statistics
import sys

OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # assets/
REPO = os.path.dirname(OUT)

# ============================================================================
# Words. Change the name here and re-run; nothing else needs editing.
# ============================================================================
NAME = "Open CUDA"         # project name (the Python package is `opencuda`)
NAME_GLOSS = ""            # optional small text shown after NAME
EYEBROW = "TEACHING PROJECT · METAL"
SUBTITLE = [               # 1-3 lines, <= ~34 characters each
    "CUDA's four layers, each built tiny,",
    "on the Apple GPU (Metal).",
    "Wired top to bottom; trains MNIST.",
]
# Hero diagram: (layer number, layer, what CUDA calls it), top to bottom.
HERO_LAYERS = [("4", "framework", "PyTorch"), ("3", "library", "cuBLAS"),
               ("2", "runtime", "libcudart"), ("1", "kernel", "__global__")]

# Ladder figure. Keys must match bench/results/*.json; order = ladder order.
LADDER_N = 2048            # the largest size every level was measured at (4096 skips two)
BASIS = "batch_wall_ms"    # see BASIS_NOTE; the only timing that exists for every bar
BASELINE = "naive"         # "×N" is relative to this level
LEVELS = [                 # (backend, one-line idea for someone who never wrote a GPU kernel)
    ("uncoalesced", ["Same as level 1 with the thread layout flipped: threads side by side",
                     "read memory far apart. A deliberately bad example, not a starting point."]),
    ("naive", ["One thread per output; threads side by side read memory side by side."]),
    ("smem", ["Each group first copies 32×32 tiles into fast on-chip memory and shares them."]),
    ("reg1d", ["Each thread computes 8 outputs, so every value it loads is used 8 times."]),
    ("reg2d", ["Each thread computes a 4×4 block of outputs."]),
    ("simdgroup", ["32 threads make one 8×8 matrix multiply-accumulate call together (CUDA: wmma)."]),
    ("mpp", ["Metal 4's matmul2d: name the tile of C to compute, the library does the rest."]),
    ("mpp_half", ["Level 6 on half-precision copies of A and B (conversion time included).",
                  "The jump suggests M5's Neural Accelerators are used: inferred*, not observed."]),
]
REFS = [                   # (backend key in the JSON, label, one line)
    ("mlx (GPU)", "MLX (GPU)", "mx.matmul in Apple's MLX {mlx}, on the same GPU."),
    ("numpy (CPU)", "numpy (CPU)", "np.matmul in numpy {numpy}, on the CPU through Apple Accelerate."),
]
SOURCES = ["bench/results/matmul_ladder.json", "bench/results/matmul_ladder_run2.json"]
WHISKER_MIN_PX = 4         # draw a slowest-fastest line only where it is at least this wide
# Colour of the anti-example bar: a recessive grey (THEMES token). `muted` is too close to clay
# for full-colour readers (OKLab ΔE 12.7 dark / 13.0 light, below the dataviz floor of 15);
# `conn` is under 3:1 on the card, which is allowed because the bar's value is printed beside it.
ANTI = "conn"

# ============================================================================
# Shared README image kit (same as the other repos)
# ============================================================================
SANS = ('-apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, '
        '"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif')
MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'

# Same palette as claude-code-model-routing. Do not add colours: two accents only
# (clay = the thing that matters / warm, sage = the supporting side).
THEMES = {
    "dark": dict(
        bg="#181818", panel="#212121", hair="#2f2f2f",
        text="#ecece8", muted="#9b9a94",
        clay="#d97757", sage="#9bb07c",
        grid="#2a2a2a", axis="#4b4a46", conn="#5a5955", dots="#3b3b39", node="#333332",
        band="#ecece8", band_op="0.055", band_label="#9b9a94",
    ),
    "light": dict(
        bg="#faf9f5", panel="#ffffff", hair="#e6e3d9",
        text="#1f1e1c", muted="#6f6d66",
        clay="#b3532f", sage="#5f7347",
        grid="#ebe8df", axis="#c4c0b4", conn="#c4bfb2", dots="#dcd8cd", node="#dedacf",
        band="#1f1e1c", band_op="0.045", band_label="#67655e",
    ),
}

# Hero geometry (keep identical across repos so the profile reads as one set)
HERO_W, HERO_H = 1280, 420
LEFT_X = 72                 # eyebrow / tagline x; title sits 4px left of it
TITLE_MAX_W = 560           # title must end before x = 632
RIGHT_X0, RIGHT_X1 = 660, 1216   # right-hand diagram lives in this band
DIAG_Y0, DIAG_Y1 = 56, 364


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_open(w, h, title, desc=None):
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="t">',
        f'<title id="t">{esc(title)}</title>',
    ]
    if desc:
        out.append(f"<desc>{esc(desc)}</desc>")
    return out


def base_style(t, extra=""):
    return f"""<style>
.sans {{ font-family: {SANS}; }}
.mono {{ font-family: {MONO}; }}
.tx {{ fill: {t['text']}; }}
.mu {{ fill: {t['muted']}; }}
.clay {{ fill: {t['clay']}; }}
.sage {{ fill: {t['sage']}; }}
.eyebrow {{ font-size: 22px; letter-spacing: 4px; }}
.title {{ font-weight: 700; letter-spacing: -1.5px; }}
.tag {{ font-size: 28px; }}
.node {{ font-size: 24px; font-weight: 600; }}
.sub {{ font-size: 22px; }}
.cap {{ font-size: 22px; }}
.small {{ font-size: 20px; }}
.num {{ font-variant-numeric: tabular-nums; }}
{extra}</style>"""


def card(w, h, t):
    # 1px hairline border drawn on the half-pixel so it stays crisp.
    return (f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="20" '
            f'fill="{t["bg"]}" stroke="{t["hair"]}" stroke-width="1"/>')


def hero_left(eyebrow, title, taglines, title_size=76, gloss=""):
    """Left block of the hero: mono eyebrow, big wordmark, up to 3 tagline lines.

    eyebrow: short category in CAPS (<= ~24 chars)
    title:   the wordmark; gloss: optional smaller muted text right after it
    taglines: 1-3 short lines (<= ~34 characters each at 28px)
    title_size: lower it (min 56) if the title would pass TITLE_MAX_W.
    """
    g = (f'<tspan class="mu" dx="18" style="font-size:{round(title_size * 0.55)}px;'
         f'letter-spacing:2px;font-weight:500">{esc(gloss)}</tspan>') if gloss else ""
    out = [f'<text class="mono eyebrow mu" x="{LEFT_X}" y="104">{esc(eyebrow)}</text>',
           f'<text class="sans title tx" x="{LEFT_X - 4}" y="190" '
           f'style="font-size:{title_size}px">{esc(title)}{g}</text>']
    for i, line in enumerate(taglines[:3]):
        out.append(f'<text class="sans tag mu" x="{LEFT_X}" y="{250 + 40 * i}">{esc(line)}</text>')
    return out


def node(t, x, y, w, h, label, sub=None, dot="clay", rx=14):
    """Rounded panel with a coloured dot, a bold label and an optional muted sub-line.
    (x, y) is the top-left corner. Height 48 fits a label only; 100 fits label + sub."""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
           f'fill="{t["panel"]}" stroke="{t["node"]}" stroke-width="1.5"/>']
    if sub is None:
        cy = y + h / 2
        if dot:
            out.append(f'<circle cx="{x + 22}" cy="{cy}" r="5" fill="{t[dot]}"/>')
        out.append(f'<text class="sans node tx" x="{x + (36 if dot else 20)}" y="{cy + 8}">{esc(label)}</text>')
    else:
        if dot:
            out.append(f'<circle cx="{x + 22}" cy="{y + 32}" r="5" fill="{t[dot]}"/>')
        out.append(f'<text class="sans node tx" x="{x + (36 if dot else 20)}" y="{y + 40}">{esc(label)}</text>')
        out.append(f'<text class="sans sub mu" x="{x + (36 if dot else 20)}" y="{y + 72}">{esc(sub)}</text>')
    return out


def text_w(s, size, bold=False):
    """Rough rendered width of s in the system sans (no font metrics in the standard library).
    Within about 10% for Latin text; used for spacing and for the overflow warnings below."""
    w = 0.0
    for ch in s:
        if ch in "il.,:;'!|()[] j·":
            w += 0.27
        elif ch in "ftr-":
            w += 0.36
        elif ch in "mwMW":
            w += 0.86
        elif ord(ch) > 0x2E7F:   # CJK
            w += 1.0
        elif ch.isupper():
            w += 0.66
        else:
            w += 0.54
    return w * size * (1.08 if bold else 1.0)


def warn_if_wide(what, s, size, limit, bold=False):
    if text_w(s, size, bold) > limit:
        print(f"warning: {what} may not fit ({text_w(s, size, bold):.0f} > {limit} px): {s!r}", file=sys.stderr)


def hbar(x, y, length, h, r=4):
    """Horizontal bar path: square at the baseline (left), rounded data end (right)."""
    r = min(r, length / 2, h / 2)
    x1 = x + length
    return (f"M{x:.1f} {y:.1f} H{x1 - r:.1f} A{r:.1f} {r:.1f} 0 0 1 {x1:.1f} {y + r:.1f} "
            f"V{y + h - r:.1f} A{r:.1f} {r:.1f} 0 0 1 {x1 - r:.1f} {y + h:.1f} H{x:.1f} Z")


def write_all(builders):
    """builders: {"hero": fn(t) -> svg string, ...}. Writes <name>-{dark,light}.svg."""
    for name, fn in builders.items():
        for mode, t in THEMES.items():
            path = os.path.join(OUT, f"{name}-{mode}.svg")
            with open(path, "w", encoding="utf-8") as f:
                f.write(fn(t))
            print("wrote", os.path.relpath(path, REPO))


# ============================================================================
# Data: the two benchmark runs -> per backend, per size, per timing basis
# ============================================================================
def gflops(n, ms):
    return 2.0 * n ** 3 / (ms * 1e-3) / 1e9


def load_runs():
    runs = []
    for rel in SOURCES:
        with open(os.path.join(REPO, rel), encoding="utf-8") as f:
            runs.append(json.load(f))
    first = runs[0]
    for r in runs[1:]:   # pooling only makes sense for the same machine and settings
        assert r["machine"] == first["machine"], "runs come from different machines"
        assert r["settings"] == first["settings"], "runs used different settings"
    return runs


def samples(runs, backend, n, basis):
    """All samples (ms) of one basis, pooled over the runs, or None if the basis is missing.

    batch_wall_ms for numpy: numpy is synchronous, so a batch of calls submitted back to back
    and then waited for takes exactly the sum of the single calls; the batch value is the
    mean of the run's timed calls (one batch per run)."""
    out = []
    for r in runs:
        p = next(p for p in r["points"] if p["backend"] == backend and p["n"] == n)
        if p["status"] != "ok":
            return None
        if basis in p:
            out += p[basis]
        elif basis == "batch_wall_ms" and backend.startswith("numpy"):
            out.append(statistics.mean(p["wall_ms"]))
        else:
            return None
    return out


BASIS_NOTE = {
    "gpu_ms": "GPU time: per matmul, the union of the GPU [start, end] intervals of the launches it issued, "
              "20 calls submitted back to back (bench's main metric). Only this repo's eight levels have it.",
    "batch_wall_ms": "Wall clock of one batch: 20 calls submitted back to back, one wait at the end, total / 20. "
                     "numpy is synchronous, so its batch value is the mean of the run's 20 timed calls "
                     "(one value per run). MLX's 20 calls are independent and may overlap on the GPU; this "
                     "repo's all write one C and run one after another. Used by the ladder figure.",
    "wall_ms": "Wall clock of a single call, waiting after each one (includes Python submission and the wait).",
}


def stats(n, ms):
    # The figure prints these stored (rounded) values, so a table formatted from this file matches it.
    med = statistics.median(ms)
    return {"samples": len(ms), "median_ms": round(med, 5), "median_gflops": round(gflops(n, med), 2),
            "min_gflops": round(gflops(n, max(ms)), 2), "max_gflops": round(gflops(n, min(ms)), 2)}


def summarize(runs):
    first = runs[0]
    sizes = first["settings"]["sizes"]
    names = list(dict.fromkeys(p["backend"] for p in first["points"]))
    assert [k for k, _ in LEVELS] == first["settings"]["backends"], "LEVELS out of step with the bench"
    backends = []
    for name in names:
        kind = next(p["kind"] for p in first["points"] if p["backend"] == name)
        entry = {"backend": name, "kind": kind}
        if kind == "opencuda":
            entry["level"] = [k for k, _ in LEVELS].index(name)
        entry["sizes"] = {}
        for n in sizes:
            pts = [next(p for p in r["points"] if p["backend"] == name and p["n"] == n) for r in runs]
            if any(p["status"] != "ok" for p in pts):
                entry["sizes"][str(n)] = {"status": "skipped", "est_ms_per_run": [round(p.get("est_ms", 0), 3) for p in pts]}
                continue
            cell = {"status": "ok"}
            for basis in ("gpu_ms", "batch_wall_ms", "wall_ms"):
                ms = samples(runs, name, n, basis)
                if ms is not None:
                    cell[basis] = stats(n, ms)
                    if basis == "batch_wall_ms" and name.startswith("numpy"):
                        cell[basis]["derived_from"] = "wall_ms: mean of each run's timed calls (numpy is synchronous)"
            entry["sizes"][str(n)] = cell
        backends.append(entry)
    # ×N relative to the baseline level, per size and basis (same basis on both sides)
    base = next(b for b in backends if b["backend"] == BASELINE)
    for b in backends:
        for n, cell in b["sizes"].items():
            for basis, st in cell.items():
                if not isinstance(st, dict):
                    continue
                ref = base["sizes"][n].get(basis)
                st["x_" + BASELINE] = round(st["median_gflops"] / ref["median_gflops"], 4) if ref else None
    m = first["machine"]
    return {
        "generated_by": "assets/build/gen.py (do not edit by hand; re-run the script)",
        "sources": [{"file": rel, "created": r["created"]} for rel, r in zip(SOURCES, runs)],
        "machine": m,
        "settings": first["settings"],
        "gpu_utilization_per_run": [r["gpu_utilization"] for r in runs],
        "units": "GFLOP/s = 2·N³ / time (N×N times N×N, float32 in memory; mpp_half rounds A and B to half on the GPU, "
                 "conversion included). min/max = slowest/fastest sample, median over the samples pooled from all runs.",
        "bases": BASIS_NOTE,
        "figure": {"n": LADDER_N, "basis": BASIS, "baseline": BASELINE, "files": "assets/ladder-{dark,light}.svg"},
        "backends": backends,
    }


SUMMARY_RUNS = load_runs()
SUMMARY = summarize(SUMMARY_RUNS)


def cell(backend, n=LADDER_N):
    return next(b for b in SUMMARY["backends"] if b["backend"] == backend)["sizes"][str(n)]


# ============================================================================
# opencuda figures
# ============================================================================
def hero(t):
    W, H = HERO_W, HERO_H
    name = f"{NAME} ({NAME_GLOSS})" if NAME_GLOSS else NAME
    s = svg_open(W, H, f"{name}: {' '.join(SUBTITLE)} The four layers and their CUDA counterparts: "
                       + "; ".join(f"{num} {layer}, CUDA's {cuda}" for num, layer, cuda in HERO_LAYERS) + ".")
    s.append(base_style(t, ".hdr { font-size: 19px; letter-spacing: 2px; }\n"))
    s.append(card(W, H, t))
    warn_if_wide("hero title", NAME, 76, TITLE_MAX_W - (text_w(NAME_GLOSS, 42) + 18 if NAME_GLOSS else 0), bold=True)
    for line in SUBTITLE:
        warn_if_wide("hero subtitle line", line, 28, RIGHT_X0 - LEFT_X - 24)
    s += hero_left(EYEBROW, NAME, SUBTITLE, gloss=NAME_GLOSS)

    # Right: the four layers, sliced top to bottom by one clay line through their dots.
    x0, x1 = 716, RIGHT_X1
    top, h, pitch = 116, 54, 64
    dot_x = x0 + 26
    s.append(f'<text class="mono hdr mu" x="{dot_x + 22}" y="{top - 22}">LAYER</text>')
    s.append(f'<text class="mono hdr mu" x="{x1 - 22}" y="{top - 22}" text-anchor="end">IN CUDA</text>')
    for i, (num, layer, cuda) in enumerate(HERO_LAYERS):
        y = top + pitch * i
        s.append(f'<text class="mono cap mu num" x="{x0 - 30}" y="{y + h / 2 + 8}" text-anchor="middle">{num}</text>')
        s.append(f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="{h}" rx="12" '
                 f'fill="{t["panel"]}" stroke="{t["node"]}" stroke-width="1.5"/>')
        s.append(f'<text class="sans node tx" x="{dot_x + 22}" y="{y + h / 2 + 8}">{esc(layer)}</text>')
        s.append(f'<text class="mono cap sage" x="{x1 - 22}" y="{y + h / 2 + 7}" text-anchor="end">{esc(cuda)}</text>')
    y_first, y_last = top + h / 2, top + pitch * (len(HERO_LAYERS) - 1) + h / 2
    s.append(f'<line x1="{dot_x}" y1="{y_first - 40}" x2="{dot_x}" y2="{y_last + 40}" stroke="{t["clay"]}" '
             'stroke-width="3" stroke-linecap="round"/>')
    for i in range(len(HERO_LAYERS)):
        s.append(f'<circle cx="{dot_x}" cy="{top + pitch * i + h / 2}" r="7" fill="{t["clay"]}" '
                 f'stroke="{t["panel"]}" stroke-width="3"/>')
    s.append("</svg>")
    return "\n".join(s) + "\n"


def fmt_x(v):
    return f"×{v:.1f}"


def ladder(t):
    W = 1280
    m = SUMMARY["machine"]
    st = SUMMARY["settings"]
    n_runs = len(SUMMARY_RUNS)
    rows = []   # (kind, backend, label, number, idea lines, stats on BASIS, gpu stats or None)
    for i, (key, idea) in enumerate(LEVELS):
        c = cell(key)
        assert c["status"] == "ok", f"{key} was not measured at N = {LADDER_N}"
        rows.append(("anti" if i == 0 else "level", key, key, str(i), idea, c[BASIS], c.get("gpu_ms")))
    for key, label, line in REFS:
        c = cell(key)
        rows.append(("ref", key, label, "", [line.format(mlx=m["mlx"], numpy=m["numpy"])], c[BASIS], None))

    # Scale: linear from zero; the widest mark (incl. its slowest-fastest line) gets BAR_MAX px.
    BX0, BAR_MAX, BAR_H = 264, 760, 20
    k = BAR_MAX / max(r[5]["max_gflops"] for r in rows)

    def spread_px(r):
        return (r[5]["max_gflops"] - r[5]["min_gflops"]) * k

    # Numbers for the footnote, all computed.
    gaps = [(r[6]["median_gflops"] - r[5]["median_gflops"]) / r[6]["median_gflops"] for r in rows if r[6]]
    if min(gaps) >= 0:
        gap_text = f"{min(gaps) * 100:.1f}–{max(gaps) * 100:.1f}% below"
    else:
        gap_text = f"within ±{max(abs(g) for g in gaps) * 100:.1f}% of"
    thin = [r for r in rows if spread_px(r) < WHISKER_MIN_PX]
    wide = [r for r in rows if spread_px(r) >= WHISKER_MIN_PX]
    thin_pct = max((r[5]["max_gflops"] - r[5]["min_gflops"]) / r[5]["median_gflops"] for r in thin) if thin else 0
    dates = sorted({r["created"][:10] for r in SUMMARY["sources"]})
    n_batches = n_runs * st["batches"]

    desc = (f"Horizontal bar chart, GFLOP/s for C = A·B with square N = {LADDER_N} matrices on the {m['gpu']} "
            f"GPU, same timing for every bar (wall clock of 20 calls submitted back to back, divided by 20). "
            + " ".join(f"{('Level ' + r[3] + ' ') if r[3] else 'Reference '}{r[2]}: {r[5]['median_gflops']:,.0f} "
                       f"(slowest-fastest batch {r[5]['min_gflops']:,.0f}-{r[5]['max_gflops']:,.0f}), "
                       f"{fmt_x(r[5]['x_' + BASELINE])} {BASELINE}." for r in rows)
            + " Level 0 is a deliberately bad anti-example. mpp_half includes converting A and B to half; that it "
              "uses the Neural Accelerators is inferred from its throughput, not observed.")
    title = (f"Matrix-multiply ladder on the {m['gpu']}: the same N = {LADDER_N} matmul written eight ways, from "
             f"{rows[1][5]['median_gflops']:,.0f} GFLOP/s (level 1, naive) to {rows[7][5]['median_gflops']:,.0f} "
             f"(level 7, mpp_half), with MLX and numpy as reference points.")
    body = []
    body.append(f'<text class="sans h1 tx" x="48" y="72">Matrix multiply on the {esc(m["gpu"])} GPU, eight ways</text>')
    sub = (f"C = A·B, square N = {LADDER_N} · GFLOP/s, longer is faster · ×N = speed relative to level 1 "
           f"({BASELINE}) · one timing method for every bar")
    warn_if_wide("subtitle", sub, 21, W - 96)
    body.append(f'<text class="sans h2 mu" x="48" y="108">{esc(sub)}</text>')
    # Legend (identity never rides on colour alone: every bar is named and sits in a labelled section)
    lx, ly = 48, 150
    for col, label in (("clay", "ladder level (this repo)"), (ANTI, "anti-example"),
                       ("sage", "reference point, not a ladder level")):
        body.append(f'<circle cx="{lx + 6}" cy="{ly - 6}" r="6" fill="{t[col]}"/>')
        body.append(f'<text class="sans small mu" x="{lx + 22}" y="{ly}">{esc(label)}</text>')
        lx += 22 + round(text_w(label, 20)) + 40

    sections = [("ANTI-EXAMPLE · WHAT NOT TO DO", [r for r in rows if r[0] == "anti"]),
                ("THE LADDER · EACH LEVEL ADDS ONE IDEA", [r for r in rows if r[0] == "level"]),
                ("REFERENCE POINTS · OTHER SOFTWARE, SAME TIMING", [r for r in rows if r[0] == "ref"])]
    y = 210
    for section, srows in sections:
        body.append(f'<text class="mono sec mu" x="48" y="{y}">{esc(section)}</text>')
        y += 22
        for kind, key, label, num, idea, bs, gpu in srows:
            col = {"anti": ANTI, "level": "clay", "ref": "sage"}[kind]
            length = bs["median_gflops"] * k
            lo, hi = bs["min_gflops"] * k, bs["max_gflops"] * k
            xr = bs["x_" + BASELINE]
            tip = (f"{'Level ' + num + ' · ' if num else 'Reference · '}{label} · {bs['median_gflops']:,.0f} GFLOP/s, "
                   f"median of {bs['samples']} batch{'es' if bs['samples'] != 1 else ''} "
                   f"(slowest–fastest {bs['min_gflops']:,.0f}–{bs['max_gflops']:,.0f}) · {fmt_x(xr)} {BASELINE}")
            if gpu:
                tip += f" · by GPU time: {gpu['median_gflops']:,.0f}"
            body.append(f'<g><title>{esc(tip)}</title>')
            # hit target bigger than the mark: the whole row band
            body.append(f'<rect x="40" y="{y - 4}" width="{W - 80}" height="{34 + 26 * len(idea)}" fill="{t["bg"]}" '
                        'fill-opacity="0"/>')
            if num:
                body.append(f'<text class="mono lname mu num" x="48" y="{y + 21}">{num}</text>')
            body.append(f'<text class="mono lname {"mu" if kind == "anti" else "tx"}" x="78" y="{y + 21}">{esc(label)}</text>')
            body.append(f'<path d="{hbar(BX0, y + 4, length, BAR_H)}" fill="{t[col]}"/>')
            end = length
            if hi - lo >= WHISKER_MIN_PX:   # slowest-fastest batch, only where it is visible
                cy = y + 4 + BAR_H / 2
                body.append(f'<g stroke="{t["text"]}" stroke-width="2" stroke-linecap="round">'
                            f'<line x1="{BX0 + lo:.1f}" y1="{cy}" x2="{BX0 + hi:.1f}" y2="{cy}"/>'
                            f'<line x1="{BX0 + lo:.1f}" y1="{cy - 8}" x2="{BX0 + lo:.1f}" y2="{cy + 8}"/>'
                            f'<line x1="{BX0 + hi:.1f}" y1="{cy - 8}" x2="{BX0 + hi:.1f}" y2="{cy + 8}"/></g>')
                end = max(end, hi)
            note = " baseline" if key == BASELINE else ("*" if key == "mpp_half" else "")
            value = f"{bs['median_gflops']:,.0f}"
            warn_if_wide(f"{key} value label", f"{value} {fmt_x(xr)}{note}", 22, W - 48 - (BX0 + end + 14), bold=True)
            body.append(f'<text class="sans val tx" x="{BX0 + end + 14:.1f}" y="{y + 21}">'
                        f'<tspan class="b">{value}</tspan>'
                        f'<tspan class="mu"> {fmt_x(xr)}{esc(note)}</tspan></text>')
            if len(label) * 0.6 * 22 > BX0 - 78 - 16:   # mono: 0.6 em per character
                print(f"warning: name {label!r} may run into its bar", file=sys.stderr)
            for j, line in enumerate(idea):
                warn_if_wide(f"{key} idea", line, 20, W - 48 - BX0)
                body.append(f'<text class="sans idea mu" x="{BX0}" y="{y + 54 + 26 * j}">{esc(line)}</text>')
            body.append("</g>")
            y += 34 + 26 * len(idea) + 22
        y += 18

    # Footnote: measurement conditions, all from the JSON
    y += 4
    body.append(f'<line x1="48" y1="{y}" x2="{W - 48}" y2="{y}" stroke="{t["hair"]}" stroke-width="1"/>')
    wide_names = " and ".join(r[2] for r in wide) if wide else "none"
    foot = [
        f"{m['cpu']} ({m['hw_model']}) · macOS {m['macos']} · measured {', '.join(dates)} · N = {LADDER_N}, "
        f"A, B, C float32 in memory · GFLOP/s = 2N³ ÷ time.",
        f"Timing, the same for every bar: {st['iters']} calls submitted back to back, one wait at the end, wall clock "
        f"÷ {st['iters']}.",
        f"For the eight levels this is {gap_text} their GPU time (the bench's main metric).",
        f"MLX's {st['iters']} calls are independent and may overlap on the GPU; this repo's all write one C and run "
        f"one after another.",
        f"Bar = median of {n_batches} batches ({n_runs} runs × {st['batches']}). numpy is synchronous, so its batch is "
        f"the mean of {st['iters']} timed calls ({n_runs} runs, {n_runs} values).",
        f"Slowest–fastest batch: drawn on {wide_names}; every other bar varies by at most {thin_pct * 100:.1f}%, "
        f"too little to draw.",
        "* mpp_half rounds A and B to half on the GPU, and its time includes that conversion.",
        "   Its use of the Neural Accelerators is inferred from its throughput, not observed: no system interface "
        "reports it.",
    ]
    y += 36
    for line in foot:   # a line starting with spaces continues the one above, indented
        x = 62 if line.startswith(" ") else 48
        warn_if_wide("footnote", line.strip(), 18, W - 48 - x)
        body.append(f'<text class="sans foot mu" x="{x}" y="{y}">{esc(line.strip())}</text>')
        y += 27
    H = y + 14
    s = svg_open(W, H, title, desc)
    s.append(base_style(t, """
.h1 { font-size: 32px; font-weight: 700; letter-spacing: -0.5px; }
.h2 { font-size: 21px; }
.sec { font-size: 18px; letter-spacing: 3px; }
.lname { font-size: 22px; }
.val { font-size: 22px; }
.idea { font-size: 20px; }
.foot { font-size: 18px; }
.b { font-weight: 600; }
"""))
    s.append(card(W, H, t))
    s += body
    s.append("</svg>")
    return "\n".join(s) + "\n"


def write_summary():
    path = os.path.join(OUT, "build", "ladder_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(SUMMARY, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", os.path.relpath(path, REPO))


BUILDERS = {"hero": hero, "ladder": ladder}

if __name__ == "__main__":
    write_summary()
    sys.exit(write_all(BUILDERS))
