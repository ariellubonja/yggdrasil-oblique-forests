#!/usr/bin/env python3
"""Look-at figures (not the paper figure): how vectorized binning moves the histogram/Exact-HWY break-even
from beyond 262k rows (scalar binner) to ~230 / ~770 rows. Four candidate charts, one PNG each.
Usage: plot_breakeven_shift.py <results dir> [--threads 48]"""
import argparse
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_e2e import EVAL, open_text, bin_means, load_nodes, parity  # noqa: E402

INK, MUTED, GRID, EXACT = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#4a4a4a"
COL = {"scalar": "#00b894", "avx2": "#257de0", "avx512": "#f47230"}
LBL = {"scalar": "Scalar binner, 64 bins", "avx2": "Vectorized AVX2, 64 bins", "avx512": "Vectorized AVX-512, 256 bins"}
DATASETS = ["HIGGS", "SUSY", "Epsilon", "YouTube8M"]
MARK = {"HIGGS": "o", "SUSY": "s", "Epsilon": "D", "YouTube8M": "^"}
P = {"HIGGS": 6, "SUSY": 5, "Epsilon": 45, "YouTube8M": 34}


def style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def curves(res, ds, t, scalar=False):
    d = f"{res}/s1_HIGGS_controls/disable_std_upper_bound_vectorization" if scalar else f"{res}/s1_{ds}"
    c = load_nodes(glob.glob(f"{d}/finder_microbench_nodes_*_tree.csv*")[0], EVAL, t, "real", "alternate")
    return {arm: bin_means(*c[arm], 8) for arm in c}


def save(fig, res, name):
    out = os.path.join(res, "breakeven_charts", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print(out)


def chart1(res, t):
    """Crossover curves: histogram / Exact-HWY cost per finder call, HIGGS."""
    vec, sca = curves(res, "HIGGS", t), curves(res, "HIGGS", t, scalar=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axhline(1, color=MUTED, lw=0.9, ls=":")
    ax.text(10.5, 1.04, "Exact HWY (VQSort) = 1", color=MUTED, fontsize=8, va="bottom")
    for key, (cur, arm) in {"scalar": (sca, "hist64"), "avx2": (vec, "hist64"), "avx512": (vec, "hist256")}.items():
        (ne, ce), (nh, ch) = cur["exact"], cur[arm]
        r = ch / np.interp(np.log(nh), np.log(ne), ce)
        ax.plot(nh, r, color=COL[key], lw=2, label=LBL[key])
        x = parity(ne, ce, nh, ch)
        if not np.isnan(x):
            ax.plot(x, 1, "o", color=COL[key], ms=8, mec="white", mew=1.2, zorder=5)
            dx = -8 if key == "avx2" else 8
            ax.annotate(f"{x:.0f} rows", (x, 1), xytext=(dx, -16), textcoords="offset points",
                        ha="right" if key == "avx2" else "left",
                        fontsize=8.5, color=INK, fontweight="bold")
        else:
            ax.annotate("never crosses: break-even > 262k rows", (nh[-1], r[-1]), xytext=(-6, 14),
                        textcoords="offset points", ha="right", fontsize=8.5, color=INK, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    ax.set_xscale("log")
    ax.set_xlim(8, 3e5)
    ax.set_ylim(0, 4)
    ax.set_xlabel("Node size (rows)")
    ax.set_ylabel("Histogram cost / Exact HWY cost")
    ax.set_title(f"HIGGS, {t} threads: histograms beat Exact below the dotted line", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    save(fig, res, "1_crossover_ratio.png")


def chart2(res, t):
    """Absolute cost per row by node size: why the break-even moves."""
    vec, sca = curves(res, "HIGGS", t), curves(res, "HIGGS", t, scalar=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ne, ce = vec["exact"]
    ax.plot(ne, ce / ne, color=EXACT, lw=2.2, label="Exact HWY (VQSort)")
    for key, (cur, arm) in {"scalar": (sca, "hist64"), "avx2": (vec, "hist64"), "avx512": (vec, "hist256")}.items():
        nh, ch = cur[arm]
        ax.plot(nh, ch / nh, color=COL[key], lw=2, label=LBL[key])
        x = parity(*cur["exact"], nh, ch)
        if not np.isnan(x):
            ax.plot(x, np.interp(np.log(x), np.log(nh), ch / nh), "o", color=COL[key], ms=8, mec="white", mew=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8, 3e5)
    ax.set_xlabel("Node size (rows)")
    ax.set_ylabel("Finder cost per row (ns, log)")
    ax.set_title(f"HIGGS, {t} threads: vectorized binning cuts the per-row cost below Exact's", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.6, which="both")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    for key in ("scalar", "avx2"):
        nh, ch = (sca if key == "scalar" else vec)["hist64"]
        y = (ch / nh)[-1]
        ax.annotate(f"{y:.1f} ns/row", (nh[-1], y), xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color=INK, va="center")
    ax.annotate(f"{(ce / ne)[-1]:.1f} ns/row", (ne[-1], (ce / ne)[-1]), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=INK, va="center")
    save(fig, res, "2_cost_per_row.png")


def chart3(res, t):
    """Share of Exact finder work in nodes >= tau, i.e. the work a histogram can take over."""
    taus = [("scalar", 262144, "tau = 262k (scalar: at most this)"), ("avx512", 1000, "tau = 1000 (AVX-512)"),
            ("avx2", 250, "tau = 250 (AVX2)")]
    share = {k: [] for k, _, _ in taus}
    for ds in DATASETS:
        ne, ce = curves(res, ds, t)["exact"]
        rows = list(csv.DictReader(open_text(f"{res}/nodes/node_hist_{ds}_64_thr400.csv")))
        n = np.array([float(r["num_examples"]) for r in rows])
        cnt = np.array([float(r["count"]) for r in rows])
        cost = cnt * P[ds] * np.where(n > ne[-1], ce[-1] * n / ne[-1], np.interp(np.log(np.maximum(n, 1)), np.log(ne), ce))
        for k, tau, _ in taus:
            share[k].append(100 * cost[n >= tau].sum() / cost.sum())
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(DATASETS))
    w = 0.26
    for i, (k, tau, lab) in enumerate(taus):
        bars = ax.bar(x + (i - 1) * w, share[k], w * 0.92, color=COL[k], label=lab)
        for b, v in zip(bars, share[k]):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, ["YouTube-8M" if d == "YouTube8M" else d for d in DATASETS])
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Exact finder time in nodes >= tau (%)")
    ax.set_title("Share of split-finding work a histogram may take over", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=3, bbox_to_anchor=(0, 1.02))
    save(fig, res, "3_work_share.png")


def chart4(res, t):
    """Break-even per binner, one dot per dataset; scalar as an arrow past the measured range."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    rows = [("avx512", "hist256"), ("avx2", "hist64"), ("scalar", "hist64")]
    for y, (key, arm) in enumerate(rows):
        if key == "scalar":
            ax.annotate("", xy=(9e5, y), xytext=(2.62e5, y),
                        arrowprops=dict(arrowstyle="-|>", color=COL[key], lw=2.2))
            ax.plot(2.62e5, y, "o", color=COL[key], ms=8, mec="white", mew=1.2)
            ax.text(2.4e5, y + 0.22, "HIGGS: no crossover up to 262k rows", ha="right", fontsize=8, color=INK)
            continue
        for ds in DATASETS:
            c = curves(res, ds, t)
            xv = parity(*c["exact"], *c[arm])
            ax.plot(xv, y, MARK[ds], color=COL[key], ms=8, mec="white", mew=1.0, ls="none")
        vals = [parity(*curves(res, d, t)["exact"], *curves(res, d, t)[arm]) for d in DATASETS]
        ax.text(max(vals) * 1.25, y, f"{min(vals):.0f}-{max(vals):.0f} rows", va="center", fontsize=8.5,
                color=INK, fontweight="bold")
    ax.set_yticks(range(3), [LBL[k] for k, _ in rows])
    ax.set_xscale("log")
    ax.set_xlim(80, 1.2e6)
    ax.set_ylim(-0.6, 2.7)
    ax.set_xlabel("Break-even node size vs Exact HWY (rows, log)")
    ax.set_title(f"Break-even, {t} threads", loc="left", fontsize=10)
    ax.grid(axis="x", color=GRID, lw=0.6)
    h = [plt.Line2D([], [], color=MUTED, marker=MARK[d], ls="none", ms=7,
                    label="YouTube-8M" if d == "YouTube8M" else d) for d in DATASETS]
    ax.legend(handles=h, frameon=False, ncol=4, loc="lower right", fontsize=8)
    save(fig, res, "4_breakeven_dots.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("res")
    p.add_argument("--threads", type=int, default=48)
    a = p.parse_args()
    style()
    for f in (chart1, chart2, chart3, chart4):
        f(a.res, a.threads)


if __name__ == "__main__":
    main()
