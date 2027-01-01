#!/usr/bin/env python3
"""fig:split-search-setup-vs-kernel: time of one split search at 100, 1,000 and 10,000 rows, Exact vs Scalar Random vs Vec. Random vs
Equal Width, split into setup, other kernel time and lookup. One PDF per bin count (64, 256), side by side in the paper.
Totals and lookup are measured (bin means, log-log interpolation at n). Setup = intercept of ns_per_call = a + b * n.
Usage: make_paper_figure_equal_width_setup_vs_kernel.py [out dir]"""
import collections
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import MaxNLocator

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
DATA = os.path.join(REPO, "benchmarks/results/runtime/dynamic_histogram_breakeven",
                    "finder_microbench_m7i_lookup_inside_split_search_with_scalar_random_one_build")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "paper/vectorized_adaptive_spaa27/figures/results")
DATASET, LABEL = "youtube8m_video_train", "YouTube-8M"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"exact": "#4285F4", "scalar": "#34A853", 64: "#9334E6", 256: "#FBBC04", "ew64": "#AD1457", "ew256": "#F06BA8"}
DASH = (0, (4.5, 1.8))  # Vec. Random is dashed, the rest solid
TINT = {"setup": 0.22, "other": 0.52, "lookup": 1.0}  # light to full color

plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "ytick.major.width": 0.6, "ytick.major.size": 2.5, "pdf.fonttype": 42})
LEG = dict(frameon=False, fontsize=6, handletextpad=0.5, columnspacing=1.0, borderaxespad=0, loc="lower center")
tint = lambda c, k: tuple(1 - TINT[k] * (1 - v) for v in matplotlib.colors.to_rgb(c))

pts = collections.defaultdict(list)
for f in glob.glob(f"{DATA}/**/finder_microbench_bins_*.csv", recursive=True):
    for r in csv.DictReader(open(f)):
        if r["threads"] == "1" and r["dataset"] == DATASET:
            pts[r["arm"]].append((float(r["n_mean"]), float(r["ns_per_call"])))
pts = {k: tuple(map(np.array, zip(*sorted(v)))) for k, v in pts.items()}


def at(arm, n):
    x, y = pts[arm]
    return float(np.exp(np.interp(np.log(n), np.log(x), np.log(y))))


def setup(arm):  # as analyze_equal_width_gap.py: least squares on relative error
    x, y = pts[arm]
    return float(np.linalg.lstsq(np.stack([1 / y, x / y], 1), np.ones_like(y), rcond=None)[0][0])


for bins in (64, 256):
    arms = [(f"scalar{bins}", COL["scalar"], "-"), (f"hist{bins}", COL[bins], DASH), (f"ew{bins}", COL[f"ew{bins}"], "-")]
    fig, axs = plt.subplots(1, 3, figsize=(3.35, 2.0))
    fig.subplots_adjust(left=0.095, right=0.995, top=0.75, bottom=0.085, wspace=0.40)
    for ax, n in zip(axs, (100, 1000, 10000)):
        top = [at("exact", n)]
        ax.bar(0, top[0] / 1e3, 0.74, fc=COL["exact"], ec=INK, lw=0.8)
        print(f"{LABEL} {bins} bins n={n}: exact {top[0]:.0f}", end="")
        for x, (arm, c, ls) in enumerate(arms, 1):
            total, look, a = at(arm, n), at(arm + "_lookup", n), setup(arm)
            other = total - a - look
            assert other > 0, (arm, n, total, a, look)
            y = 0
            for part, v in (("setup", a), ("other", other), ("lookup", look)):
                ax.bar(x, v / 1e3, 0.74, bottom=y / 1e3, color=tint(c, part))
                y += v
                if part != "lookup":
                    ax.plot([x - 0.37, x + 0.37], [y / 1e3] * 2, color="white", lw=0.7, solid_capstyle="butt")
            ax.bar(x, total / 1e3, 0.74, fc="none", ec=INK, lw=0.8, ls=ls, zorder=4)
            top.append(total)
            print(f" | {arm} {a:.0f} + {other:.0f} + lookup {look:.0f} = {total:.0f}", end="")
        print()
        ax.set_ylim(0, 1.06 * max(top) / 1e3)
        ax.set_xlim(-0.55, 3.55)
        ax.set_xticks([])
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
        ax.tick_params(pad=2)
        ax.set_title(f"{n:,} rows", loc="left", fontsize=7, color=INK, pad=3)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Time per split search (µs)", labelpad=2)
    fig.supxlabel(f"{LABEL}, {bins} bins", fontsize=7, color=INK, y=0.0, va="bottom")
    box = lambda c, ls="-", ec=INK: plt.Rectangle((0, 0), 1, 1, fc=c, ec=ec, lw=0.8, ls=ls)
    fig.legend([box(COL["exact"]), box(COL["scalar"]), box(COL[bins], (0, (2.5, 1.2))), box(COL[f"ew{bins}"])],
               ["Exact", "Scalar Random", "Vec. Random", "Equal Width"], ncol=4, bbox_to_anchor=(0.53, 0.935), handlelength=1.4, **LEG)
    fig.legend([tuple(box(tint(c, k), ec="none") for _, c, _ in arms) for k in ("setup", "other", "lookup")],
               ["Histogram Setup", "Other Kernel Time", "Lookup"], ncol=3, bbox_to_anchor=(0.53, 0.86),
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)}, handlelength=2.4, **LEG)
    path = f"{OUT}/split_search_time_exact_vs_vec_random_vs_equal_width_youtube8m_{bins}bins.pdf"
    fig.savefig(path, facecolor="white")
    print(path)
    plt.close(fig)
