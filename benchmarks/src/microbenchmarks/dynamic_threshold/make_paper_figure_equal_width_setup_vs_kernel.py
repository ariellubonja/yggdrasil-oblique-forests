#!/usr/bin/env python3
"""fig:split-search-setup-vs-kernel: time of one split search at 100, 1,000 and 10,000 rows, Exact vs Vec. Random vs Equal Width.
One PDF per bin count (64, 256), placed side by side in the paper. Usage: make_paper_figure_equal_width_setup_vs_kernel.py [out dir]"""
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
                    "finder_microbench_m7i_equal_width_vs_vec_random_vs_exact_one_split_loop_build")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "paper/vectorized_adaptive_spaa27/figures/results")
# Ink and arm colors of make_paper_figure_predicted_vs_measured_speedup.py. Equal Width: pink, darker for 64 bins.
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"exact": "#4285F4", 64: "#9334E6", 256: "#FBBC04", "ew64": "#AD1457", "ew256": "#F06BA8"}
DATASET, LABEL = "youtube8m_video_train", "YouTube-8M"
DASH = (0, (4.5, 1.8))  # Vec. Random is dashed, Exact and Equal Width solid

plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
LEG = dict(frameon=False, fontsize=6, handletextpad=0.5, columnspacing=1.2, labelspacing=0.35, borderaxespad=0)


def load():
    """arm -> (n, ns_per_call) from the bins CSVs and arm -> (a, b) from the fit CSV, 1 thread, one dataset."""
    pts, fit = collections.defaultdict(list), {}
    for f in glob.glob(f"{DATA}/**/finder_microbench_bins_*.csv", recursive=True):
        for r in csv.DictReader(open(f)):
            if r["threads"] == "1" and r["dataset"] == DATASET:
                pts[r["arm"]].append((float(r["n_mean"]), float(r["ns_per_call"])))
    for r in csv.DictReader(open(f"{DATA}/fit_setup_and_per_value.csv")):
        if r["threads"] == "1" and r["dataset"] == DATASET:
            fit[r["arm"]] = float(r["setup_ns_per_histogram"]), float(r["ns_per_value"])
    return {k: tuple(map(np.array, zip(*sorted(v)))) for k, v in pts.items()}, fit


def figure(pts, fit, bins):
    """Histogram bars = fit a + b * n. Exact = measured bin means, interpolated log-log (its cost is not linear in n)."""
    (ah, bh), (ae, be), (ne, ye) = fit[f"hist{bins}"], fit[f"ew{bins}"], pts["exact"]
    ch, ce = COL[bins], COL[f"ew{bins}"]
    tint = lambda c: tuple(1 - 0.38 * (1 - v) for v in matplotlib.colors.to_rgb(c))
    # Fixed canvas, no tight bbox: both PDFs get the same size, so they line up side by side.
    fig, axs = plt.subplots(1, 3, figsize=(3.35, 2.0))
    fig.subplots_adjust(left=0.135, right=0.995, top=0.75, bottom=0.085, wspace=0.38)
    for ax, n in zip(axs, (100, 1000, 10000)):
        exact = np.exp(np.interp(np.log(n), np.log(ne), np.log(ye)))
        ax.bar(0, exact / 1e3, 0.66, fc=COL["exact"], ec=INK, lw=0.8)
        for x, (a, b, c, ls) in enumerate(((ah, bh, ch, DASH), (ae, be, ce, "-")), 1):
            ax.bar(x, (a + b * n) / 1e3, 0.66, fc="none", ec=INK, lw=0.8, ls=ls, zorder=4)
            ax.bar(x, a / 1e3, 0.66, color=tint(c))
            ax.bar(x, b * n / 1e3, 0.66, bottom=a / 1e3, color=c)
            ax.plot([x - 0.33, x + 0.33], [a / 1e3] * 2, color="white", lw=0.8, solid_capstyle="butt")
        print(f"{bins} bins, n = {n}: Exact {exact:.0f} ns (measured), Vec. Random {ah:.0f} + {bh * n:.0f} = {ah + bh * n:.0f} ns, "
              f"Equal Width {ae:.0f} + {be * n:.0f} = {ae + be * n:.0f} ns (fit)")
        ax.set_ylim(0, 1.06 * max(exact, ah + bh * n) / 1e3)
        ax.set_xlim(-0.5, 2.5)
        ax.set_xticks([])
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 5, 10]))
        ax.tick_params(pad=2)
        ax.set_title(f"{n:,} rows", loc="left", fontsize=7, color=INK, pad=3)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Time per split search (µs)", labelpad=2)
    fig.supxlabel(f"{LABEL}, {bins} bins", fontsize=7, color=INK, y=0.0, va="bottom")
    box = lambda c, ls="-", ec=INK: plt.Rectangle((0, 0), 1, 1, fc=c, ec=ec, lw=0.8, ls=ls)
    fig.legend([box(COL["exact"]), box(ch, (0, (2.5, 1.2))), box(ce)], ["Exact", "Vec. Random Hist.", "Equal Width Hist."], ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, 0.935), handlelength=1.5, **LEG)
    fig.legend([tuple(box(tint(c), ec="none") for c in (ch, ce)), tuple(box(c, ec="none") for c in (ch, ce))],
               ["Histogram Setup", "Kernel Time"], ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.86),
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)}, handlelength=2.4, **LEG)
    path = f"{OUT}/split_search_time_exact_vs_vec_random_vs_equal_width_youtube8m_{bins}bins.pdf"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    P, F = load()
    for b in (64, 256):
        figure(P, F, b)
