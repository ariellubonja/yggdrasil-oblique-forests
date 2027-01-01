#!/usr/bin/env python3
"""Bar chart of the bin lookup timed alone: std::upper_bound, two-pass SIMD, Equal Width (Highway), 64 and 256 bins.
Bars = mean of the four streams (HIGGS and SUSY, SPO-RF and SPO-GBT), whiskers = min and max. Usage: make_lookup_chart.py [out dir]"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
DATA = os.path.join(REPO, "benchmarks/results/runtime/bin_lookup_microbench_upper_bound_vs_simd_vs_equal_width_higgs_susy_m7i")
OUT = sys.argv[1] if len(sys.argv) > 1 else DATA
STREAMS = ("HIGGS_rf", "SUSY_rf", "HIGGS_gbt", "SUSY_gbt")
# Colors and outlines of fig:split-search-setup-vs-kernel. Green = the paper's scalar Random Hist.
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
GREEN, DASH = "#34A853", (0, (4.5, 1.8))
ARMS = {64: (("upper_bound", GREEN, "-"), ("simd_avx2", "#9334E6", DASH), ("equal_width_hwy", "#AD1457", "-")),
        256: (("upper_bound", GREEN, "-"), ("simd_avx512", "#FBBC04", DASH), ("equal_width_hwy", "#F06BA8", "-"))}

plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "ytick.major.width": 0.6, "ytick.major.size": 2.5, "pdf.fonttype": 42})

ns = {}
for s in STREAMS:
    for r in csv.DictReader([l for l in open(f"{DATA}/{s}.lookup.tsv") if not l.startswith("#")], delimiter="\t"):
        if r["depth"] == "all":
            ns.setdefault((r["arm"], int(r["bins"])), []).append(float(r["ns_per_lookup"]))

fig, ax = plt.subplots(figsize=(3.35, 1.9))
for g, (bins, arms) in enumerate(ARMS.items()):
    for i, (arm, color, ls) in enumerate(arms):
        v = np.array(ns[arm, bins])
        assert len(v) == len(STREAMS)
        x, m = g * 3.7 + i, v.mean()
        ax.bar(x, m, 0.8, fc=color, ec=INK, lw=0.8, ls=ls, zorder=3)
        if arm == "upper_bound":  # the other ranges are under 0.4 ns, thinner than the outline
            ax.errorbar(x, m, [[m - v.min()], [v.max() - m]], color=INK, lw=0.8, capsize=2, capthick=0.8, zorder=4)
        ax.text(x, v.max() + 0.6, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK,
                bbox=dict(fc="white", ec="none", pad=0.8), zorder=2)
        print(f"{bins} bins {arm}: mean {m:.2f}, min {v.min():.2f}, max {v.max():.2f} ns")
ax.set_xticks([1, 4.7], ["64 bins", "256 bins"])
ax.tick_params(axis="x", length=0, pad=3)
ax.tick_params(axis="y", pad=2)
ax.set_ylim(0, 31)
ax.set_yticks([0, 10, 20, 30])
ax.grid(axis="y", color=GRID, lw=0.4)
ax.set_axisbelow(True)
ax.set_ylabel("Time per lookup (ns)", labelpad=2)
box = lambda c, ls="-": plt.Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=0.8, ls=ls)
short = (0, (2.5, 1.2))
fig.legend([box(GREEN), (box("#9334E6", short), box("#FBBC04", short)), (box("#AD1457"), box("#F06BA8"))],
           ["std::upper_bound", "Two-pass SIMD (ours)", "Equal Width"], ncol=3, loc="lower center", bbox_to_anchor=(0.52, 0.91),
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, handlelength=1.9, frameon=False, fontsize=6, handletextpad=0.5,
           columnspacing=1.1, borderaxespad=0)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/lookup_time_upper_bound_vs_simd_vs_equal_width.{ext}", bbox_inches="tight", pad_inches=0.02, facecolor="white", dpi=300)
print(f"{OUT}/lookup_time_upper_bound_vs_simd_vs_equal_width.png")
