#!/usr/bin/env python3
"""Paper figure (two-column wide): training speedup over Exact vs the dynamic switch threshold, measured end-to-end
(solid) and predicted from the microbenchmark's EvaluateProjection costs (dashed), one panel per dataset. Same model
as plot_predicted_vs_measured_speedup.py, drawn at print size. --bank picks the vectorized node bank behind the dashed
curves: 65536 (s1_<key>, flat per-row cost above the bank) or fullrange (s1_<key>_fullrange, bank up to the root).
Usage: make_paper_figure_predicted_vs_measured_speedup.py <dynamic_histogram_breakeven dir> <out.pdf> [--bank 65536]"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "utils"))
from make_breakeven_figure import load_refs  # noqa: E402
from predict_e2e import EVAL, Curve, bin_means, load_e2e, load_nodes, node_hist, parity  # noqa: E402

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# Exact and Scalar as in e2e_normalized_grid.tex. AVX-512 yellow and AVX2 purple are the user's choice (2026-12-22).
COL = {"exact": "#4285F4", "scalar": "#34A853", "avx2": "#9334E6", "avx512": "#FBBC04"}
LBL = {"exact": "Exact", "scalar": "Scalar, 64 bins", "avx2": "AVX2, 64 bins", "avx512": "AVX-512, 256 bins"}
DS = [("HIGGS", "higgs", 6, "HIGGS_with_header"), ("SUSY", "susy", 5, "SUSY_with_header"),
      ("Epsilon", "epsilon", 45, "epsilon_normalized_train"), ("YouTube8M", "youtube8m", 34, "youtube8m_video_train")]
ARMS = [("scalar", "hist64", "_scalar", "scalar_64", 64), ("avx2", "hist64", "", "avx2_64", 64),
        ("avx512", "hist256", "", "avx512_256", 256)]  # avx512 after avx2 (arrow stacking)
BIG = 1048576


def fmt(t):
    return f"{t / 1e6:.3g}M" if t >= 999500 else (f"{t / 1e3:.0f}k" if t >= 10000 else f"{t:.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--bank", default="65536", choices=["65536", "fullrange"])
    a = ap.parse_args()
    mb = f"{a.base}/finder_microbench_m7i_spaa_rf_profile"
    vec = "_fullrange" if a.bank == "fullrange" else ""
    cell = lambda d: load_nodes(glob.glob(f"{mb}/{d}/finder_microbench_nodes_*_tree.csv*")[0], EVAL, 48, "real", "alternate")
    refs = load_refs()
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "xtick.minor.size": 1.5, "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.05), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (key, sw, P, rk) in zip(axs, DS):
        ax.axhline(1, color=COL["exact"], lw=1.3, zorder=1.9)
        ylast = 0.0
        for k, arm, src, isa, bins in ARMS:
            c = cell(f"s1_{key}{src if k == 'scalar' else vec}")
            ce, ch = Curve(*bin_means(*c["exact"], 8)), Curve(*bin_means(*c[arm], 8))
            n, cnt, _ = node_hist(f"{mb}/nodes/node_hist_{key}_{bins}_thr{400 if bins == 64 else 1000}.csv")
            e2e = load_e2e(f"{a.base}/dynamic_threshold_sweep_natural_{sw}_{isa}.csv")
            tex = e2e[1000000] if k == "scalar" else refs[rk]
            taus = sorted(e2e)
            sv = lambda t: 240 / 48 * 1e-9 * P * float(((ce(n) - ch(n)) * cnt)[n >= t].sum())
            # Scalar's reference is its tau = 1M run (nodes above 1M rows use the histogram there too).
            sv_ref = sv(taus[-1]) if k == "scalar" else 0.0
            predf = lambda t: tex / (tex - (sv(t) - sv_ref))
            meas = [tex / e2e[t] for t in taus]
            be = parity(*bin_means(*c["exact"], 8), *bin_means(*c[arm], 8))
            be_big = float("nan")  # scalar break-even on the big-node bank (HIGGS, SUSY)
            if k == "scalar" and glob.glob(f"{mb}/s1_{key}_scalar_fullsize"):
                F = cell(f"s1_{key}_scalar_fullsize")
                be_big = parity(*bin_means(*F["exact"], BIG), *bin_means(*F["hist64"], BIG))
            grid = np.unique(np.concatenate([np.geomspace(taus[0], taus[-1], 400), [be] if not np.isnan(be) else []]))
            ax.plot(taus, meas, color=COL[k], lw=1.3)
            ax.plot(grid, [predf(t) for t in grid], color=COL[k], lw=1.1, ls=(0, (3.5, 2)))
            im = max(range(len(taus)), key=meas.__getitem__)
            tm, ym = taus[im], meas[im]
            tp = be if not np.isnan(be) else float(taus[-1])
            yp = predf(tp)
            ax.plot(tm, ym, "o", color=COL[k], ms=4.2, mec="white", mew=0.6, zorder=5)
            if np.isnan(be) and not np.isnan(be_big):
                tp, yp = be_big, predf(min(be_big, taus[-1]))
            open_marker = np.isnan(be) and np.isnan(be_big)  # no break-even measured: open marker at the range end
            ax.plot(tp, yp, "D", color=COL[k], ms=3.8, mfc="white" if open_marker else COL[k],
                    mec=COL[k] if open_marker else "white", mew=1.0 if open_marker else 0.5, zorder=5)
            y = max(ym, yp) + 0.035
            if k == "avx512":  # AVX2 sits just above in most panels: keep the two arrows apart
                y = max(y, ylast + 0.075)
            ylast = y
            ax.annotate("", xy=(tm, y), xytext=(tp, y),
                        arrowprops=dict(arrowstyle="-|>", color=COL[k], lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=6))
            for t, yy in ((tp, yp), (tm, ym)):
                ax.plot([t, t], [yy, y], color=COL[k], lw=0.5, ls=":", alpha=0.8)
            lab = fmt(tp) if not open_marker else "none"
            ax.text(min(tp, tm) if k != "scalar" else max(tp, tm) * 1.15, y + 0.012, f"{lab} \u2192 {fmt(tm)}",
                    va="bottom", ha="left" if k != "scalar" else "right", fontsize=6, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(90, 3e6)
        ax.set_ylim(0.7, 1.52)
        ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
        ax.set_title("YouTube-8M" if key == "YouTube8M" else key, loc="left", fontsize=7.5, color=INK, pad=3)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(pad=2)
    axs[0].set_ylabel("Speedup over Exact", labelpad=2)
    fig.supxlabel("Dynamic Switch Threshold", fontsize=7, color=INK, y=-0.045)  # one label: four would collide
    line = lambda **kw: plt.Line2D([], [], **kw)
    # Filled in columns: methods as squares (color only), then line style, then markers.
    h = [line(color=COL[k], marker="s", lw=0, ms=5, label=LBL[k]) for k in ("exact", "scalar", "avx2", "avx512")]
    h += [line(color=INK, lw=1.3, label="measured end-to-end"),
          line(color=INK, lw=1.1, ls=(0, (3.5, 2)), label="predicted"),
          line(color=INK, marker="o", lw=0, ms=4.2, label=r"measured best $\tau$"),
          line(color=INK, marker="D", lw=0, ms=3.8, label=r"predicted best $\tau$"),
          line(color=INK, marker="D", lw=0, ms=3.8, mfc="white", mew=1.0, label="no breakeven")]
    # Two legends: squares need a short handle, line styles a long one.
    kw = dict(frameon=False, fontsize=6.5, columnspacing=1.2, labelspacing=0.35, borderaxespad=0, handletextpad=0.5)
    fig.legend(handles=h[:4], ncol=2, loc="lower left", bbox_to_anchor=(0.1, 0.97), handlelength=0.9, **kw)
    fig.legend(handles=h[4:], ncol=3, loc="lower right", bbox_to_anchor=(0.905, 0.97), handlelength=2.0, **kw)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    print(a.out)


if __name__ == "__main__":
    main()
