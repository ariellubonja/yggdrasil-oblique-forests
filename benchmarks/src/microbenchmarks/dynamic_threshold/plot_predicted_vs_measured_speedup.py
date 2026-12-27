#!/usr/bin/env python3
"""Look-at figure: microbenchmark and e2e on the same axes. y = training speedup over Exact HWY, x = switch threshold tau.
Solid = measured e2e. Dashed = predicted from EvaluateProjection costs only (48 threads):
  T_pred(tau) = T_exact - (trees/threads) * P * sum over nodes with n >= tau of N(n) * (c_exact(n) - c_hist(n)),
N(n) = nodes per tree by size (S2 dumps, tau 400 / 1000 trees). The dashed curve is evaluated on a fine tau grid, and its
peak is the microbenchmark break-even itself (diamond). Scalar's reference is its tau = 1M run, so its savings are taken
relative to that tau (nodes above 1M rows use the histogram there too). The only e2e input is T_exact (one number per curve):
September all-Exact runs for the vectorized curves, the scalar sweep's own tau = 1M point for scalar.
Vectorized costs come from the node bank that reaches the root (s1_<key>_fullrange, run_fullrange_bank.sh).
Usage: plot_predicted_vs_measured_speedup.py <dynamic_histogram_breakeven dir>"""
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
COL = {"scalar": "#00b894", "avx2": "#257de0", "avx512": "#f47230"}
LBL = {"scalar": "Scalar, 64 bins", "avx2": "AVX2, 64 bins", "avx512": "AVX-512, 256 bins"}
DS = [("HIGGS", "higgs", 6, "HIGGS_with_header"), ("SUSY", "susy", 5, "SUSY_with_header"),
      ("Epsilon", "epsilon", 45, "epsilon_normalized_train"), ("YouTube8M", "youtube8m", 34, "youtube8m_video_train")]
ARMS = [("scalar", "hist64", "_scalar", "scalar_64", 64), ("avx2", "hist64", "_fullrange", "avx2_64", 64),
        ("avx512", "hist256", "_fullrange", "avx512_256", 256)]  # avx512 after avx2 (arrow stacking)


def main():
    base = sys.argv[1]
    mb = f"{base}/finder_microbench_m7i_spaa_rf_profile"
    refs = load_refs()
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.0), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, (key, sw, P, rk) in zip(axs, DS):
        ax.axhline(1, color=INK, lw=1, ls=":")
        ylast = 0.0
        for k, arm, src, isa, bins in ARMS:
            c = load_nodes(glob.glob(f"{mb}/s1_{key}{src}/finder_microbench_nodes_*_tree.csv*")[0], EVAL, 48, "real",
                           "alternate")
            ce, ch = Curve(*bin_means(*c["exact"], 8)), Curve(*bin_means(*c[arm], 8))
            n, cnt, _ = node_hist(f"{mb}/nodes/node_hist_{key}_{bins}_thr{400 if bins == 64 else 1000}.csv")
            e2e = load_e2e(f"{base}/dynamic_threshold_sweep_natural_{sw}_{isa}.csv")
            tex = e2e[1000000] if k == "scalar" else refs[rk]
            taus = sorted(e2e)
            sv = lambda t: 240 / 48 * 1e-9 * P * float(((ce(n) - ch(n)) * cnt)[n >= t].sum())
            # Reference = the tau at which T_exact was measured: pure Exact (vectorized) or the scalar sweep's tau = 1M point,
            # where nodes above 1M rows still use the histogram. Savings count only nodes between tau and that reference.
            sv_ref = sv(taus[-1]) if k == "scalar" else 0.0
            predf = lambda t: tex / (tex - (sv(t) - sv_ref))
            meas = [tex / e2e[t] for t in taus]
            # Predicted best tau = the measured microbenchmark break-even (fixed shape: every node above it gains).
            # No break-even (scalar): best is the top of the range, i.e. Exact on every node.
            be = parity(*bin_means(*c["exact"], 8), *bin_means(*c[arm], 8))
            be_big = float("nan")  # scalar break-even measured on the big-node bank (HIGGS, SUSY only)
            ff = glob.glob(f"{mb}/s1_{key}_scalar_fullsize/finder_microbench_nodes_*_tree.csv*") if k == "scalar" else []
            if ff:
                F = load_nodes(ff[0], EVAL, 48, "real", "alternate")
                be_big = parity(*bin_means(*F["exact"], 1048576), *bin_means(*F["hist64"], 1048576))
            grid = np.unique(np.concatenate([np.geomspace(taus[0], taus[-1], 400), [be] if not np.isnan(be) else []]))
            pg = np.array([predf(t) for t in grid])
            tp = be if not np.isnan(be) else float(taus[-1])
            if not np.isnan(be) and abs(np.log(grid[pg.argmax()] / be)) > 0.15:
                print(f"warning {key} {k}: predicted argmax {grid[pg.argmax()]:.0f} vs break-even {be:.0f}")
            ax.plot(taus, meas, color=COL[k], lw=2)
            ax.plot(grid, pg, color=COL[k], lw=1.8, ls="--")
            im = max(range(len(taus)), key=meas.__getitem__)
            tm, ym, yp = taus[im], meas[im], predf(tp)
            ax.plot(tm, ym, "o", color=COL[k], ms=6.5, mec="white", mew=1, zorder=5)
            if np.isnan(be) and not np.isnan(be_big):  # break-even only on the big-node bank: filled, at that size
                tp, yp = be_big, predf(min(be_big, taus[-1]))
                ax.plot(tp, yp, "D", color=COL[k], ms=6, mec="white", mew=0.8, zorder=5)
            elif np.isnan(be):  # no break-even measured up to 4M rows: open marker at the end of the range
                ax.plot(tp, yp, "D", color=COL[k], ms=6, mfc="white", mec=COL[k], mew=1.5, zorder=5)
            else:
                ax.plot(tp, yp, "D", color=COL[k], ms=6, mec="white", mew=0.8, zorder=5)
            # Threshold delta: arrow just above the two best-tau dots, predicted -> measured.
            y = max(ym, yp) + 0.03
            if k == "avx512":  # AVX2 sits just above in most panels: keep the two arrows and labels apart
                y = max(y, ylast + 0.05)
            ylast = y
            ax.annotate("", xy=(tm, y), xytext=(tp, y),
                        arrowprops=dict(arrowstyle="-|>", color=COL[k], lw=1.6, shrinkA=0, shrinkB=0))
            for t, yy in ((tp, yp), (tm, ym)):
                ax.plot([t, t], [yy, y], color=COL[k], lw=0.7, ls=":", alpha=0.8)
            fmt = lambda t: f"{t / 1e6:.3g}M" if t >= 999500 else (f"{t / 1e3:.0f}k" if t >= 10000 else f"{t:.0f}")
            ax.text(min(tp, tm) if k != "scalar" else min(tp, tm) / 1.2, y + 0.008,
                    f"{fmt(tp) if not np.isnan(be) else (fmt(tp) + ' (big nodes)' if not np.isnan(be_big) else 'no break-even')} \u2192 {fmt(tm)}", va="bottom",
                    ha="left" if k != "scalar" else "right", fontsize=7.5, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(90, 3e6)
        ax.set_ylim(0.7, 1.5)
        ax.set_title("YouTube-8M" if key == "YouTube8M" else key, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Switch threshold tau (rows)")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axs[0].set_ylabel("Training speedup over Exact HWY\n(above 1 = histograms help)")
    h = [plt.Line2D([], [], color=COL[k], lw=2, label=LBL[k]) for k in ("scalar", "avx2", "avx512")]
    h += [plt.Line2D([], [], color=INK, lw=2, label="measured e2e"),
          plt.Line2D([], [], color=INK, lw=1.8, ls="--", label="predicted from microbenchmark"),
          plt.Line2D([], [], color=INK, marker="o", lw=0, ms=6, label="best tau, measured e2e"),
          plt.Line2D([], [], color=INK, marker="D", lw=0, ms=5.5, label="break-even, measured microbenchmark"),
          plt.Line2D([], [], color=INK, marker="D", lw=0, ms=5.5, mfc="white", mew=1.3,
                     label="no microbenchmark break-even up to 4M rows"),
          plt.Line2D([], [], color=INK, lw=1.6, marker=">", ms=5, label="shift: microbenchmark break-even \u2192 e2e best tau")]
    fig.legend(handles=h, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=8.5)
    out = f"{mb}/breakeven_charts/predicted_vs_measured_speedup.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    fig.savefig(out[:-4] + ".pdf", bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
