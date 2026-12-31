#!/usr/bin/env python3
"""Internal figure, drawn like make_paper_figure_breakeven_single_chart.py (fig:threshold-sensitivity) and placed beside it:
measured training speedup over Exact vs the dynamic switch threshold at maximum depth 16, 20 and 24, one panel per depth.
The predicted breakeven is the paper figure's (the microbenchmark times single nodes, so it has no depth). No scalar arm was run.
Usage: make_internal_figure_breakeven_by_depth.py <dynamic_histogram_breakeven dir> <out.pdf|png>"""
import sys

from make_paper_figure_breakeven_single_chart import MARK, USED_TAU, breakeven
from make_paper_figure_predicted_vs_measured_speedup import ARMS, COL, DS, GRID, INK, LBL, MUTED, load_e2e, np, plt

DEPTHS = (16, 20, 24)


def exact_s(path):
    return next(float(l.split(",")[4]) for l in open(path) if l.startswith('"'))


def main():
    base, out = sys.argv[1:3]
    mb, d_dir = f"{base}/finder_microbench_m7i_spaa_rf_profile", f"{base}/spo_rf_depth_16_20_24"
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(3.35, 2.35), sharey=True, gridspec_kw={"wspace": 0.1})
    arms = [a for a in ARMS if a[0] != "scalar"]
    pred = {(key, k): breakeven(mb, f"s1_{key}_fullrange", arm, 8) for key, *_ in DS for k, arm, *_ in arms}
    for ax, depth in zip(axes, DEPTHS):
        ax.axhline(1, color=COL["exact"], lw=1.2, zorder=1.9)
        for key, sw, *_ in DS:
            m, ms = MARK[key]
            ref = exact_s(f"{d_dir}/dynamic_threshold_sweep_natural_{sw}_exact_depth{depth}.csv")
            for k, _, _, isa, _ in arms:
                e2e = load_e2e(f"{d_dir}/dynamic_threshold_sweep_natural_{sw}_{isa}_depth{depth}.csv")
                taus = sorted(t for t in e2e if t >= 100)  # tau = 1 is outside the paper figure's grid
                assert len(taus) == 26, (key, k, depth)
                y = np.array([ref / e2e[t] for t in taus])
                j, be = int(y.argmax()), pred[key, k]
                ax.plot(taus, y, color=COL[k], lw=0.9)
                ax.plot(be, np.interp(np.log(be), np.log(taus), y), m, ms=ms, mfc="white", mec=COL[k], mew=0.9, zorder=5)
                ax.plot(taus[j], y[j], m, ms=ms + 0.4, mfc=COL[k], mec="white", mew=0.5, zorder=6)
                print(f"depth {depth} {key} {k}: best {y[j]:.2f}x at {taus[j]}, predicted {be:.0f}")
        for k, (t, isa) in USED_TAU.items():
            ax.axvspan(t / 1.13, t * 1.13, color=COL[k], alpha=0.25, lw=0, zorder=0.5)
            ax.text(t * 1.2, 1.015, rf"$\tau_{{\mathrm{{{isa}}}}}$", ha="left", va="bottom", fontsize=6, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(80, 1.25e4)
        ax.set_ylim(0.95, 1.53)
        ax.set_title(f"Depth {depth}", fontsize=7, color=INK, pad=2)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(pad=2)
    for ax in axes[:2]:  # 10^4 would touch the next panel's 10^2
        ax.set_xticks([100, 1000, 10000], ["$10^2$", "$10^3$", ""])
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("Dynamic Switch Threshold", labelpad=2)
    axes[0].set_ylabel("Speedup over Exact", labelpad=2)
    line = lambda **kw: plt.Line2D([], [], lw=0, **kw)
    leg = dict(loc="lower center", frameon=False, fontsize=6, handlelength=0.9, handletextpad=0.5, labelspacing=0.35, borderaxespad=0)
    h = [line(color=COL[k], marker="s", ms=4.5, label=LBL[k]) for k in ("exact", "avx2", "avx512")]
    h += [line(color=INK, marker="D", ms=4.0, label="measured breakeven"),
          line(color=INK, marker="D", ms=3.8, mfc="white", mew=0.9, label="predicted breakeven")]
    names = [line(color=INK, marker=MARK[k][0], ms=MARK[k][1], label=n)
             for k, n in (("YouTube8M", "YouTube-8M"), ("SUSY", "SUSY"), ("HIGGS", "HIGGS"), ("Epsilon", "Epsilon"))]
    fig.add_artist(fig.legend(handles=h, ncol=3, bbox_to_anchor=(0.5, 1.005), columnspacing=1.0, **leg))
    fig.legend(handles=names, ncol=4, bbox_to_anchor=(0.5, 0.94), columnspacing=1.4, **leg)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, facecolor="white", dpi=300)


if __name__ == "__main__":
    main()
