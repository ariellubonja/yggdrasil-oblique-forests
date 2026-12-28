#!/usr/bin/env python3
"""Paper figure (one column wide): measured training speedup over Exact vs the dynamic switch threshold, all datasets in
one chart. Color = split finder, marker shape = dataset. Filled marker = measured breakeven (best tau of the e2e sweep),
hollow = breakeven predicted by the microbenchmark, drawn on the measured curve. No hollow scalar marker on Epsilon and
YouTube-8M: no breakeven found. Shaded: the thresholds of the paper's experiments (tau = 250 and 1000).
Usage: make_paper_figure_breakeven_single_chart.py <dynamic_histogram_breakeven dir> <out.pdf|png>"""
import argparse
import glob

from make_paper_figure_predicted_vs_measured_speedup import (ARMS, BIG, COL, DS, EVAL, GRID, INK, LBL, MUTED, bin_means,
                                                             load_e2e, load_nodes, load_refs, np, parity, plt)

MARK = {"HIGGS": ("o", 4.4), "SUSY": ("s", 4.0), "Epsilon": ("D", 3.8), "YouTube8M": ("^", 5.0)}
USED_TAU = {"avx2": (250, "AVX2"), "avx512": (1000, "AVX512")}


def breakeven(mb, cell_dir, arm, lo):
    c = load_nodes(glob.glob(f"{mb}/{cell_dir}/finder_microbench_nodes_*_tree.csv*")[0], EVAL, 48, "real", "alternate")
    return parity(*bin_means(*c["exact"], lo), *bin_means(*c[arm], lo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    a = ap.parse_args()
    mb, refs = f"{a.base}/finder_microbench_m7i_spaa_rf_profile", load_refs()
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    ax.axhline(1, color=COL["exact"], lw=1.2, zorder=1.9)
    ends = {}
    for key, sw, _, rk in DS:
        m, ms = MARK[key]
        for k, arm, src, isa, _ in ARMS:
            e2e = load_e2e(f"{a.base}/dynamic_threshold_sweep_natural_{sw}_{isa}.csv")
            taus = sorted(e2e)
            y = np.array([(e2e[1000000] if k == "scalar" else refs[rk]) / e2e[t] for t in taus])
            be = breakeven(mb, f"s1_{key}{src if k == 'scalar' else '_fullrange'}", arm, 8)
            if k == "scalar" and glob.glob(f"{mb}/s1_{key}_scalar_fullsize"):  # its breakeven needs the big-node bank
                be = breakeven(mb, f"s1_{key}_scalar_fullsize", arm, BIG)
            j = int(y.argmax())
            ax.plot(taus, y, color=COL[k], lw=0.9)
            if not np.isnan(be):
                ax.plot(be, np.interp(np.log(be), np.log(taus), y), m, ms=ms, mfc="white", mec=COL[k], mew=0.9, zorder=5)
            ax.plot(taus[j], y[j], m, ms=ms + 0.4, mfc=COL[k], mec="white", mew=0.5, zorder=6)
            if k != "scalar":
                ends.setdefault(key, []).append(y[-1])
            print(f"{key} {k}: measured {taus[j]} predicted {be:.0f}")
    for key, ys in ends.items():  # the AVX2 and AVX-512 curves end together: one name per pair
        ax.plot(1.55e4, np.mean(ys), MARK[key][0], ms=MARK[key][1], color=INK)
        ax.text(2.2e4, np.mean(ys), "YouTube-8M" if key == "YouTube8M" else key, va="center", fontsize=6, color=INK)
    for k, (t, isa) in USED_TAU.items():
        ax.axvspan(t / 1.13, t * 1.13, color=COL[k], alpha=0.25, lw=0, zorder=0.5)
        ax.text(t * 1.2, 1.04, rf"$\tau_{{\mathrm{{{isa}}}}}$", ha="left", va="bottom", fontsize=6, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(85, 3.2e6)
    ax.set_ylim(0.75, 1.36)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(pad=2)
    ax.set_xlabel("Dynamic Switch Threshold", labelpad=2)
    ax.set_ylabel("Speedup over Exact", labelpad=2)
    line = lambda **kw: plt.Line2D([], [], lw=0, **kw)
    h = [line(color=COL[k], marker="s", ms=4.5, label=LBL[k]) for k in ("exact", "scalar", "avx2", "avx512")]
    h += [line(color=INK, marker="D", ms=4.0, label="measured breakeven"),
          line(color=INK, marker="D", ms=3.8, mfc="white", mew=0.9, label="predicted breakeven")]
    fig.legend(handles=h, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.9), frameon=False, fontsize=6,
               handlelength=0.9, handletextpad=0.5, columnspacing=1.0, labelspacing=0.35, borderaxespad=0)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.02, facecolor="white", dpi=300)
    print(a.out)


if __name__ == "__main__":
    main()
