#!/usr/bin/env python3
"""Look-at figure: EvaluateProjection (finder call only, x P projections) vs FindBestConditionOblique (whole oblique split
search per node), 48 threads.
Row 1: cost per node by node size. Row 2: histogram / Exact cost ratio with each level's break-even.
Usage: plot_evaluateprojection_vs_findbestconditionoblique.py <finder_microbench_m7i_spaa_rf_profile dir> [--threads 48]
       [--eval_only]  (EvaluateProjection alone, solid lines)"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_e2e import EVAL, NODE, bin_means, load_nodes, parity  # noqa: E402

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"exact": "#4a4a4a", "scalar": "#00b894", "hist64": "#257de0", "hist256": "#f47230"}
LBL = {"exact": "Exact HWY", "scalar": "Scalar, 64 bins", "hist64": "AVX2, 64 bins", "hist256": "AVX-512, 256 bins"}
DS = [("HIGGS", 6), ("SUSY", 5), ("Epsilon", 45), ("YouTube8M", 34)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mb")
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--eval_only", action="store_true", help="EvaluateProjection level only")
    a = p.parse_args()
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.8), gridspec_kw={"hspace": 0.42, "wspace": 0.24})
    for j, (key, P) in enumerate(DS):
        f = glob.glob(f"{a.mb}/s1_{key}/finder_microbench_nodes_*_tree.csv*")[0]
        EV = load_nodes(f, EVAL, a.threads, "real", "alternate")
        ND = None if a.eval_only else load_nodes(f, NODE, a.threads, "-", "alternate")
        ev_ls = "-" if a.eval_only else "--"
        SC = FS = None
        if a.eval_only:  # scalar binner run: its own Exact arm, bank up to 4M rows
            fs = glob.glob(f"{a.mb}/s1_{key}_scalar/finder_microbench_nodes_*_tree.csv*")
            SC = load_nodes(fs[0], EVAL, a.threads, "real", "alternate") if fs else None
            ff = glob.glob(f"{a.mb}/s1_{key}_scalar_fullsize/finder_microbench_nodes_*_tree.csv*")
            FS = load_nodes(ff[0], EVAL, a.threads, "real", "alternate") if (fs and ff) else None  # big-node bank
        xmax = (1.5e7 if FS is not None else 5e6) if SC is not None else 7e4
        ax = axs[0, j]
        for arm in ("exact", "hist64", "hist256"):
            na, ca = bin_means(*EV[arm], 8)
            if ND is not None:
                nb, cb = bin_means(*ND[arm], 8)
                ax.plot(nb, cb / 1e3, color=COL[arm], lw=2)
            ax.plot(na, P * ca / 1e3, color=COL[arm], lw=2 if a.eval_only else 1.6, ls=ev_ls)
        if SC is not None:
            ns, cs = bin_means(*SC["hist64"], 8)
            ax.plot(ns, P * cs / 1e3, color=COL["scalar"], lw=2)
            nx, cx = bin_means(*SC["exact"], 8)  # Exact past the vectorized bank, from the scalar run (same box type)
            ax.plot(nx[nx >= bin_means(*EV["exact"], 8)[0][-1]], P * cx[nx >= bin_means(*EV["exact"], 8)[0][-1]] / 1e3,
                    color=COL["exact"], lw=2)
        if FS is not None:
            for arm, colr in (("exact", COL["exact"]), ("hist64", COL["scalar"])):
                nf, cf = FS[arm]
                o = np.argsort(nf)
                ax.plot(nf[o], P * cf[o] / 1e3, color=colr, lw=1.2, ls=":", marker="o", ms=2.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(8, xmax)
        ax.set_title(f"{'YouTube-8M' if key == 'YouTube8M' else key} (P = {P})", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Node size (rows)")
        ax.grid(axis="y", color=GRID, lw=0.6, which="major")
        if j == 0:
            ax.set_ylabel("EvaluateProjection time per node\n(P calls, us, log)" if a.eval_only else "Time per node (us, log)")

        ax = axs[1, j]
        ax.axhline(1, color=MUTED, lw=0.8, ls=":")
        levels = (("eval", EV, ev_ls),) if a.eval_only else (("eval", EV, "--"), ("node", ND, "-"))
        for lvl, src, ls in levels:
            ne, ce = bin_means(*src["exact"], 8)
            for arm in ("hist64", "hist256"):
                nh, ch = bin_means(*src[arm], 8)
                ax.plot(nh, ch / np.interp(np.log(nh), np.log(ne), ce), color=COL[arm], lw=1.8 if lvl == "node" else 1.6,
                        ls=ls)
                x = parity(ne, ce, nh, ch)
                solid = lvl == "node" or a.eval_only
                ax.plot(x, 1, "o" if solid else "s", color=COL[arm], ms=6, mfc=COL[arm] if solid else "white",
                        mec=COL[arm], mew=1.3, zorder=5)
                if a.eval_only:
                    dx, ha = (-6, "right") if arm == "hist64" else (6, "left")
                    ax.annotate(f"{x:.0f}", (x, 1), xytext=(dx, -15), textcoords="offset points", ha=ha, fontsize=8,
                                color=INK, fontweight="bold")
                else:
                    ax.annotate(f"{x:.0f}", (x, 1), xytext=(0, 9 if lvl == "node" else -16), textcoords="offset points",
                                ha="center", fontsize=7.5, color=INK, fontweight="bold" if lvl == "node" else "normal")
        if SC is not None:
            ne, ce = bin_means(*SC["exact"], 8)
            nh, ch = bin_means(*SC["hist64"], 8)
            r = ch / np.interp(np.log(nh), np.log(ne), ce)
            ax.plot(nh, r, color=COL["scalar"], lw=2)
            msg = "scalar, full bank: no break-even\nup to 4M rows"
            if FS is not None:  # per node, no binning: the big-node bank has 10-21 nodes
                nf_e, cf_e = FS["exact"]
                nf_h, cf_h = FS["hist64"]
                o = np.argsort(nf_h)
                rf = (cf_h / np.interp(nf_h, np.sort(nf_e), cf_e[np.argsort(nf_e)]))[o]
                ax.plot(nf_h[o], rf, color=COL["scalar"], lw=1.2, ls=":", marker="o", ms=2.5)
                xf = parity(*bin_means(nf_e, cf_e, 1048576), *bin_means(nf_h, cf_h, 1048576))
                if not np.isnan(xf):
                    ax.plot(xf, 1, "D", color=COL["scalar"], ms=6, mec="white", mew=0.8, zorder=6)
                    ax.annotate(f"{xf / 1e6:.2f}M", (xf, 1), xytext=(0, -15), textcoords="offset points", ha="center",
                                fontsize=8, color=INK, fontweight="bold")
                    msg += "\nbig-node bank (dotted): crosses"
            if np.isnan(parity(ne, ce, nh, ch)):
                ax.text(0.97, 0.93, msg, transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK,
                        fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlim(8, xmax)
        ax.set_ylim(0, 3)
        ax.set_xlabel("Node size (rows)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        if j == 0:
            ax.set_ylabel("Histogram / Exact cost\n(below 1 = histogram cheaper)")
    h = [plt.Line2D([], [], color=COL[k], lw=2, label=LBL[k]) for k in COL if a.eval_only or k != "scalar"]
    if a.eval_only:
        h.append(plt.Line2D([], [], color=INK, marker="o", lw=0, ms=6, label="break-even (rows)"))
        h.append(plt.Line2D([], [], color=COL["scalar"], lw=1.2, ls=":", marker="o", ms=3,
                            label="scalar, big-node bank (nodes >= 1M rows, per node)"))
        h.append(plt.Line2D([], [], color=COL["scalar"], marker="D", lw=0, ms=6, label="scalar break-even, big-node bank"))
    else:
        h += [plt.Line2D([], [], color=INK, lw=2, label="FindBestConditionOblique: whole split search per node"),
              plt.Line2D([], [], color=INK, lw=1.6, ls="--", label="EvaluateProjection: finder calls only (P x per call)")]
    fig.legend(handles=h, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=8.5)
    name = "evaluateprojection" if a.eval_only else "evaluateprojection_vs_findbestconditionoblique"
    out = os.path.join(a.mb, "breakeven_charts", f"{name}_t{a.threads}.png")
    fig.savefig(out[:-4] + ".pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
