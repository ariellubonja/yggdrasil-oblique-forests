#!/usr/bin/env python3
"""Why the predicted speedup sits below the measured one: the vectorized node bank stops at --max_node_rows (65,536), and
predict_e2e.Curve holds the per-row cost flat above it. This recomputes the predicted finder saving at the break-even with
Exact costs measured on larger nodes: the scalar runs' Exact arm (same VQSort code, bank to 4M rows) and the big-node bank
(>= 1,048,576 rows, HIGGS and SUSY). The vectorized histogram stays flat-extrapolated (not measured above the bank).
Usage: check_big_node_extrapolation.py <dynamic_histogram_breakeven dir>"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "utils"))
from make_breakeven_figure import load_refs  # noqa: E402
from predict_e2e import EVAL, Curve, bin_means, load_e2e, load_nodes, node_hist, parity  # noqa: E402

DS = [("HIGGS", "higgs", 6, "HIGGS_with_header"), ("SUSY", "susy", 5, "SUSY_with_header"),
      ("Epsilon", "epsilon", 45, "epsilon_normalized_train"), ("YouTube8M", "youtube8m", 34, "youtube8m_video_train")]
BIG = 1048576


def splice(a, b, cut):
    """Bin means of `a` below `cut`, of `b` from `cut` up."""
    (na, ca), (nb, cb) = a, b
    return np.concatenate([na[na < cut], nb[nb >= cut]]), np.concatenate([ca[na < cut], cb[nb >= cut]])


def main():
    base = sys.argv[1]
    mb = f"{base}/finder_microbench_m7i_spaa_rf_profile"
    refs = load_refs()
    cell = lambda d: load_nodes(glob.glob(f"{mb}/{d}/finder_microbench_nodes_*_tree.csv*")[0], EVAL, 48, "real", "alternate")
    print("dataset,binner,bank_max_rows,row_visits_above_bank_pct,measured_saving_s,pred_flat_s,pred_flat_share_above_bank_pct,"
          "pred_exact_4m_bank_s,pred_exact_big_bank_s,speedup_measured,speedup_flat,speedup_exact_4m_bank,speedup_exact_big_bank")
    for key, sw, P, rk in DS:
        v, s = cell(f"s1_{key}"), cell(f"s1_{key}_scalar")
        ve, se = bin_means(*v["exact"], 8), bin_means(*s["exact"], 8)
        top = ve[0][-1]
        small = np.array([1000, 4000, 16000, 50000])  # same Exact code in both builds: costs must agree below the bank limit
        agree = Curve(*se)(small) / Curve(*ve)(small)
        print(f"# {key}: Exact, scalar build / vectorized build at 1k-50k rows = {agree.min():.2f}-{agree.max():.2f}", file=sys.stderr)
        e4m = splice(ve, se, top * 1.001)
        curves = [Curve(*ve), Curve(*e4m), None]
        if glob.glob(f"{mb}/s1_{key}_scalar_fullsize"):
            curves[2] = Curve(*splice(e4m, bin_means(*cell(f"s1_{key}_scalar_fullsize")["exact"], BIG), BIG))
        for arm, isa, bins in (("hist64", "avx2_64", 64), ("hist256", "avx512_256", 256)):
            vh = bin_means(*v[arm], 8)
            ch = Curve(*vh)
            n, cnt, _ = node_hist(f"{mb}/nodes/node_hist_{key}_{bins}_thr{400 if bins == 64 else 1000}.csv")
            e2e = load_e2e(f"{base}/dynamic_threshold_sweep_natural_{sw}_{isa}.csv")
            tex, meas = refs[rk], refs[rk] - min(e2e.values())
            be = parity(*ve, *vh)
            per_bin = lambda ce: 240 / 48 * 1e-9 * P * (ce(n) - ch(n)) * cnt
            sv = [float(per_bin(c)[n >= be].sum()) if c else float("nan") for c in curves]
            above = float(per_bin(curves[0])[n > top].sum())
            print(f"{key},{arm},{top:.0f},{100 * (n * cnt)[n > top].sum() / (n * cnt).sum():.0f},{meas:.1f},{sv[0]:.1f},"
                  f"{100 * above / sv[0]:.0f},{sv[1]:.1f},{sv[2]:.1f},{tex / (tex - meas):.3f},"
                  + ",".join(f"{tex / (tex - x):.3f}" for x in sv))


if __name__ == "__main__":
    main()
