#!/usr/bin/env python3
"""Vectorized finder costs up to the root, and the speedup predicted from them alone (run_fullrange_bank.sh outputs).
1. ns per row by node size. 2. Drift: vs the 65,536-row bank (2026-12-16) and vs the scalar runs' Exact arm.
3. Predicted finder saving at the break-even vs measured e2e, with the full-range bank and with the big-node bank spliced
in from 1,048,576 rows. 4. Contention: same nodes in both banks at 1 and 48 threads.
"old_below" = sensitivity to the residual clock drift: 2026-12-16 bank up to its last bin, new bank above.
Usage: analyze_fullrange_bank.py <dynamic_histogram_breakeven dir> [dir of the new s1_*_{fullrange,fullsize}, default the
microbenchmark results dir]   (writes fullrange_bank_{costs,drift,prediction,contention}.csv into the second dir)"""
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "utils"))
from make_breakeven_figure import load_refs  # noqa: E402
from predict_e2e import EVAL, LEGACY_LEVEL, Curve, bin_means, load_e2e, load_nodes, node_hist, open_text, parity  # noqa: E402
from check_big_node_extrapolation import BIG, DS, splice  # noqa: E402

ARMS = ("exact", "hist64", "hist256")
SIZES = [60e3, 250e3, 1e6, 4e6]
SMALL = [1000, 4000, 16000, 50000]


def path_of(mb, d):
    f = glob.glob(f"{mb}/{d}/finder_microbench_nodes_*_tree.csv*")
    return f[0] if f else None


def cell(mb, d, threads=48):
    return load_nodes(path_of(mb, d), EVAL, threads, "real", "alternate")


def by_node(mb, d, threads):
    """{arm: {(depth, n_rows, label share): ns_per_call}}: the key identifies a node of the (identical) bank tree."""
    out = {}
    with open_text(path_of(mb, d)) as f:
        for r in csv.DictReader(f):
            if (LEGACY_LEVEL.get(r["level"], r["level"]), int(r["threads"]), r["ap"], r["arm_order"]) != (EVAL, threads, "real", "alternate"):
                continue
            k = (int(r["depth"]), int(r["n_rows"]), r["frac_label2"])
            arm = out.setdefault(r["arm"], {})
            assert k not in arm or k[1] < BIG, f"ambiguous big node {k} in {d}"
            arm[k] = float(r["ns_per_call"])
    return out


def per_row(nm, cm, n):
    """ns per row at n, interpolated in log n between bin means. NaN outside the bank."""
    return float(np.interp(np.log(n), np.log(nm), cm / nm)) if nm[0] <= n <= nm[-1] * 1.001 else float("nan")


def write(out_dir, name, header, rows):
    out = f"{out_dir}/fullrange_bank_{name}.csv"
    fmt = lambda x: x if isinstance(x, str) else (f"{x}" if isinstance(x, (int, np.integer)) else f"{x:.4g}" if abs(x) < 100 else f"{x:.1f}")
    lines = [",".join(header)] + [",".join(fmt(x) for x in r) for r in rows]
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n== {name} -> {out}")
    w = [max(len(l.split(",")[i]) for l in lines) for i in range(len(header))]
    for l in lines:
        print("  ".join(c.rjust(k) for c, k in zip(l.split(","), w)))


def main():
    base = sys.argv[1]
    mb = f"{base}/finder_microbench_m7i_spaa_rf_profile"
    new = sys.argv[2] if len(sys.argv) > 2 else mb
    refs = load_refs()
    rng = np.random.default_rng(1)
    costs, drift, pred, cont = [], [], [], []
    for key, sw, P, rk in DS:
        full, old, sc = cell(new, f"s1_{key}_fullrange"), cell(mb, f"s1_{key}"), cell(mb, f"s1_{key}_scalar")
        big = cell(new, f"s1_{key}_fullsize") if path_of(new, f"s1_{key}_fullsize") else None
        F, O = {a: bin_means(*full[a], 8) for a in ARMS}, {a: bin_means(*old[a], 8) for a in ARMS}
        B = {a: bin_means(*big[a], BIG) for a in ARMS} if big else None
        root = F["exact"][0][-1]
        for bank, C in (("full-range", F), ("big-node", B)):
            for a in ARMS if C else ():
                costs.append([key, bank, a] + [per_row(*C[a], n) for n in SIZES] + [per_row(*C[a], root), int(root)])
        for a in ARMS:
            drift.append([key, a, "2026-12-16 bank"] + [f"{n}:{per_row(*F[a], n) / per_row(*O[a], n):.3f}" for n in SMALL])
        S = bin_means(*sc["exact"], 8)
        drift.append([key, "exact", "scalar run (4M bank)"] + [f"{n:.0f}:{per_row(*F['exact'], n) / per_row(*S, n):.3f}" for n in SIZES])
        if big and path_of(mb, f"s1_{key}_scalar_fullsize"):
            x, y = by_node(new, f"s1_{key}_fullsize", 48)["exact"], by_node(mb, f"s1_{key}_scalar_fullsize", 48)["exact"]
            r = np.array([x[k] / y[k] for k in sorted(set(x) & set(y))])
            drift.append([key, "exact", "scalar run (big-node bank)", f"{len(r)} same nodes", f"mean {r.mean():.3f}", f"min {r.min():.3f}", f"max {r.max():.3f}"])
        for arm, isa, bins in (("hist64", "avx2_64", 64), ("hist256", "avx512_256", 256)):
            n, cnt, _ = node_hist(f"{mb}/nodes/node_hist_{key}_{bins}_thr{400 if bins == 64 else 1000}.csv")
            e2e = load_e2e(f"{base}/dynamic_threshold_sweep_natural_{sw}_{isa}.csv")
            tex, meas = refs[rk], refs[rk] - min(e2e.values())

            def saving(C):  # finder seconds saved by switching every node at or above the bank's own break-even
                be = parity(*C["exact"], *C[arm])
                d = 240 / 48 * 1e-9 * P * (Curve(*C["exact"])(n) - Curve(*C[arm])(n)) * cnt
                return be, float(d[n >= be].sum())
            be_old, s_old = saving(O)
            be, s_full = saving(F)
            s_big = saving({a: splice(F[a], B[a], BIG) for a in ARMS})[1] if B else float("nan")
            top = O["exact"][0][-1] * 1.001
            s_mix = saving({a: splice(O[a], F[a], top) for a in ARMS})[1]
            sp = lambda s: tex / (tex - s)
            pred.append([key, arm, be_old, be, meas, s_old, s_full, s_big, s_mix, 100 * s_old / meas, 100 * s_full / meas,
                         100 * s_big / meas, 100 * s_mix / meas, sp(meas), sp(s_old), sp(s_full), sp(s_big), sp(s_mix)])
        if not big:
            continue
        for t in (1, 48):
            try:
                fn, bn = by_node(new, f"s1_{key}_fullrange", t), by_node(new, f"s1_{key}_fullsize", t)
            except FileNotFoundError:  # no such bank
                continue
            for a in ARMS:
                both = sorted(set(fn.get(a, {})) & set(bn[a]))
                if not both:
                    continue
                nr = np.array([k[1] for k in both], float)
                x, y = np.array([fn[a][k] for k in both]) / nr, np.array([bn[a][k] for k in both]) / nr
                r = y / x
                boot = [rng.choice(r, len(r)).mean() for _ in range(5000)]  # over nodes
                cont.append([key, a, t, len(both), x.mean(), y.mean(), r.mean(), *np.percentile(boot, [2.5, 97.5]), r.min(), r.max()])
    write(new, "costs", ["dataset", "bank", "arm", "ns_row_60k", "ns_row_250k", "ns_row_1M", "ns_row_4M", "ns_row_root", "root_rows"], costs)
    write(new, "drift", ["dataset", "arm", "new_over", "r1", "r2", "r3", "r4"], drift)
    write(new, "prediction", ["dataset", "binner", "breakeven_65k_bank", "breakeven", "measured_saving_s", "pred_65k_bank_s", "pred_fullrange_s",
                             "pred_fullrange_plus_big_s", "pred_old_below_s", "pct_65k_bank", "pct_fullrange", "pct_fullrange_plus_big",
                             "pct_old_below", "speedup_measured",
                             "speedup_65k_bank", "speedup_fullrange", "speedup_fullrange_plus_big", "speedup_old_below"], pred)
    write(new, "contention", ["dataset", "arm", "threads", "common_nodes", "ns_row_fullrange_bank", "ns_row_big_bank", "big_over_full_mean",
                             "ci_lo", "ci_hi", "min", "max"], cont)


if __name__ == "__main__":
    main()
