#!/usr/bin/env python3
"""V5: count-mode reuse fractions (real sampler) against the pre-analysis, tolerance 0.02.
Usage: summarize_reuse.py reuse_counts_*.csv   (exit 1 on any FAIL)
"""
import sys

from lf_common import read_csv

# (F, P = ceil(sqrt F)) -> full, anchor, ordered b4, b16, b64, anchor-sorted b16, b64 (DESIGN 2.1, reuse_mc.py)
EXPECTED = {
    (28, 6): (0.136, 0.054, 0.063, 0.136, 0.136, 0.136, 0.136),
    (512, 23): (0.037, 0.016, 0.005, 0.022, 0.037, 0.028, 0.037),
    (1152, 34): (0.027, 0.011, 0.002, 0.012, 0.027, 0.018, 0.027),
    (2000, 45): (0.019, 0.006, 0.002, 0.007, 0.019, 0.010, 0.019),
    (4096, 64): (0.013, 0.005, 0.001, 0.003, 0.013, 0.007, 0.013),
}
COLS = ("saved_full", "saved_anchor", "saved_ordered_b4", "saved_ordered_b16", "saved_ordered_b64",
        "saved_sorted_b16", "saved_sorted_b64")
TOL = 0.02


def main(paths):
    fails = 0
    print("dataset,F,P,metric,measured,expected,diff,verdict")
    for r in read_csv(paths):
        key = (int(r["F"]), int(r["P"]))
        if key not in EXPECTED:
            print(f"{r['dataset']},{key[0]},{key[1]},-,-,-,-,NO_EXPECTATION")
            continue
        for col, exp in zip(COLS, EXPECTED[key]):
            got = float(r[col])
            ok = abs(got - exp) <= TOL
            fails += not ok
            print(f"{r['dataset']},{key[0]},{key[1]},{col},{got:.4f},{exp:.3f},{got - exp:+.4f},"
                  f"{'PASS' if ok else 'FAIL'}")
        print(f"{r['dataset']},{key[0]},{key[1]},const_projections,{r['const_projections']},-,-,INFO "
              f"({r['const_nodes']} nodes)")
    print(f"V5: {fails} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
