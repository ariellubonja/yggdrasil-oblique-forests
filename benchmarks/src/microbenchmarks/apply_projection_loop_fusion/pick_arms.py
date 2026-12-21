#!/usr/bin/env python3
"""Better F-batch and T-tile for Level B from Level A at T = 1 (never T = 48), weighted by nodes per tree per bin.
Usage: pick_arms.py nodes_levelA_t1_*.csv --node_hist H.csv   -> prints F_BATCH=... T_TILE=...
"""
import argparse
from collections import defaultdict

from lf_common import node_hist_per_tree, read_csv, sqrt2_bin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node_hist", nargs="+", required=True)
    ap.add_argument("nodes", nargs="+")
    a = ap.parse_args()
    n_of_bin, _ = node_hist_per_tree(a.node_hist)
    rows = [r for r in read_csv(a.nodes) if r["level"] == "A" and r["threads"] == "1"]
    if not rows:
        raise SystemExit("no Level A, T = 1 rows")
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r["arm"]][sqrt2_bin(int(r["n"]))].append(float(r["ns_median"]))
    def cost(arm):
        return sum(n_of_bin.get(b, 0) * sum(v) / len(v) for b, v in per[arm].items())
    pick = {}
    for prefix, key in (("f_batch", "F_BATCH"), ("t_tile", "T_TILE")):
        cands = sorted((cost(arm), arm) for arm in per if arm.startswith(prefix))
        if not cands:
            raise SystemExit(f"no {prefix} arm in the input")
        for c, arm in cands:
            print(f"# {arm}: weighted cost {c / 1e9:.4f} s per tree", flush=True)
        pick[key] = cands[0][1]
    print(f"F_BATCH={pick['F_BATCH']} T_TILE={pick['T_TILE']}")


if __name__ == "__main__":
    main()
