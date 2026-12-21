#!/usr/bin/env python3
"""Per-bin cost and paired ratio vs S-copy per arm, intervals (bootstrap if >= 8 nodes, else pass spread), drift.
Usage: summarize_time.py --out bins.csv nodes_*.csv
"""
import argparse
import sys
from collections import defaultdict

from lf_common import bootstrap, read_csv, sqrt2_bin, sqrt2_hi, sqrt2_lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("nodes", nargs="+")
    a = ap.parse_args()
    rows = read_csv(a.nodes)
    cells = defaultdict(lambda: defaultdict(dict))  # (dataset, level, threads, entry) -> arm -> key -> row
    for r in rows:
        cell = (r["dataset"], r["level"], r["threads"], r["entry"], r["node_subset"], r["arm_order"], r["tag"])
        cells[cell][r["arm"]][(r["replica"], r["bank_idx"])] = r
    out = open(a.out, "w")
    out.write("dataset,level,threads,entry,node_subset,arm_order,tag,arm,bin_lo,bin_hi,nodes,n_mean,ns_per_node,ns_per_ma,"
              "ratio_vs_scopy,ratio_lo,ratio_hi,interval,reruns,fallback_nodes\n")
    for cell, arms in sorted(cells.items()):
        ref = arms.get("s_copy") or arms.get("s_copy@first")
        if ref is None:
            print(f"{cell}: no s_copy rows, skipped", file=sys.stderr)
            continue
        for arm, nodes in sorted(arms.items()):
            by_bin = defaultdict(list)
            for k, r in nodes.items():
                if k in ref:
                    by_bin[sqrt2_bin(int(r["n"]))].append((r, ref[k]))
            for b, pairs in sorted(by_bin.items()):
                t = [float(p[0]["ns_median"]) for p in pairs]
                s = [float(p[1]["ns_median"]) for p in pairs]
                ma = sum(float(p[0]["ma"]) for p in pairs)
                ratio = sum(t) / sum(s) if sum(s) > 0 else float("nan")
                if len(pairs) >= 8:
                    lo, hi = bootstrap(lambda g: sum(x for x, _ in g[0]) / max(1e-12, sum(y for _, y in g[0])),
                                       [list(zip(t, s))])
                    kind = "bootstrap"
                else:
                    tmin = sum(float(p[0]["ns_min"]) for p in pairs)
                    tmax = sum(float(p[0]["ns_max"]) for p in pairs)
                    smin = sum(float(p[1]["ns_min"]) for p in pairs)
                    smax = sum(float(p[1]["ns_max"]) for p in pairs)
                    lo, hi = tmin / max(1e-12, smax), tmax / max(1e-12, smin)
                    kind = "pass_spread"
                out.write(f"{','.join(cell)},{arm},{sqrt2_lo(b):.1f},{sqrt2_hi(b):.1f},"
                          f"{len(pairs)},{sum(int(p[0]['n']) for p in pairs) / len(pairs):.1f},"
                          f"{sum(t) / len(t):.1f},{sum(t) / max(1, ma):.4f},{ratio:.4f},{lo:.4f},{hi:.4f},"
                          f"{kind},{sum(int(p[0]['reruns']) for p in pairs)},"
                          f"{sum(int(p[0]['fallback']) for p in pairs)}\n")
        if "s_copy@first" in arms and "s_copy@last" in arms:
            f, l = arms["s_copy@first"], arms["s_copy@last"]
            keys = [k for k in f if k in l]
            tf = sum(float(f[k]["ns_median"]) for k in keys)
            tl = sum(float(l[k]["ns_median"]) for k in keys)
            print(f"drift {cell}: s_copy last/first = {tl / max(1e-12, tf):.4f} over {len(keys)} nodes")
    out.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
