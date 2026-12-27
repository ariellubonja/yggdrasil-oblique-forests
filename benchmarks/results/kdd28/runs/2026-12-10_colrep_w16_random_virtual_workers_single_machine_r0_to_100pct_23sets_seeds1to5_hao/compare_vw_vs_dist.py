#!/usr/bin/env python3
"""Single-machine virtual workers vs distributed random colrep at W = 16, per dataset and r.

Usage: compare_vw_vs_dist.py <vw results root> <out dir>
Reads the float's derived CSVs (distributed: colrep.csv merged grid + r0.csv, single SPO: single.csv).
Paired on (dataset, fold, seed, r): only cells both arms have. Writes per_dataset_r.csv and prints the mean gap
(VW - dist) per r, AUC points for classification, % RMSE for regression.
"""
import collections
import csv
import glob
import math
import os
import statistics as st
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
E = os.path.join(REPO, "benchmarks/results/kdd28/floats/accuracy/tab-naive-dist-spo-accuracy-diminishes/derived")


def norm(d):
    return d.replace(" (CC18)", "")


def load_ref(kind):
    """{(dataset, r): [values]} for the distributed arm, {dataset: [values]} for single SPO."""
    metric = "test_auc" if kind == "cls" else "test_rmse"
    D = os.path.join(E, f"hao_{kind}_w16_r0_to_100pct")
    dist = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(D, "colrep.csv"))):
        if r["workers"] == "16" and r["rc"] == "0" and r[metric]:
            dist[(norm(r["dataset"]), r["fold"], r["seed"], round(float(r["replication"]), 4))].append(float(r[metric]))
    for r in csv.DictReader(open(os.path.join(D, "r0.csv"))):
        if r["workers"] == "16" and r["rc"] == "0" and r[metric] and r["arm"].endswith("SPO"):
            dist[(norm(r["dataset"]), r["fold"], r["seed"], 0.0)].append(float(r[metric]))
    single = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(D, "single.csv"))):
        if r["rc"] == "0" and r[metric] and r.get("seed", "") in ("1", "2", "3", "4", "5"):
            single[(norm(r["dataset"]), r["fold"], r["seed"])].append(float(r[metric]))
    return metric, dist, single


def load_vw(root):
    vw = collections.defaultdict(list)
    for f in glob.glob(os.path.join(root, "*", "seed*", "colrep_vw_*", "results.csv")):
        for r in csv.DictReader(open(f)):
            m = "test_rmse" if "colrep_vw_reg" in f else "test_auc"
            if r["rc"] == "0" and r.get(m):
                seed = f.split("/seed")[1].split("/")[0]
                vw[(m, r["dataset"], r["fold"], seed, round(float(r["replication"]), 4))].append(float(r[m]))
    return vw


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    vw = load_vw(root)
    rows, gaps = [], collections.defaultdict(list)
    for kind in ("cls", "reg"):
        metric, dist, single = load_ref(kind)
        cell = collections.defaultdict(lambda: ([], [], []))  # (d, r) -> paired vw, dist, single values
        for (m, d, k, sd, r), vals in vw.items():
            if m != metric or (d, k, sd, r) not in dist:
                continue
            c = cell[(d, r)]
            c[0].append(vals[0]); c[1].append(dist[(d, k, sd, r)][0])
            if (d, k, sd) in single:
                c[2].append(single[(d, k, sd)][0])
        for (d, r), (vv, dv, sv) in sorted(cell.items()):
            a, b = st.mean(vv), st.mean(dv)
            s = st.mean(sv) if sv else math.nan
            gap = 100 * (a - b) if kind == "cls" else 100 * (a - b) / b  # AUC points / % RMSE
            rows.append({"kind": kind, "dataset": d, "r": r, "pairs": len(vv), "vw_mean": round(a, 6),
                         "dist_mean": round(b, 6), "single_mean": round(s, 6), "single_n": len(sv), "gap": round(gap, 4)})
            gaps[(kind, r)].append(gap)
    with open(os.path.join(out, "per_dataset_r.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for kind in ("cls", "reg"):
        unit = "AUC pts" if kind == "cls" else "% RMSE"
        print(f"== {kind}: mean gap VW - dist ({unit}) over datasets, per r")
        for (k, r), g in sorted(gaps.items()):
            if k == kind:
                print(f"  r={r:<6} datasets={len(g):2d} mean={st.mean(g):+.3f} median={st.median(g):+.3f} "
                      f"min={min(g):+.3f} max={max(g):+.3f}")


if __name__ == "__main__":
    main()
