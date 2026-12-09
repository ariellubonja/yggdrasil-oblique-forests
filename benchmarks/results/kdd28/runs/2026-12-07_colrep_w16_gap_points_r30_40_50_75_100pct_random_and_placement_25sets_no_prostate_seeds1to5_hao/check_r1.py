#!/usr/bin/env python3
"""r = 1 placement cells vs random r = 1 cells of the same (dataset, fold, seed): metrics and tree stats must be equal. Exit 1 on any diff."""
import argparse, glob, sys
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--random", nargs="+"); ap.add_argument("--placement", nargs="+"); a = ap.parse_args()
rd = lambda ds: pd.concat([pd.read_csv(f) for d in ds for f in glob.glob(f"{d}/*/results.csv")]).query("rc == 0 and replication == 1")
r, p = rd(a.random), rd(a.placement)
cols = [c for c in ["test_acc", "test_auc", "test_logloss", "test_rmse", "num_conditions", "num_oblique", "num_multi_col"] if c in r and c in p]
k = ["dataset", "fold", "seed"]
m = p.merge(r[k + cols], on=k, suffixes=("", "_rand"), how="left")
bad = 0
for st, g in m.groupby("strategy"):
    eq = pd.concat([(g[c] == g[c + "_rand"]) | (g[c].isna() & g[c + "_rand"].isna()) for c in cols], axis=1).all(axis=1)
    bad += int((~eq).sum())
    print(f"{st}: {int(eq.sum())} of {len(g)} r = 1 cells equal random r = 1 on {cols}")
    for row in g[~eq].itertuples():
        print("  DIFF", row.dataset, row.fold, row.seed, {c: (getattr(row, c), getattr(row, c + '_rand')) for c in cols})
if len(m) == 0:
    print("no r = 1 placement cells"); sys.exit(1)
sys.exit(1 if bad else 0)
