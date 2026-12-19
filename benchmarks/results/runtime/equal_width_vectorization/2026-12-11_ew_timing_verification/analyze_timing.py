#!/usr/bin/env python3
"""Median / min / max train_s per cell and arm from x86 timing.csv, plus ratios vs stock EW. Usage: analyze_timing.py timing.csv"""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
g = d.groupby(["dataset", "max_depth", "bins", "arm"]).train_s.agg(["median", "min", "max", "count"]).reset_index()
m = g.pivot(index=["dataset", "bins", "max_depth"], columns="arm", values="median")
cols = [c for c in ["rand_scalar", "rand_vec", "ew", "ew_sb", "ew_v1", "ew_v2", "ew_v3"] if c in m]
m = m[cols]
print("median train_s"); print(m.round(3).to_string())
sp = d.groupby(["dataset", "max_depth", "bins", "arm"]).train_s.agg(lambda x: (x.max() - x.min()) / x.median())
print("\nspread (max-min)/median"); print(sp.unstack("arm")[cols].round(3).to_string())
r = pd.DataFrame({"rand_scalar/ew": m.rand_scalar / m.ew, "rand_vec/ew": m.rand_vec / m.ew})
for v in ["ew_sb", "ew_v1", "ew_v2", "ew_v3"]:
    if v in m: r[f"ew/{v}"] = m.ew / m[v]; r[f"rand_vec/{v}"] = m.rand_vec / m[v]
print("\nratios of medians"); print(r.round(3).to_string())
