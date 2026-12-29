#!/usr/bin/env python3
"""Expected vs present cells of cells.csv."""
import json, pandas as pd
c = pd.read_csv("cells.csv"); d = pd.read_csv("datasets.csv"); L = ("xgboost", "lightgbm")
want = {(r.member, r.dataset, f, s, a) for r in d.itertuples() for f in json.loads(r.folds) for s in range(1, 6) for a in ("spo", "aa", *L) if not (r.dataset == "epsilon" and a in L)}
sc = c[(c.arm != "aa_prehist") & (c.test_auc.notna() | c.test_rmse.notna())]; k = list(zip(sc.suite, sc.dataset, sc.fold, sc.seed, sc.arm))
miss = want - set(k); print("scores", len(set(k)), "of", len(want), "duplicates", len(k) - len(set(k)), "unexpected", len(set(k) - want), "status", c.status.value_counts().to_dict())
print("missing by dataset", pd.Series([m[1] for m in miss]).value_counts().head(12).to_dict() if miss else {})
t = c[c.phase == "timing"].groupby(["suite", "dataset", "arm"]).seed.nunique(); wt = {(r.member, r.dataset, a) for r in d.itertuples() for a in ("spo", "aa", "aa_prehist", *L) if not (r.dataset == "epsilon" and a in L)}
print("timing arms with 3 repeats", int((t == 3).sum()), "of", len(wt), "threads", c[c.phase == "timing"].threads.unique(), "hosts per dataset max", c[c.phase == "timing"].groupby(["suite", "dataset"]).host.nunique().max())
print("bin_s missing", int(c[c.arm == "aa_prehist"].bin_s.isna().sum()), "trees", c.trees.dropna().unique())
