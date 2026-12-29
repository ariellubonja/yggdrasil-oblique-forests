#!/usr/bin/env python3
"""box_*/ -> cells.csv (one row per dataset, arm, repeat) + summary. Pre-binned binning time from log timestamps."""
import glob, os, re, sys
import numpy as np, pandas as pd
R = os.path.dirname(os.path.abspath(__file__)); rows = []
info = pd.read_csv(f"{R}/datasets.csv")
for p in glob.glob(f"{R}/box_*/ydf/*/rep*/*/*/results.csv"):
    parts = p.split("/"); arm, rep, tab = parts[-5], int(parts[-4][3:]), parts[-2]
    d = pd.read_csv(p)
    for r in d.itertuples():
        bin_s = np.nan
        if arm == "aa_opt_bin":
            for l in glob.glob(f"{os.path.dirname(p)}/logs/*{r.dataset}__f0__*.log") + glob.glob(f"{os.path.dirname(p)}/logs/{r.dataset}__0__*.log"):
                t = {k: float(m.group(1)) for k, pat in (("a", "Single-pass CSV load complete"), ("b", "--discretize_numerical_features: ")) for m in [re.search(r":(\d{10}\.\d+)[^\n]*" + pat, open(l, errors="ignore").read())] if m}
                if len(t) == 2: bin_s = t["b"] - t["a"]
        rows.append(dict(member=r.eval_suite, dataset=r.dataset, arm=arm, rep=rep, rc=r.rc, threads=r.threads, train_s=r.train_s, bin_s=bin_s, profile=r.profile,
                         auc=getattr(r, "test_auc", np.nan), rmse=getattr(r, "test_rmse", np.nan)))
for p in [q for q in glob.glob(f"{R}/box_*/raw/libs_rep*.csv") if os.path.getsize(q)]:  # empty = still running
    H = "dataset,suite,fold,lib,lib_version,seed,task,rows_train,rows_test,features,threads,params,train_s,predict_s,test_auc,test_acc,test_rmse,data_sha,host,trees_fit".split(",")
    d = pd.read_csv(p) if open(p).read(8) == "dataset," else pd.read_csv(p, names=H)  # maps retry appended to the OOM run's empty file: no header
    rep = int(re.search(r"rep(\d)", os.path.basename(p)).group(1))
    for r in d.itertuples(): rows.append(dict(member=r.suite, dataset=r.dataset, arm=r.lib, rep=rep, rc=0, threads=r.threads, train_s=r.train_s, bin_s=np.nan, profile="", auc=r.test_auc, rmse=r.test_rmse))
c = pd.DataFrame(rows); c.to_csv(f"{R}/cells.csv", index=False)
print("cells", len(c), "rc!=0", int((c.rc != 0).sum()), "threads", c.threads.unique(), "missing train_s", int(c.train_s.isna().sum()))
print(c.groupby(["member", "arm"]).agg(cells=("rep", "size"), sets=("dataset", "nunique"), reps=("rep", "nunique")).unstack("arm").cells.to_string())
c["tot"] = c.train_s + c.bin_s.fillna(0)
m = c.groupby(["member", "dataset", "arm"]).train_s.median().unstack("arm"); mt = c.groupby(["member", "dataset", "arm"]).tot.median().unstack("arm")
g = lambda x: float(np.exp(np.log(x).mean()))
out = {s: {"n": len(d), **{a: round(g(d.spo / d[a]), 2) for a in ("aa", "aa_opt", "aa_opt_bin", "xgboost", "lightgbm", "catboost") if a in d}, "aa_opt_bin+binning": round(g(d.spo / mt.loc[d.index, "aa_opt_bin"]), 2)} for s, d in m.groupby("member")}
print("speedup over SPO (geomean of per-dataset medians)"); print(pd.DataFrame(out).T.to_string())
s = c.groupby(["member", "dataset", "arm"]).train_s.agg(lambda x: (x.max() - x.min()) / x.median()); print("repeat spread (max-min)/median:", s.groupby("arm").median().round(3).to_dict())
a = c[c.rep == 1].pivot_table(index=["member", "dataset"], columns="arm", values="auc"); print("max |AUC diff| aa vs aa_opt %.2e, aa vs aa_opt_bin %.2e, mean diff bin-aa %.5f" % ((a.aa - a.aa_opt).abs().max(), (a.aa - a.aa_opt_bin).abs().max(), (a.aa_opt_bin - a.aa).mean()))
