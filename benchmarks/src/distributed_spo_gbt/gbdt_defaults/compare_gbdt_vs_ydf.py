#!/usr/bin/env python3
"""Join GBDT-defaults rows with the paper's single-machine SPO/AA values and YDF's recorded 4-thread train times.
Score = mean over seeds of the fold mean (paper rule). Metric: regression test_rmse, else test_auc (the paper's CC18
cells are AUC too). Time = median train_s per fit (one fold, one seed)."""
import argparse
import glob
import re

import pandas as pd

LIBS = ["xgboost", "lightgbm", "catboost"]
SHORT = {"mercedes_benz_greener_manufacturing": "mercedes_benz", "rossmann_store_sales": "rossmann"}


def paper_key(name, kind):
    if kind == "natural":
        return name.split(" (")[0].replace("\\_", "_")
    m = re.match(r"(Mixture|Linear) \$k\{=\}(\d+)\$ \.(\d+) \(([\d.]+k?), (\d+)", name)
    sim, k, auc, n, f = m.groups()
    n = int(float(n[:-1]) * 1000) if n.endswith("k") else int(n)
    return f"trunk_{'mix' if sim == 'Mixture' else 'shift'}_n{n}_f{f}_k{k}_auc{auc}_rho0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="glob of shard CSVs")
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--paper", required=True, help="parsed paper values (kind, name, spo_single, aa_single)")
    ap.add_argument("--ydf_times", required=True, help="dataset, fam, train_s (median per fit, 4 threads)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(a.raw)))
    n0 = len(raw)  # loan_default reruns may repeat a (dataset, fold, lib, seed) a shard already wrote: keep the first
    raw = raw.drop_duplicates(["dataset", "fold", "lib", "seed"])
    print(f"dropped {n0 - len(raw)} duplicate rows")
    ds = pd.read_csv(a.datasets)
    metric = {r.dataset: None for r in ds.itertuples()}  # CC18 too: the paper's CC18 cells are test AUC (suite headline says acc)
    task = raw.groupby("dataset").task.first()
    for d in metric:
        metric[d] = metric[d] or ("test_rmse" if task.get(d) == "reg" else "test_auc")
    raw["score"] = [r[metric[r["dataset"]]] for _, r in raw.iterrows()]
    fold_mean = raw.groupby(["dataset", "lib", "seed"]).score.mean().reset_index()
    score = fold_mean.groupby(["dataset", "lib"]).score.agg(["mean", "std"]).unstack("lib")
    t = raw.groupby(["dataset", "lib"]).train_s.median().unstack("lib")
    n = raw.groupby(["dataset", "lib"]).size().unstack("lib")
    p = pd.read_csv(a.paper)
    p["dataset"] = [paper_key(r.name, r.kind) for r in p.itertuples()]
    p = p.set_index("dataset")
    yt = pd.read_csv(a.ydf_times).pivot(index="dataset", columns="fam", values="train_s")
    rows = []
    for r in ds.itertuples():
        d = r.dataset
        pk = SHORT.get(d, d)
        row = dict(dataset=d, suite=r.member, metric=metric[d], spo=p.spo_single.get(pk), aa=p.aa_single.get(pk))
        for lib in LIBS:
            row[lib] = score["mean"][lib].get(d) if lib in score["mean"] else None
            row[lib + "_sd"] = score["std"][lib].get(d) if lib in score["std"] else None
            row[lib + "_s"] = t[lib].get(d) if lib in t else None
            row[lib + "_n"] = n[lib].get(d) if lib in n else 0
        row["ydf_spo_s"], row["ydf_aa_s"] = yt.SPO.get(d), yt.AA.get(d)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False, float_format="%.6g")
    print(f"wrote {a.out}: {len(out)} datasets, rows per lib {raw.groupby('lib').size().to_dict()}")


if __name__ == "__main__":
    main()
