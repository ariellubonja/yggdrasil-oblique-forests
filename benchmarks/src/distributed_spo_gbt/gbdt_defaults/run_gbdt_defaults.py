#!/usr/bin/env python3
"""XGBoost / LightGBM / CatBoost at library defaults (threads aside, --n_trees optional) on KDD28 eval-suite folds.

Depth is the only non-default: YDF max_depth=6 counts the root as depth 1 (5 split levels), so the
libraries get max_depth/depth=5. Fold files are the suite's hash-checked bytes (resolved_folds.tsv
from resolve_folds.py). One row per (dataset, fold, lib, seed), appended and flushed, resumable.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import platform
import time

import numpy as np
import pandas as pd

DEPTH = 5  # = YDF max_depth 6 (YDF counts the root as depth 1)
REGRESSION = {"mercedes_benz_greener_manufacturing", "rossmann_store_sales", "loan_default"}
FIELDS = ["dataset", "suite", "fold", "lib", "lib_version", "seed", "task", "rows_train", "rows_test", "features",
          "threads", "params", "train_s", "predict_s", "test_auc", "test_acc", "test_rmse", "data_sha", "host", "trees_fit"]


def make_model(lib, task, seed, threads, n_trees=None):
    if lib == "xgboost":
        import xgboost as m
        cls = m.XGBClassifier if task == "cls" else m.XGBRegressor
        p = {"max_depth": DEPTH, "random_state": seed, "n_jobs": threads}
    elif lib == "lightgbm":
        import lightgbm as m
        cls = m.LGBMClassifier if task == "cls" else m.LGBMRegressor
        p = {"max_depth": DEPTH, "random_state": seed, "verbose": -1, "n_jobs": threads}
    elif lib == "catboost":
        import catboost as m
        cls = m.CatBoostClassifier if task == "cls" else m.CatBoostRegressor
        p = {"depth": DEPTH, "random_seed": seed, "verbose": 0, "allow_writing_files": False,
             "thread_count": threads}
    else:
        raise SystemExit(f"unknown lib {lib}")
    if n_trees:  # no eval set is passed, so none of the three can early-stop
        p["iterations" if lib == "catboost" else "n_estimators"] = n_trees
    return cls(**p), m.__version__, json.dumps(p, sort_keys=True)


def trees_fit(model, lib):
    if lib == "xgboost":
        return model.get_booster().num_boosted_rounds()
    return model.booster_.num_trees() if lib == "lightgbm" else model.tree_count_


def load(train_p, test_p):
    meta = os.path.join(os.path.dirname(train_p), "meta.json")
    label = json.load(open(meta)).get("label_col", "label") if os.path.exists(meta) else "label"
    tr, te = pd.read_csv(train_p, engine="pyarrow"), pd.read_csv(test_p, engine="pyarrow")
    if label not in tr.columns:
        raise SystemExit(f"{train_p}: no label column {label!r}")
    feats = [c for c in tr.columns if c != label]
    for name, df in (("train", tr), ("test", te)):
        bad = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
        if bad:
            raise SystemExit(f"{name} {train_p}: non-numeric feature columns {bad[:5]}")
        if df[feats].isna().any().any():
            raise SystemExit(f"{name} {train_p}: NaN in features (folds must be imputed)")
    Xtr, Xte = tr[feats].to_numpy(np.float32), te[feats].to_numpy(np.float32)
    # XGBoost rejects inf (loan_default f391/f627). +-inf -> +-float32 max keeps the order, so tree splits are unchanged.
    n_inf = int(np.isinf(Xtr).sum() + np.isinf(Xte).sum())
    if n_inf:  # copy: pyarrow-backed arrays can be read-only
        big = np.finfo(np.float32).max
        Xtr, Xte = (np.nan_to_num(X, copy=True, nan=np.nan, posinf=big, neginf=-big) for X in (Xtr, Xte))
    return Xtr, tr[label].to_numpy(), Xte, te[label].to_numpy(), n_inf


def binarize(ytr, yte):
    """Positive = least frequent training class (suite rule). AUC and accuracy do not depend on the pick."""
    vals, counts = np.unique(ytr.astype(str), return_counts=True)
    if len(vals) != 2:
        raise SystemExit(f"binary label expected, got classes {vals[:5]}")
    pos = vals[np.argmin(counts)] if counts[0] != counts[1] else vals[1]
    return (ytr.astype(str) == pos).astype(np.int32), (yte.astype(str) == pos).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True, help="CSV: suite, member, dataset, folds (json list)")
    ap.add_argument("--resolved", required=True, help="TSV: suite/dataset fold part path (hash-checked)")
    ap.add_argument("--expected", required=True, help="TSV: suite/dataset fold part relpath sha256")
    ap.add_argument("--out", required=True)
    ap.add_argument("--libs", default="xgboost,lightgbm,catboost")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--only", default="", help="comma list of [suite/]dataset[:fold]")
    ap.add_argument("--n_trees", type=int, default=None, help="trees per model; default = each library's default")
    ap.add_argument("--done_glob", default="", help="also skip keys already in these CSVs (e.g. <dir>/*.csv)")
    ap.add_argument("--threads", type=int, default=4, help="4 = YDF's KDD28 accuracy runs (REPLICABILITY.md J)")
    a = ap.parse_args()

    ds = pd.read_csv(a.datasets)
    only = [x.split(":") for x in a.only.split(",") if x]
    # names repeat across suites (credit-g in TabArena and CC18, other folds): files and resume keys carry the suite
    def want_fold(suite, d, f):
        return not only or any(o[0] in (d, f"{suite}/{d}") and (len(o) == 1 or o[1] == str(f)) for o in only)
    if only:
        ds = ds[[any(want_fold(m, d, f) for f in json.loads(fs)) for m, d, fs in zip(ds.member, ds.dataset, ds.folds)]]
    path = {(r[0], r[1], r[2]): r[3] for r in csv.reader(open(a.resolved), delimiter="\t")}
    sha = {(r[0], r[1], r[2]): r[4] for r in csv.reader(open(a.expected), delimiter="\t")}
    done = set()
    for p in set(glob.glob(a.done_glob) if a.done_glob else []) | ({a.out} if os.path.exists(a.out) else set()):
        done |= {(r["suite"], r["dataset"], r["fold"], r["lib"], r["seed"]) for r in csv.DictReader(open(p))}
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()
    libs, seeds = a.libs.split(","), [int(s) for s in a.seeds.split(",")]
    rng = np.random.default_rng(0)  # warm-up fit per lib: keeps one-time library init (4 s for xgboost) out of train_s
    Xw, yw = rng.normal(size=(256, 8)).astype(np.float32), np.arange(256) % 2
    for lib in libs:
        make_model(lib, "cls", 0, a.threads)[0].fit(Xw, yw)
    for r in ds.itertuples():  # datasets outer, parameters inner
        task = getattr(r, "task", None) if isinstance(getattr(r, "task", None), str) else (
            "reg" if r.member == "kdd28_regression" or r.dataset in REGRESSION else "cls")  # datasets.csv task column wins
        for fold in json.loads(r.folds):
            if not want_fold(r.member, r.dataset, fold):
                continue
            k = (f"{r.member}/{r.dataset}", str(fold))
            todo = [(l, s) for l in libs for s in seeds if (r.member, r.dataset, str(fold), l, str(s)) not in done]
            if not todo:
                continue
            if (*k, "train") not in path or (*k, "test") not in path:
                raise SystemExit(f"STOP {r.dataset} fold {fold}: no hash-checked fold file")
            Xtr, ytr, Xte, yte, n_inf = load(path[(*k, "train")], path[(*k, "test")])
            if task == "cls":
                ytr, yte = binarize(ytr, yte)
            else:
                ytr, yte = ytr.astype(np.float64), yte.astype(np.float64)
            dsha = f"{sha[(*k, 'train')][:16]}+{sha[(*k, 'test')][:16]}"
            for lib, seed in todo:
                model, ver, params = make_model(lib, task, seed, a.threads, a.n_trees)
                if n_inf:
                    params = params[:-1] + f', "inf_cells_to_float32_max": {n_inf}}}'
                t0 = time.perf_counter()
                model.fit(Xtr, ytr)
                t1 = time.perf_counter()
                if task == "cls":
                    p = model.predict_proba(Xte)[:, 1]
                    from sklearn.metrics import roc_auc_score
                    m = {"test_auc": roc_auc_score(yte, p), "test_acc": float(((p >= 0.5) == yte).mean()), "test_rmse": ""}
                else:
                    p = model.predict(Xte)
                    m = {"test_auc": "", "test_acc": "", "test_rmse": float(np.sqrt(np.mean((p - yte) ** 2)))}
                t2 = time.perf_counter()
                w.writerow(dict(dataset=r.dataset, suite=r.member, fold=fold, lib=lib, lib_version=ver, seed=seed,
                                task=task, rows_train=len(ytr), rows_test=len(yte), features=Xtr.shape[1],
                                threads=a.threads, params=params, train_s=f"{t1 - t0:.4f}",
                                predict_s=f"{t2 - t1:.4f}", data_sha=dsha, host=platform.node(),
                                trees_fit=trees_fit(model, lib), **m))
                f.flush()
                print(f"{r.dataset} f{fold} {lib} s{seed} train {t1 - t0:.2f}s {m}", flush=True)


if __name__ == "__main__":
    main()
