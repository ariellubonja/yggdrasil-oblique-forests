#!/usr/bin/env python3
"""Numeric fold-0 copies of the CC18 binary tasks for the distributed GBT drivers.

Reads benchmarks/data/cc18_binary_csv/task_<id>_<name>/repeat0_fold0_sample0_{train,test}.csv
(written by download_cc18_datasets.py) and writes
benchmarks/data/cc18_fold0_numeric/<name>/fold0_{train,test}.csv + meta.json, following the
dataset policy (CLAUDE.md "Dataset policy"):
  - categorical / string columns (and real-valued nominals, cylinder-bands caliper) -> ordinal codes over the
    sorted distinct values of train+test
    (same codes on both sides); bool -> 0/1; numeric kept as float32;
  - NaN feature cells -> the TRAIN fold's column mean (test reuses it; all-NaN column -> 0.0), except in a
    categorical column: the TRAIN fold's most frequent code, ties -> smallest (user directive 2026-12-05, as 2026-11-29);
  - label -> 0/1 tokens via tabular_suite_prep.encode_binary_label on train+test (two classes:
    majority -> 0; more classes: majority-vs-rest with the majority class positive).
meta.json records rows, features, what was encoded / imputed and the label mapping.

  python3 benchmarks/data/prep_cc18_fold0.py [--only name,name] [--folds 0-9] [--src DIR] [--dst DIR]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tabular_suite_prep import encode_binary_label  # noqa: E402
import source_fill  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
SRC_DIR = os.path.join(REPO_ROOT, "benchmarks", "data", "cc18_binary_csv")
DST_DIR = os.path.join(REPO_ROOT, "benchmarks", "data", "cc18_fold0_numeric")
MANIFEST = os.path.join(REPO_ROOT, "benchmarks", "data", "cc18_manifest.json")
# nominal columns per dataset (OpenML nominal incl. integer-valued ones such as cylinder-bands plating_tank)
CAT_REGISTRY = os.path.join(REPO_ROOT, "benchmarks", "src", "distributed_spo_gbt", "params", "cat_columns.json")


def real_valued(col):
    """A nominal column of non-integer numbers (cylinder-bands caliper) gets ordinal codes like a string column."""
    v = col.dropna().to_numpy(dtype="float64")
    return bool(len(v)) and not np.all(v == np.round(v))


def encode_split(train: pd.DataFrame, test: pd.DataFrame, label: str, nominal=()):
    """Encode features jointly, impute (numeric: train mean, categorical: train mode), tokenize the label."""
    both = pd.concat([train, test], keys=["train", "test"])
    n_train = len(train)
    stats = {"n_numeric": 0, "n_bool": 0, "n_categorical_encoded": 0,
             "n_all_nan": 0, "nan_cells_imputed_train": 0,
             "nan_cells_imputed_test": 0, "categorical_columns": []}
    out = {}
    for name in both.columns:
        if name == label:
            continue
        col = both[name]
        if pd.api.types.is_bool_dtype(col):
            vals = col.astype("float32").to_numpy()
            stats["n_bool"] += 1
        elif pd.api.types.is_numeric_dtype(col) and not (name in nominal and real_valued(col)):
            vals = col.astype("float32").to_numpy()
            stats["n_numeric"] += 1
        else:
            s = col.astype("string")
            uniq = sorted(s.dropna().unique())
            codes = {v: float(i) for i, v in enumerate(uniq)}
            vals = s.map(codes).astype("float32").to_numpy(dtype="float32", na_value=np.nan)
            stats["n_categorical_encoded"] += 1
            stats["categorical_columns"].append(name)
        vals = np.asarray(vals, dtype="float32")
        nan = np.isnan(vals)
        is_cat = name in nominal or (bool(stats["categorical_columns"]) and stats["categorical_columns"][-1] == name)
        if nan.any():
            stats["nan_cells_imputed_train"] += int(nan[:n_train].sum())
            stats["nan_cells_imputed_test"] += int(nan[n_train:].sum())
            mean = float(np.nanmean(vals[:n_train])) if not nan[:n_train].all() else 0.0
            if not np.isfinite(mean):
                mean = 0.0
            if is_cat and not nan[:n_train].all():  # a mean code is a fractional value between two categories
                u, c = np.unique(vals[:n_train][~nan[:n_train]], return_counts=True)
                mean = float(u[c == c.max()].min())
                stats["categorical_nan_policy"] = "train_fold_mode"
            if nan[:n_train].all():
                stats["n_all_nan"] += 1
            vals = np.where(nan, np.float32(mean), vals).astype("float32")
        out[name] = vals
    feats = pd.DataFrame(out)
    tokens, lstats = encode_binary_label(both[label].reset_index(drop=True))
    feats[label] = tokens.to_numpy().astype("int8")
    return feats.iloc[:n_train].reset_index(drop=True), feats.iloc[n_train:].reset_index(drop=True), stats, lstats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated dataset names")
    ap.add_argument("--folds", default="0", help="'0', '0,3' or '0-9': CV folds to convert")
    ap.add_argument("--src", default=SRC_DIR, help="cc18_binary_csv directory")
    ap.add_argument("--dst", default=DST_DIR, help="output directory")
    args = ap.parse_args()
    a, _, b = args.folds.partition("-")
    folds = list(range(int(a), int(b) + 1)) if b else [int(f) for f in args.folds.split(",")]
    only = {s for s in args.only.split(",") if s}
    with open(MANIFEST) as f:
        entries = [e for e in json.load(f)["entries"] if e["status"] == "ok"]
    done = []
    for e in entries:
        name = e["dataset_name"]
        if only and name not in only:
            continue
        task_dir = os.path.join(args.src, f"task_{e['task_id']}_{name}")
        for k in folds:
            prep_fold(e, name, task_dir, k, args.dst, done)
    print(f"done: {len(done)} dataset-folds -> {args.dst}")


def prep_fold(e, name, task_dir, k, dst, done):
    src_train = os.path.join(task_dir, f"repeat0_fold{k}_sample0_train.csv")
    src_test = os.path.join(task_dir, f"repeat0_fold{k}_sample0_test.csv")
    if not (os.path.isfile(src_train) and os.path.isfile(src_test)):
        print(f"skip {name}: fold{k} CSVs missing in {task_dir}", file=sys.stderr)
        return
    label = e["label_column"]
    train = pd.read_csv(src_train)
    test = pd.read_csv(src_test)
    nominal = json.load(open(CAT_REGISTRY))["suites"]["kdd28_cc18_10fold"].get(name, {}).get("columns", [])
    tr, te, fstats, lstats = encode_split(train, test, label, set(nominal))
    for X in (tr, te):  # guard (2026-12-05): every categorical cell an integer code, never a mean
        cols = sorted(set(nominal) | set(fstats["categorical_columns"]))
        if bad := {c: int((X[c] % 1 != 0).sum()) for c in cols if c in X and (X[c] % 1 != 0).any()}:
            sys.exit(f"{name} fold{k}: non-integer categorical codes {bad}")
    out_dir = os.path.join(dst, name)
    os.makedirs(out_dir, exist_ok=True)
    tr.to_csv(os.path.join(out_dir, f"fold{k}_train.csv"), index=False, float_format="%.9g")
    te.to_csv(os.path.join(out_dir, f"fold{k}_test.csv"), index=False, float_format="%.9g")
    raw = pd.concat([pd.read_csv(p, dtype=str) for p in (src_train, src_test)], ignore_index=True)
    meta = {"dataset": name, "task_id": e["task_id"], "label_col": label,
            "rows_train": int(len(tr)), "rows_test": int(len(te)),
            "features": int(tr.shape[1] - 1), "label": lstats,
            "features_encoding": fstats, "source": {"train": src_train, "test": src_test},
            "source_fill": source_fill.summary(source_fill.detect(raw, label))}  # report only, data unchanged
    with open(os.path.join(out_dir, "meta.json" if k == 0 else f"meta_fold{k}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    done.append(name)
    print(f"{name} fold{k}: {len(tr)}x{tr.shape[1]-1} train, {len(te)} test, "
          f"cat={fstats['n_categorical_encoded']} nan_train={fstats['nan_cells_imputed_train']} "
          f"pos_rate={lstats['positive_rate']:.3f}")


if __name__ == "__main__":
    main()
