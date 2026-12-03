#!/usr/bin/env python3
"""Categorical feature columns of every dataset with categoricals, per eval suite -> params/cat_columns.json, the
--categorical_columns lists of the cathandling tables (tab:ordinal-vs-native, run_kdd28_ydf_ec2.py).

Rule (one for all suites): a feature is categorical when (a) the suite's prep turns it into ordinal codes
(string / category / object dtype in the raw source, or a loader that codes symbols, pascal_dna), (b) it is bool, or
(c) the source declares it nominal: TabArena info.json is_categorical, OpenML /data/features string, or nominal with
integer or text values (a nominal of real values such as cylinder-bands caliper 0.2 stays numeric: the folds keep the
reals), TabReD cat_*. Never the label: the manifest target and the fold label column are dropped. Datetime columns
(epoch seconds) count as numeric. Names are the source names, which the preps keep as the
fold-file header. Absent suites: those with no categorical dataset (trunks, HIGGS/SUSY/YouTube-8M), union suites
(kdd28_spo_advantage, *_selected: their members are listed), and kdd28_cc18_fold0 (fold 0 of the kdd28_cc18_10fold
datasets, the column-replication protocol, no cathandling table).

Sources: TabArena benchmarks/data/tabarena/<name>/ (download_tabarena_datasets.py), TabReD the HF mirror's
train_full.csv header (ranged GET, cached in --cache), CC18 benchmarks/data/cc18_binary_csv + OpenML features,
wide dataset eval OpenML features, wide-tall / BeyondArena / wide-real candidates the preps' meta.json
(categorical_columns, --meta_root) + OpenML features or the pinned parquet's bool columns.
  python3 benchmarks/data/build_cat_columns.py --meta_root ariel_notes/results [--check_folds suite=root,...]
--check_folds: every listed column must be in the fold files' header (fold roots may hold {dataset})."""
import argparse
import glob
import json
import os
import subprocess
import sys

import pandas as pd

D = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(D))
PARAMS = os.path.join(REPO, "benchmarks/src/distributed_spo_gbt/params")
OUT = os.path.join(PARAMS, "cat_columns.json")
HF_TABRED = "https://huggingface.co/datasets/danil-e/harbor-datasets-tabred/resolve/main/datasets/tabred-real/{n}/environment/data/train_full.csv"
OPENML = "https://www.openml.org/api/v1/json/data/features/{id}"
TABRED_FULL = {"maps_routing_full": "maps-routing", "delivery_eta_full": "delivery-eta", "cooking_time_full": "cooking-time",
               "weather_full": "weather"}  # wide-tall *_full sets = TabReD train_full.csv (load_tabred_full)
CANDIDATE_META = {  # suite -> meta.json glob under --meta_root (prep_wide_real_candidate_folds.py writes them)
    "kdd28_wide_tall_candidates": "2026-11-23_wide_tall_candidates_spo_vs_aa_hao/box/data_build_meta/*/folds/*/meta.json",
    "kdd28_beyondarena_candidates": "2026-11-30_beyondarena_candidates_spo_vs_aa_hao/box/data/build/*/folds/*/meta.json",
    "kdd28_wide_real_candidates": "2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao/box/data/folds_meta/*/meta.json"}
MANIFESTS = {"kdd28_wide_tall_candidates": "kdd28_wide_tall_candidates_manifest.json",
             "kdd28_beyondarena_candidates": "kdd28_beyondarena_candidates_manifest.json",
             "kdd28_wide_real_candidates": "kdd28_wide_real_candidates_manifest.json",
             "kdd28_wide_datasets": "kdd28_wide_datasets_manifest.json"}


def curl(url, out, rng=None):
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["curl", "-sfL", "-m", "300", *(["-r", rng] if rng else []), "-o", out + ".part", url], check=True)
        os.replace(out + ".part", out)
    return out


def dtype_cats(X):
    """(a) + (b): ordinal-coded (not numeric, bool or datetime) and bool columns, in column order."""
    return [c for c in X.columns if pd.api.types.is_bool_dtype(X[c]) or not (
        pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_datetime64_any_dtype(X[c]))]


def _int_or_text(vals):
    """True unless some nominal value is a non-integer number (a real-valued "nominal" the folds keep as reals)."""
    for v in vals:
        try:
            if not float(v).is_integer():
                return False
        except ValueError:
            pass
    return True


def openml_nominal(data_id, cache, drop=()):
    """(c) OpenML string features and nominal ones with integer or text values, minus target, ignored, row-id, the
    label and the manifest's dropped / target columns (OpenML may leave a target unflagged, sylva_agnostic 'label')."""
    f = json.load(open(curl(OPENML.format(id=data_id), os.path.join(cache, f"openml_features_{data_id}.json"))))
    return [x["name"] for x in f["data_features"]["feature"] if (x["data_type"] == "string" or (
            x["data_type"] == "nominal" and _int_or_text(x.get("nominal_value", []))))
            and x["is_target"] == "false" and x["is_ignore"] == "false" and x["is_row_identifier"] == "false"
            and x["name"] not in set(drop) | {"label"}]


def tabred_cats(name, cache):
    """(c) cat_* columns of the TabReD train_full.csv header (first 256 KiB, ranged GET)."""
    head = curl(HF_TABRED.format(n=name), os.path.join(cache, f"tabred_{name}_head.csv"), "0-262143")
    cols = open(head).readline().strip().split(",")
    if "target" not in cols:
        sys.exit(f"{name}: no full header in the first 256 KiB of train_full.csv")
    return [c for c in cols if c.startswith("cat_")]


def tabarena(name):
    d = os.path.join(D, "tabarena", name)
    if not os.path.exists(os.path.join(d, "data.parquet")):
        subprocess.run([sys.executable, os.path.join(D, "download_tabarena_datasets.py"), name], check=True)
    info = json.load(open(os.path.join(d, "info.json")))
    X = pd.read_parquet(os.path.join(d, "data.parquet")).drop(columns=[info["target_feature"]])
    flagged = {c for c in X.columns if info["columns"].get(c, {}).get("is_categorical", False)}
    return [c for c in X.columns if c in flagged or c in set(dtype_cats(X))]


def as_list(v):
    return [] if v is None else v if isinstance(v, list) else [v]


def union(*lists):
    out = []
    for xs in lists:
        out += [x for x in xs if x not in out]
    return out


def build(meta_root, cache):
    db = json.load(open(os.path.join(PARAMS, "eval_suites.json")))["suites"]
    arena = {e["dataset_name"] for e in json.load(open(os.path.join(D, "tabarena_binary_manifest.json")))["entries"]}
    arena |= set(pd.read_csv(os.path.join(D, "tabarena/_meta/curated_tabarena_dataset_metadata.csv")).dataset_name)
    suites = {}

    def put(suite, ds, cols, task, source):
        if cols:
            suites.setdefault(suite, {})[ds] = {"columns": cols, "task": task, "source": source}

    for suite, task in (("kdd28_tabarena33", "classification"), ("kdd28_tabarena_multiclass", "classification"),
                        ("kdd28_regression", "regression")):
        for ds in db[suite]["datasets"]:
            if ds in arena:
                put(suite, ds, tabarena(ds), task, "TabArena info.json is_categorical + parquet dtypes")
            else:
                put(suite, ds, tabred_cats(ds, cache), task, "TabReD train_full.csv cat_*")
    cc = {e["folder_name"]: e for e in json.load(open(os.path.join(D, "cc18_manifest.json")))["entries"]}
    for ds in db["kdd28_cc18_10fold"]["datasets"]:
        e = cc[ds]
        raw = os.path.join(D, "cc18_binary_csv", f"task_{e['task_id']}_{ds}", "repeat0_fold0_sample0_train.csv")
        X = pd.read_csv(raw).drop(columns=[e["label_column"]])  # prep_cc18_fold0.py reads the CSVs the same way
        put("kdd28_cc18_10fold", ds, union(dtype_cats(X), openml_nominal(e["dataset_id"], cache, [e["label_column"]])),
            "classification",
            "cc18_binary_csv dtypes + OpenML features")
    for e in json.load(open(os.path.join(D, MANIFESTS["kdd28_wide_datasets"])))["datasets"]:
        if "openml_data_id" in e:
            put("kdd28_wide_datasets", e["name"], openml_nominal(e["openml_data_id"], cache, e.get("drop_columns", []) + [e["target"]]),
                "classification", "OpenML features")
    for suite, pat in CANDIDATE_META.items():
        man = {e["name"]: e for e in json.load(open(os.path.join(D, MANIFESTS[suite])))["datasets"]}
        metas = {m["dataset"]: m for m in (json.load(open(f)) for f in glob.glob(os.path.join(meta_root, pat)))}
        for ds in db[suite]["datasets"]:
            if ds not in metas:
                sys.exit(f"{suite}: no meta.json for {ds} under {meta_root}")
            m, e, src = metas[ds], man[ds], ["meta.json categorical_columns"]
            cols = list(m["categorical_columns"])
            if e["source"] == "openml":
                cols, _ = union(cols, openml_nominal(e["openml_data_id"], cache, e.get("drop_columns", []) + as_list(e.get("target")))), \
                    src.append("OpenML features")
            if e["source"] == "tabred_full":
                cols, _ = union(cols, tabred_cats(TABRED_FULL[ds], cache)), src.append("TabReD cat_*")
            if e["source"] == "pascal_dna":  # the loader codes A,C,G,T -> 0..3 (load_pascal_dna)
                cols, _ = [f"p{j:03d}" for j in range(200)], src.append("loader-coded nucleotides")
            if m.get("bool_columns"):  # meta.json counts bool columns, the pinned parquet names them
                pq = curl(f"https://huggingface.co/datasets/TabArena/BeyondArena/resolve/{e['hf_revision']}/{e['parquet']}",
                          os.path.join(cache, f"beyondarena_{ds}.parquet"))
                X = pd.read_parquet(pq).drop(columns=[e["target"]] + e["drop_columns"])
                b = [c for c in X.columns if pd.api.types.is_bool_dtype(X[c])]
                if len(b) != m["bool_columns"]:
                    sys.exit(f"{ds}: parquet has {len(b)} bool columns, meta.json {m['bool_columns']}")
                cols, _ = union(cols, b), src.append("parquet bool columns")
            cols = [c for c in cols if c not in set(as_list(e.get("target"))) | {"label"}]  # never the label
            put(suite, ds, cols, "regression" if m["task"] == "regression" else "classification", " + ".join(src))
    return suites


def check_folds(suites, specs):
    db = json.load(open(os.path.join(PARAMS, "eval_suites.json")))["suites"]
    for spec in [s for s in specs.split(",") if s]:
        suite, root = spec.split("=", 1)
        files = db[suite]["files"]
        for ds, v in suites[suite].items():
            k = db[suite]["datasets"][ds][0]
            p = os.path.join(root.format(dataset=ds), files["train"].format(dataset=ds, fold=k))
            hdr = open(p).readline().strip().split(",")
            if miss := [c for c in v["columns"] if c not in hdr]:
                sys.exit(f"{suite}/{ds}: {len(miss)} columns not in {p}: {miss[:5]}")
        print(f"check_folds {suite}: {len(suites[suite])} datasets, every column in the fold header")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta_root", required=True, help="dir holding the candidate runs' mirrored meta.json (CANDIDATE_META)")
    ap.add_argument("--cache", default=os.path.join(D, "cat_columns_cache"), help="downloaded headers / feature lists")
    ap.add_argument("--check_folds", default="", help="suite=fold_root,...: columns must be in the fold header")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    suites = build(a.meta_root, a.cache)
    check_folds(suites, a.check_folds)
    doc = {"_doc": "Categorical feature columns per eval suite and dataset (benchmarks/data/build_cat_columns.py, rule in its "
                   "docstring). Read by run_kdd28_ydf_ec2.py cathandling* tables and transforms.py apply. Regenerate, never hand-edit.",
           "suites": suites}
    with open(a.out + ".part", "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    os.replace(a.out + ".part", a.out)
    for s, v in suites.items():
        print(f"{s}: {len(v)} datasets with categoricals ({sum(x['task'] == 'regression' for x in v.values())} regression)")


if __name__ == "__main__":
    main()
