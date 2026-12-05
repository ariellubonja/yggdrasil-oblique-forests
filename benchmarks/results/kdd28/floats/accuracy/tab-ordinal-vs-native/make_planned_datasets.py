#!/usr/bin/env python3
"""Writes derived/planned_datasets.json: the tab:ordinal-vs-native placeholder rows (make_ordinal_vs_native_table.py), every
classification set of params/cat_columns.json outside the SPAA paper eval, with its group, fold count and shape.
Shapes: TabArena dataset_properties.csv, CC18 the fold-0 prep report, wide dataset eval its manifest, candidates their
prep meta.json (--meta_root, as build_cat_columns.py). Run from the repo root:
  python3 benchmarks/results/kdd28/floats/accuracy/tab-ordinal-vs-native/make_planned_datasets.py --meta_root ariel_notes/results"""
import argparse
import collections
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 6))
PARAMS = os.path.join(REPO, "benchmarks/src/distributed_spo_gbt/params")
GROUP = {"kdd28_tabarena_multiclass": "TabArena multiclass", "kdd28_cc18_10fold": "CC18", "kdd28_wide_datasets": "Wide dataset eval",
         "kdd28_wide_tall_candidates": "Wide-tall candidates", "kdd28_beyondarena_candidates": "BeyondArena candidates",
         "kdd28_wide_real_candidates": "Wide-real candidates"}
DROP = {"pascal_dna": "user 2026-12-04: huge cost, looks synthetic"}  # sets the table leaves out
CC18_REPORT = "2026-10-28_column_replication/data_cc18_fold0/prep_report.csv"
META = ["2026-11-23_wide_tall_candidates_spo_vs_aa_hao/box/data_build_meta/*/folds/*/meta.json",
        "2026-11-30_beyondarena_candidates_spo_vs_aa_hao/box/data/build/*/folds/*/meta.json",
        "2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao/box/data/folds_meta/*/meta.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta_root", required=True)
    a = ap.parse_args()
    reg = json.load(open(os.path.join(PARAMS, "cat_columns.json")))["suites"]
    db = json.load(open(os.path.join(PARAMS, "eval_suites.json")))["suites"]
    props = {r["dataset"]: r for r in csv.DictReader(open(os.path.join(REPO, "benchmarks/data/dataset_properties/dataset_properties.csv")))}
    cc = {r["dataset"].split("_", 2)[2]: r for r in csv.DictReader(open(os.path.join(a.meta_root, CC18_REPORT)))}
    wide = {e["name"]: e for e in json.load(open(os.path.join(REPO, "benchmarks/data/kdd28_wide_datasets_manifest.json")))["datasets"]}
    metas = {}
    for pat in META:
        for f in glob.glob(os.path.join(a.meta_root, pat)):
            m = json.load(open(f))
            metas[m["dataset"]] = (m, os.path.relpath(f, REPO))
    measured, out, skipped = set(reg["kdd28_tabarena33"]), collections.OrderedDict(), []
    for s, g in GROUP.items():
        for d, v in reg[s].items():
            if v["task"] != "classification":
                continue
            if d in DROP:
                skipped.append(f"{d} ({DROP[d]})")
                continue
            name = f"{d} ({g})" if d in measured else d  # a name the SPAA paper eval already shows gets its block's tag
            if s == "kdd28_tabarena_multiclass":
                rows, feats, src = props[d]["n_rows"], props[d]["n_features"], "benchmarks/data/dataset_properties/dataset_properties.csv"
            elif s == "kdd28_cc18_10fold":
                r = cc[d]
                rows, feats, src = int(r["rows_train"]) + int(r["rows_test"]), r["F"], os.path.join("ariel_notes/results", CC18_REPORT)
            elif s == "kdd28_wide_datasets":
                rows, feats, src = wide[d]["expected_rows"], wide[d]["expected_features"], "benchmarks/data/kdd28_wide_datasets_manifest.json"
            else:
                m, f = metas[d]
                rows, feats, src = m["rows"], m["features"], f
            out[name] = {"group": g, "eval_suite": s, **({"dataset": d} if name != d else {}), "rows": int(rows), "features": int(feats), "categorical": len(v["columns"]),
                      "folds": len(db[s]["datasets"][d]), "shape_source": src + "; categorical = params/cat_columns.json"}
    doc = {"_doc": "tab:ordinal-vs-native rows not run yet: the classification (binary, majority-vs-rest multiclass) sets of "
                   "params/cat_columns.json outside the SPAA paper eval. Gray 0/n rows until their cells land in an inputs.txt "
                   "results.csv. Regression sets (cathandling_*_reg tables) are left out: the table reports AUC. A name the SPAA "
                   "paper eval already shows is tagged with its block, e.g. \"bank-marketing (CC18)\", with \"dataset\" = the suite name. "
                   "Left out: " + ", ".join(skipped) + ". Written by make_planned_datasets.py.",
           "datasets": out}
    path = os.path.join(HERE, "derived", "planned_datasets.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"{path}: {len(out)} planned rows, {len(skipped)} left out ({', '.join(skipped)})")


if __name__ == "__main__":
    main()
