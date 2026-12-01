#!/usr/bin/env python3
"""BeyondArena candidates (kdd28_beyondarena_candidates, 2026-11-30). Pins/rules: kdd28_beyondarena_candidates_manifest.json.
Runs the prep_wide_tall_candidate_folds wrapper (and so prep_wide_real_candidate_folds.build()/main()) unchanged, with
this manifest and a loader for the pinned Hugging Face parquet files. Same pinned venv as those scripts:
  python prep_beyondarena_candidate_folds.py <out_dir> [--only a,b] [--keep_src] [--sha FILE]"""
import argparse
import json
import os
import sys

import pandas as pd

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import prep_wide_tall_candidate_folds as W  # noqa: E402  (patches P.build/outputs/encode/make_folds/to_csv)
P = W.P
P.MANIFEST = os.path.join(D, "kdd28_beyondarena_candidates_manifest.json")
P.SHA = os.path.join(D, "kdd28_beyondarena_candidates_manifest.sha256")
HF = "https://huggingface.co/datasets/TabArena/BeyondArena/resolve"


def load_beyondarena(e, raw):
  """Parquet pinned by HF revision + LFS sha256. shipped: rows of split repeat 0 fold 0, train first then test."""
  pq = P.fetch(f"{HF}/{e['hf_revision']}/{e['parquet']}", os.path.join(raw, "dataset.parquet"))
  h = P.sha256(pq)
  if h != e["parquet_sha256"]:
    sys.exit(f"{e['name']}: parquet sha256 {h} != manifest {e['parquet_sha256']}")
  df = pd.read_parquet(pq)
  files = [pq]
  n_train = None
  if e["folds"] == "shipped":
    em = P.fetch(f"{HF}/{e['hf_revision']}/{e['experiment_metadata']}", os.path.join(raw, "experiment_metadata.json"))
    tr, te = json.load(open(em))["splits"]["0"]["0"]
    if set(tr) & set(te):
      sys.exit(f"{e['name']}: split repeat 0 fold 0 has rows in both train and test")
    df = pd.concat([df.iloc[tr], df.iloc[te]], ignore_index=True)
    n_train, files = len(tr), files + [em]
  y = df[e["target"]]
  return df.drop(columns=[e["target"]] + e["drop_columns"]), y, n_train, files


P.LOADERS["beyondarena"] = load_beyondarena


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("out_dir")
  ap.add_argument("--only", default="")
  ap.add_argument("--keep_src", action="store_true", help="keep src/<name>/train_nan.csv (default: removed after the folds)")
  ap.add_argument("--sha", default="", help="hash file to check/record instead of the manifest's (parallel builds, merge after)")
  a = ap.parse_args()
  W.RAW, W.KEEP_SRC = os.path.join(os.path.abspath(a.out_dir), "raw") + os.sep, a.keep_src
  if a.sha:
    P.SHA = os.path.abspath(a.sha)
  sys.argv = [sys.argv[0], a.out_dir] + (["--only", a.only] if a.only else [])
  P.main()


if __name__ == "__main__":
  main()
