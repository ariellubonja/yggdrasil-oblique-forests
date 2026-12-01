#!/usr/bin/env python3
"""HIGGS, SUSY, YouTube-8M (kdd28_higgs_susy_youtube8m, 2026-12-01). Pins/rules: kdd28_higgs_susy_youtube8m_manifest.json.
Runs the prep_wide_tall_candidate_folds wrapper (and so prep_wide_real_candidate_folds.build()/main()) unchanged, with
this manifest and a loader for shipped train/test CSVs. Same pinned venv as those scripts:
  python prep_higgs_susy_youtube8m_folds.py <out_dir> --raw <raw_root> [--only a,b] [--keep_src] [--sha FILE]"""
import argparse
import os
import sys

import pandas as pd

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import prep_wide_tall_candidate_folds as W  # noqa: E402  (patches P.build/outputs/encode/make_folds/to_csv)
P = W.P
P.MANIFEST = os.path.join(D, "kdd28_higgs_susy_youtube8m_manifest.json")
P.SHA = os.path.join(D, "kdd28_higgs_susy_youtube8m_manifest.sha256")


def load_shipped_csv(e, raw):
  """Train rows first, then test: a train + test file pair, or one file whose last test_tail_rows rows are the test set."""
  f = e["files"]
  if "all" in f:
    p = W.rp(f["all"])
    df = pd.read_csv(p, engine="pyarrow")
    n_train, files = len(df) - f["test_tail_rows"], [p]
  else:
    tr, te = W.rp(f["train"]), W.rp(f["test"])
    a = pd.read_csv(tr, engine="pyarrow")
    n_train, files = len(a), [tr, te]
    df = pd.concat([a, pd.read_csv(te, engine="pyarrow")], ignore_index=True)
    del a
  y = df.pop(e["target"])
  return df.drop(columns=e["drop_columns"]), y, n_train, files


P.LOADERS["shipped_csv"] = load_shipped_csv


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("out_dir")
  ap.add_argument("--raw", required=True, help="dir holding HIGGS_with_header.csv, SUSY_with_header.csv, youtube8m/")
  ap.add_argument("--only", default="")
  ap.add_argument("--keep_src", action="store_true", help="keep src/<name>/train_nan.csv (default: removed after the folds)")
  ap.add_argument("--sha", default="", help="hash file to check/record instead of the manifest's (parallel builds, merge after)")
  a = ap.parse_args()
  W.RAW, W.KEEP_SRC = os.path.abspath(a.raw) + os.sep, a.keep_src
  if a.sha:
    P.SHA = os.path.abspath(a.sha)
  sys.argv = [sys.argv[0], a.out_dir] + (["--only", a.only] if a.only else [])
  P.main()


if __name__ == "__main__":
  main()
