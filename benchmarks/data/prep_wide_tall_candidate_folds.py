#!/usr/bin/env python3
"""Wide-and-tall candidates (kdd28_wide_tall_candidates, 2026-11-23). Pins/rules: kdd28_wide_tall_candidates_manifest.json.
Runs prep_wide_real_candidate_folds.build() and main() unchanged, with this manifest, loaders for the raw files of
download_wide_tall_candidates.sh, and a "chrono" fold protocol (timestamp-sorted 80/20). Same pinned venv as that script:
  python prep_wide_tall_candidate_folds.py <out_dir> --raw <raw_root> [--only a,b] [--keep_src]
Raw files are read from <raw_root> (OpenML parquet copied into <out_dir>/raw/<name>/ and pin-checked as before)."""
import argparse
import bz2
import glob
import io
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import prep_wide_real_candidate_folds as P  # noqa: E402

P.MANIFEST = os.path.join(D, "kdd28_wide_tall_candidates_manifest.json")
P.SHA = os.path.join(D, "kdd28_wide_tall_candidates_manifest.sha256")
RAW = ""
CHUNK = 1_000_000


def rp(rel):
  p = os.path.join(RAW, rel)
  if not os.path.isfile(p):
    sys.exit(f"missing raw file {p} (run download_wide_tall_candidates.sh)")
  return p


def as_list(v):
  return v if isinstance(v, list) else [v]


def load_openml_local(e, raw):
  """Copy the parquet fetched by the download script, then the unchanged pin + shape checks."""
  dst = os.path.join(raw, f"dataset_{e['openml_data_id']}.pq")
  src = os.path.join(RAW, f"openml_{e['openml_data_id']}", f"dataset_{e['openml_data_id']}.pq")
  if not os.path.isfile(dst) and os.path.isfile(src):
    shutil.copyfile(src, dst)
  return P.load_openml(e, raw)


def load_tabred_full(e, raw):
  p = rp(e["file"])
  df = pd.read_parquet(p)
  df = df.sort_values(e["time_column"], kind="stable").reset_index(drop=True)
  y = df[e["target"]].astype("float64")
  X = df.drop(columns=[e["target"]] + e["drop_columns"])
  return X, y, e["expected_rows"]["train"], [p]


def _labels(p):
  with bz2.open(p, "rt") as fh:
    return np.array([int(l) for l in fh if l.strip()], dtype=np.int64)


def load_pascal_bytes(e, raw):
  dat, lab = (rp(f) for f in e["files"])
  with bz2.open(dat, "rb") as fh:
    X = np.frombuffer(fh.read(), dtype=np.uint8).reshape(-1, e["dim"])
  cols = [f"f{j:04d}" for j in range(e["dim"])]
  return pd.DataFrame(X, columns=cols), pd.Series(_labels(lab), name="label"), None, [dat, lab]


def load_pascal_ascii(e, raw):
  dat, lab = (rp(f) for f in e["files"])
  parts = []
  with bz2.open(dat, "rb") as fh:
    while True:
      lines = fh.readlines(1 << 28)
      if not lines:
        break
      parts.append(np.loadtxt(io.BytesIO(b"".join(lines)), dtype=np.float32, ndmin=2))
  X = np.vstack(parts)[:, :e["dim"]]
  cols = [f"f{j:04d}" for j in range(e["dim"])]
  return pd.DataFrame(X, columns=cols), pd.Series(_labels(lab), name="label"), None, [dat, lab]


def load_pascal_dna(e, raw):
  dat, lab = (rp(f) for f in e["files"])
  code = np.full(256, -1, np.int8)
  for i, ch in enumerate(b"ACGT"):  # sorted letters -> 0..3, the ordinal rule
    code[ch] = i
  with bz2.open(dat, "rb") as fh:
    b = np.frombuffer(fh.read(), dtype=np.uint8).reshape(-1, 201)  # 200 symbols + newline
  if not (b[:, 200] == ord("\n")).all():
    sys.exit("pascal_dna: rows are not 200 symbols + newline")
  X = code[b[:, :200]]
  if (X < 0).any():
    sys.exit("pascal_dna: symbol outside ACGT")
  return pd.DataFrame(X, columns=[f"p{j:03d}" for j in range(200)]), pd.Series(_labels(lab), name="label"), None, [dat, lab]


def _has_header(p):
  with open(p) as fh:
    tok = fh.readline().split(",")[-1].strip().strip('"')
  try:
    float(tok)
    return False
  except ValueError:
    return True


def load_kitsune(e, raw):
  Xs, ys, files = [], [], []
  for d in sorted(glob.glob(os.path.join(RAW, e["dir"], "*", "*_dataset.csv"))):
    lab = [p for p in glob.glob(os.path.join(os.path.dirname(d), "*")) if p.lower().endswith("_labels.csv")]
    if len(lab) != 1:
      sys.exit(f"kitsune: {d}: expected one labels file, got {lab}")
    X = pd.read_csv(d, header=0 if _has_header(d) else None, dtype=np.float64, engine="pyarrow")
    if X.shape[1] == 116:  # Mirai: leading row-index column
      X = X.iloc[:, 1:]
    if X.shape[1] != 115:
      sys.exit(f"kitsune: {d}: {X.shape[1]} columns")
    y = pd.read_csv(lab[0], header=0 if _has_header(lab[0]) else None).iloc[:, -1].to_numpy()
    if len(y) != len(X):
      sys.exit(f"kitsune: {d}: {len(X)} rows vs {len(y)} labels")
    X.columns = [f"f{j:03d}" for j in range(115)]
    Xs.append(X.astype(np.float32))
    ys.append(y.astype(np.int64))
    files += [d, lab[0]]
  return pd.concat(Xs, ignore_index=True), pd.Series(np.concatenate(ys), name="label"), None, files


def load_nbaiot(e, raw):
  Xs, ys, files, cols = [], [], [], None
  for dev in sorted(glob.glob(os.path.join(RAW, e["dir"], "*", ""))):
    for p in sorted(glob.glob(os.path.join(dev, "**", "*.csv"), recursive=True)):
      rel = os.path.relpath(p, dev)
      lab = rel[:-4] if os.sep not in rel else rel.split("_attacks" + os.sep)[0] + "_" + os.path.basename(rel)[:-4]
      X = pd.read_csv(p, dtype=np.float64, engine="pyarrow")
      if cols is None:
        cols = list(X.columns)
      if list(X.columns) != cols or X.shape[1] != 115:
        sys.exit(f"nbaiot: {p}: column mismatch")
      Xs.append(X.astype(np.float32))
      ys.append(np.full(len(X), lab, dtype=object))
      files.append(p)
  return pd.concat(Xs, ignore_index=True), pd.Series(np.concatenate(ys), name="label"), None, files


def _svmlight(paths, dim):
  from sklearn.datasets import load_svmlight_file
  Xs, ys = [], []
  for p in paths:
    with open(p, "rb") as fh:
      while True:
        lines = fh.readlines(1 << 29)
        if not lines:
          break
        X, y = load_svmlight_file(io.BytesIO(b"".join(lines)), n_features=dim, zero_based=False, dtype=np.float64)
        X = X.toarray()
        X[X >= 1.79e308] = np.nan  # Istella's DBL_MAX = missing
        Xs.append(X.astype(np.float32))
        ys.append(y.astype(np.int64))
  return np.vstack(Xs), np.concatenate(ys)


def load_svmlight(e, raw):
  tr = [rp(f) for f in as_list(e["files"]["train"])]
  te = [rp(f) for f in as_list(e["files"]["test"])]
  Xtr, ytr = _svmlight(tr, e["dim"])
  Xte, yte = _svmlight(te, e["dim"])
  X = pd.DataFrame(np.vstack([Xtr, Xte]), columns=[f"f{j + 1:03d}" for j in range(e["dim"])])
  return X, pd.Series(np.concatenate([ytr, yte]), name="label"), len(ytr), tr + te


def _top(p):
  import tables
  with tables.open_file(p) as f:
    t = f.root.table.table.read()
  b0, b1 = t["values_block_0"], t["values_block_1"]
  if b0.shape[1] != 804 or b1.shape[1] != 2:
    sys.exit(f"top_tagging: {p}: blocks {b0.shape} {b1.shape}")
  return b0[:, :800], b1[:, 1]  # block_0 = E/PX/PY/PZ_0..199 + truth 4-vector, block_1 = (ttv, is_signal_new)


def load_top_tagging(e, raw):
  tr = [rp(f) for f in as_list(e["files"]["train"])]
  te = [rp(f) for f in as_list(e["files"]["test"])]
  parts = [_top(p) for p in tr + te]
  cols = [f"{k}_{i}" for i in range(200) for k in ("E", "PX", "PY", "PZ")]
  X = pd.DataFrame(np.vstack([a for a, _ in parts]), columns=cols)
  y = pd.Series(np.concatenate([b for _, b in parts]).astype(np.int64), name="label")
  return X, y, sum(len(b) for _, b in parts[:len(tr)]), tr + te


def load_bosch(e, raw):
  files = [rp(f) for f in e["files"]]
  num = pd.read_csv(files[0], engine="pyarrow")
  y = num.pop("Response")
  parts = [num]
  for p in files[1:]:
    part = pd.read_csv(p, engine="pyarrow", dtype=str) if "categorical" in p else pd.read_csv(p, engine="pyarrow")
    if not (part["Id"].astype(np.int64).to_numpy() == num["Id"].to_numpy()).all():
      sys.exit(f"bosch: {p}: Id order differs from train_numeric")
    parts.append(part.drop(columns=["Id"]))
  X = pd.concat(parts, axis=1)
  return X.drop(columns=e["drop_columns"]), y, None, files


def load_amex(e, raw):
  dat, lab = (rp(f) for f in e["files"])
  df = pd.read_csv(dat, engine="pyarrow")
  df["S_2"] = pd.to_datetime(df["S_2"])
  last = df.sort_values(["customer_ID", "S_2"], kind="stable").groupby("customer_ID", sort=True).tail(1)
  labels = pd.read_csv(lab).set_index("customer_ID")["target"]
  y = last["customer_ID"].map(labels)
  if y.isna().any():
    sys.exit("amex: customer without label")
  return last.drop(columns=e["drop_columns"]).reset_index(drop=True), y.reset_index(drop=True), None, [dat, lab]


def load_csv(e, raw):
  files = [rp(f) for f in e["files"]]
  df = pd.concat([pd.read_csv(p, low_memory=False) for p in files], ignore_index=True)
  return df.drop(columns=[e["target"]] + e["drop_columns"]), df[e["target"]], None, files


P.LOADERS.update({"openml": load_openml_local, "tabred_full": load_tabred_full, "pascal_bytes": load_pascal_bytes,
                  "pascal_ascii": load_pascal_ascii, "pascal_dna": load_pascal_dna, "kitsune": load_kitsune,
                  "nbaiot": load_nbaiot, "svmlight": load_svmlight, "top_tagging": load_top_tagging, "bosch": load_bosch,
                  "amex": load_amex, "csv": load_csv})

_orig_build, _orig_outputs = P.build, P.outputs
KEEP_SRC = False


def build(e, out):
  """build() unchanged, then: chrono protocol text, raw file list relative to <raw_root>, src CSV removed (disk)."""
  meta, raw_files = _orig_build(e, out)
  if e["folds"] == "chrono":
    n_tr = e["expected_rows"]["train"]
    meta["folds"] = (f"chrono: rows sorted by {e['time_column']} (stable), first {n_tr} train / "
                     f"{meta['rows'] - n_tr} test (80/20), one holdout fold k=0")
    json.dump(meta, open(os.path.join(out, "folds", e["name"], "meta.json"), "w"), indent=1)
  if not KEEP_SRC:
    for f in glob.glob(os.path.join(out, "src", e["name"], "*.csv")):
      os.remove(f)
  return meta, raw_files


def outputs(e, out, raw_files):
  """Hash keys as in prep_wide_real_candidate_folds, one fold for shipped and chrono, raw keys relative to <raw_root>."""
  name, fdir = e["name"], os.path.join(out, "folds", e["name"])
  k = 1 if e["folds"] in ("shipped", "chrono") else 5
  files = {f"raw/{name}/" + (os.path.relpath(p, RAW) if p.startswith(RAW) else os.path.basename(p)): p for p in raw_files}
  files |= {f"folds/{name}/fold{i}_{s}.csv": os.path.join(fdir, f"fold{i}_{s}.csv") for i in range(k) for s in ("train", "test")}
  return files


P.build, P.outputs = build, outputs

_orig_encode, _orig_make_folds = P.encode_features_keep_nan, P.make_folds
_CAT = {}


def encode_features_keep_nan(X):
  """Unchanged encoding, plus the categorical columns (string dtype, the ordinal-code ones) and those with NaN."""
  feats = _orig_encode(X)
  cat = [c for c in X.columns if not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])
                                      or pd.api.types.is_datetime64_any_dtype(X[c]))]
  _CAT.update(categorical=cat, categorical_with_nan=[c for c in cat if feats[c].isna().any()])
  return feats


def make_folds(name, train_csv, *a, **kw):
  """Write categorical_columns.json (as make_train_nan.write_categorical_columns, only when a categorical column has
  NaN), so run_suite.make_folds fills those NaN with the training-fold most frequent category (2026-11-29 rule)."""
  if _CAT.get("categorical_with_nan"):
    with open(os.path.join(os.path.dirname(train_csv), "categorical_columns.json"), "w") as f:
      json.dump(_CAT, f, indent=1)
    print(f"  {name}: {len(_CAT['categorical_with_nan'])} of {len(_CAT['categorical'])} categorical columns have NaN "
          "-> categorical_columns.json (training-fold mode)", flush=True)
  return _orig_make_folds(name, train_csv, *a, **kw)


P.encode_features_keep_nan, P.make_folds = encode_features_keep_nan, make_folds

_orig_to_csv = pd.DataFrame.to_csv
_PAR = {"df": None}


def _write_slice(args):
  lo, hi, path, first, kw = args
  _orig_to_csv(_PAR["df"].iloc[lo:hi], path, header=first and kw.pop("header", True), **kw)
  return path


def par_to_csv(self, path_or_buf=None, **kw):
  """DataFrame.to_csv for large frames: row slices formatted by forked workers with the same arguments, then
  concatenated. Rows format independently, so the bytes equal one to_csv call (checked against recorded sha256)."""
  if not isinstance(path_or_buf, str) or self.size < 50_000_000 or kw.get("mode", "w") != "w":
    return _orig_to_csv(self, path_or_buf, **kw)
  import multiprocessing as mp
  n = min(64, os.cpu_count() or 1)
  bounds = np.linspace(0, len(self), n + 1).astype(int)
  parts = [f"{path_or_buf}.part{i:03d}" for i in range(n)]
  _PAR["df"] = self
  with mp.get_context("fork").Pool(n) as pool:
    pool.map(_write_slice, [(bounds[i], bounds[i + 1], parts[i], i == 0, dict(kw)) for i in range(n)])
  _PAR["df"] = None
  with open(path_or_buf, "wb") as out:
    for p in parts:
      with open(p, "rb") as f:
        shutil.copyfileobj(f, out, 1 << 24)
      os.remove(p)


pd.DataFrame.to_csv = par_to_csv


def main():
  global RAW, KEEP_SRC
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("out_dir")
  ap.add_argument("--raw", required=True, help="raw_root of download_wide_tall_candidates.sh")
  ap.add_argument("--only", default="")
  ap.add_argument("--keep_src", action="store_true", help="keep src/<name>/train_nan.csv (default: removed after the folds)")
  ap.add_argument("--sha", default="", help="hash file to check/record instead of the manifest's (parallel builds, merge after)")
  a = ap.parse_args()
  RAW, KEEP_SRC = os.path.abspath(a.raw) + os.sep, a.keep_src
  if a.sha:
    P.SHA = os.path.abspath(a.sha)
  sys.argv = [sys.argv[0], a.out_dir] + (["--only", a.only] if a.only else [])
  P.main()


if __name__ == "__main__":
  main()
