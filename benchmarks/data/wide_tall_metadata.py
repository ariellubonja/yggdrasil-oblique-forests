#!/usr/bin/env python3
"""Stream each downloaded wide-and-tall candidate once and write its metadata JSON.

Usage: wide_tall_metadata.py <raw_root> <out_dir> <name>...
Reports rows, feature count, numeric vs non-numeric columns, NaN cells, constant columns, distinct values per
column (first chunk), and the raw label distribution. No folds, no label rule applied (that is the prep step).
"""
import bz2
import glob
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CHUNK = 200_000


class Stats:
  """Per-column accumulators over feature chunks plus label accumulation."""

  def __init__(self):
    self.rows = 0
    self.cols = None
    self.numeric = {}
    self.nan = {}
    self.mn = {}
    self.mx = {}
    self.distinct_first = {}
    self.labels = []

  def add(self, X, y):
    if self.cols is None:
      self.cols = list(X.columns)
      for c in self.cols:
        self.numeric[c] = pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])
        self.nan[c] = 0
        self.mn[c], self.mx[c] = np.inf, -np.inf
      self.distinct_first = X.nunique(dropna=True).to_dict()
    na = X.isna().sum()
    for c in self.cols:
      self.nan[c] += int(na[c])
      if self.numeric[c] and not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])):
        self.numeric[c] = False
    num = [c for c in self.cols if self.numeric[c]]
    if num:
      v = X[num].astype("float64")
      lo, hi = v.min(), v.max()
      for c in num:
        if not np.isnan(lo[c]):
          self.mn[c] = min(self.mn[c], float(lo[c]))
          self.mx[c] = max(self.mx[c], float(hi[c]))
    self.rows += len(X)
    self.labels.append(pd.Series(np.asarray(y)).reset_index(drop=True))

  def summary(self):
    y = pd.concat(self.labels, ignore_index=True)
    num = [c for c in self.cols if self.numeric[c]]
    const = [c for c in num if self.mn[c] == self.mx[c] or self.nan[c] == self.rows]
    nan_cells = sum(self.nan.values())
    yd = pd.to_numeric(y, errors="coerce")
    n_lab = int(y.nunique(dropna=True))
    if yd.notna().all() and n_lab > 20:
      q = yd.quantile([0, 0.1, 0.5, 0.9, 1]).round(6).tolist()
      label = {"kind": "continuous", "distinct": n_lab, "quantiles_0_10_50_90_100": q,
               "frac_above_median": round(float((yd > yd.median()).mean()), 4)}
    else:
      vc = y.value_counts(dropna=False)
      label = {"kind": "discrete", "distinct": n_lab,
               "counts_top10": {str(k): int(v) for k, v in vc.head(10).items()},
               "majority_frac": round(float(vc.iloc[0] / len(y)), 4)}
    dist = sorted(int(self.distinct_first[c]) for c in num) or [0]
    return {
        "rows": self.rows, "features": len(self.cols), "numeric_features": len(num),
        "non_numeric_features": [c for c in self.cols if not self.numeric[c]][:50],
        "n_non_numeric": len(self.cols) - len(num),
        "nan_cells": nan_cells, "nan_frac": round(nan_cells / max(1, self.rows * len(self.cols)), 5),
        "cols_with_nan": sum(1 for c in self.cols if self.nan[c] > 0),
        "all_nan_cols": sum(1 for c in self.cols if self.nan[c] == self.rows),
        "constant_or_empty_numeric_cols": len(const),
        "distinct_first_chunk_median": dist[len(dist) // 2],
        "cols_le_5_distinct_first_chunk": sum(1 for d in dist if d <= 5),
        "label": label,
    }


# ---------- chunk readers: each yields (features DataFrame, label array) ----------

def r_parquet(path, label, drop=()):
  f = pq.ParquetFile(path)
  for b in f.iter_batches(batch_size=CHUNK):
    df = b.to_pandas()
    yield df.drop(columns=[label, *[c for c in drop if c in df.columns]]), df[label].to_numpy()


def r_csv(paths, label, drop=(), **kw):
  for p in paths:
    for df in pd.read_csv(p, chunksize=CHUNK, low_memory=False, **kw):
      yield df.drop(columns=[label, *[c for c in drop if c in df.columns]]), df[label].to_numpy()


def r_svmlight(paths, n_features):
  from sklearn.datasets import load_svmlight_file
  for p in paths:
    with open(p, "rb") as fh:
      while True:
        lines = fh.readlines(400 << 20)
        if not lines:
          break
        X, y = load_svmlight_file(io.BytesIO(b"".join(lines)), n_features=n_features, zero_based=False)
        yield pd.DataFrame(X.toarray(), columns=[f"f{i + 1}" for i in range(n_features)]), y


def _bz2_lines(path, n):
  with bz2.open(path, "rb") as fh:
    while True:
      lines = [fh.readline() for _ in range(n)]
      lines = [l for l in lines if l]
      if not lines:
        return
      yield lines


def r_pascal_ascii(dat, lab, dim):
  labs = _bz2_lines(lab, CHUNK)
  for lines in _bz2_lines(dat, CHUNK):
    X = np.loadtxt(io.BytesIO(b"".join(lines)), dtype=np.float32, ndmin=2)[:, :dim]
    yield pd.DataFrame(X, columns=[f"f{i}" for i in range(dim)]), np.array([int(l) for l in next(labs)])


def r_pascal_bytes(dat, lab, dim):
  labs = _bz2_lines(lab, CHUNK)
  with bz2.open(dat, "rb") as fh:
    while True:
      buf = fh.read(dim * CHUNK)
      if not buf:
        return
      X = np.frombuffer(buf, dtype=np.uint8).reshape(-1, dim)
      yield pd.DataFrame(X, columns=[f"f{i}" for i in range(dim)]), np.array([int(l) for l in next(labs)])


def r_pascal_dna(dat, lab):
  code = np.zeros(256, np.int8) - 1
  for i, ch in enumerate(b"ACGT"):
    code[ch] = i
  labs = _bz2_lines(lab, 1_000_000)
  for lines in _bz2_lines(dat, 1_000_000):
    X = code[np.frombuffer(b"".join(l[:200] for l in lines), dtype=np.uint8).reshape(-1, 200)]
    yield pd.DataFrame(X, columns=[f"p{i}" for i in range(200)]), np.array([int(l) for l in next(labs)])


def r_top_tagging(paths):
  """Old-pandas blosc tables: block_0 = 800 constituent 4-momenta + 4 truth cols, block_1 = (ttv, is_signal)."""
  import tables
  for p in paths:
    with tables.open_file(p) as f:
      t = f.root.table.table
      for s in range(0, t.nrows, CHUNK):
        b = t.read(s, s + CHUNK)
        yield pd.DataFrame(b["values_block_0"][:, :800]), b["values_block_1"][:, 1]


def r_labelled_files(files_and_labels, **kw):
  """One CSV per class (N-BaIoT): the file's class name is the label."""
  for p, lab in files_and_labels:
    for df in pd.read_csv(p, chunksize=CHUNK, **kw):
      yield df, np.full(len(df), lab, dtype=object)


def r_amex(root):
  """Statement rows; the default label is per customer_ID (train_labels.csv)."""
  lab = pd.read_csv(f"{root}/train_labels.csv.zip").set_index("customer_ID")["target"]
  # Read the unzipped CSV: chunked reads straight from the 7 GB zip hit 30.9 GB RSS (OOM, 2026-11-22).
  for df in pd.read_csv(f"{root}/train_data.csv", chunksize=CHUNK, low_memory=False):
    yield df.drop(columns=["customer_ID", "S_2"]), df["customer_ID"].map(lab).to_numpy()


def _has_header(p):
  with open(p) as fh:
    first = fh.readline().split(",")[-1].strip()
  try:
    float(first)
    return False
  except ValueError:
    return True


def r_kitsune(root):
  """One folder per attack: <X>_dataset.csv (115 stats) + <x>_labels.csv (label case differs for Mirai)."""
  for d in sorted(glob.glob(f"{root}/**/*_dataset.csv", recursive=True)):
    lab = [p for p in glob.glob(os.path.join(os.path.dirname(d), "*")) if p.lower().endswith("_labels.csv")][0]
    yl = pd.read_csv(lab, header=0 if _has_header(lab) else None).iloc[:, -1].to_numpy()
    off = 0
    for df in pd.read_csv(d, header=0 if _has_header(d) else None, chunksize=CHUNK):
      if df.shape[1] == 116:  # leading row-index column (Mirai)
        df = df.iloc[:, 1:]
      df.columns = range(115)
      yield df, yl[off:off + len(df)]
      off += len(df)


# ---------- registry ----------

def registry(R):
  g = lambda pat: sorted(glob.glob(f"{R}/{pat}", recursive=True))
  om = lambda i, t, drop=(): (lambda: r_parquet(f"{R}/openml_{i}/dataset_{i}.pq", t, drop))
  P = lambda n: (f"{R}/pascal_{n}/{n}_train.dat.bz2", f"{R}/pascal_{n}/{n}_train.lab.bz2")
  reg = {
      "amex": lambda: r_amex(f"{R}/amex"),
      "maps_routing": lambda: r_parquet(f"{R}/maps_routing/maps_routing.parquet", "target_log_spkm", ("timestamp",)),
      "delivery_eta": lambda: r_parquet(f"{R}/delivery_eta/delivery_eta.parquet", "delivery_eta_minutes",
                                        ("timestamp",)),
      "cooking_time": lambda: r_parquet(f"{R}/cooking_time/cooking_time.parquet", "cooking_time_minutes",
                                        ("timestamp",)),
      "tabred_weather": lambda: r_parquet(f"{R}/tabred_weather/weather.parquet", "fact_temperature",
                                          ("apply_time_rl", "fact_time")),
      "bosch": lambda: r_csv(g("bosch/train_numeric.csv*"), "Response", drop=("Id",)),
      "springleaf": lambda: r_csv(g("springleaf/train.csv*"), "target", drop=("ID",)),
      "lending_club": lambda: r_csv(g("lending_club/*.csv.gz"), "loan_status", drop=("id", "member_id", "url", "desc")),
      "mslr30k": lambda: r_svmlight(g("mslr30k/**/*.txt"), 136),
      "istella": lambda: r_svmlight(g("istella/full/*.txt"), 220),
      "mnist8m": lambda: r_svmlight(g("mnist8m/mnist8m*"), 784),
      "top_tagging": lambda: r_top_tagging(g("top_tagging/*.h5")),
      "crop_mapping": lambda: r_csv(g("crop_mapping/**/*.txt") + g("crop_mapping/**/*.csv"), "label"),
      "kitsune": lambda: r_kitsune(f"{R}/kitsune"),
      "nbaiot": lambda: r_labelled_files(  # label = benign_traffic | gafgyt_<x> | mirai_<x> (rars extracted)
          [(p, os.path.basename(p)[:-4] if "_attacks" not in p else
            os.path.basename(os.path.dirname(p)).split("_")[0] + "_" + os.path.basename(p)[:-4])
           for p in g("nbaiot/*/**/*.csv")]),
      "pascal_fd": lambda: r_pascal_bytes(*P("fd"), 900),
      "pascal_ocr": lambda: r_pascal_bytes(*P("ocr"), 1156),
      "pascal_dna": lambda: r_pascal_dna(*P("dna")),
      "openml_46858": om(46858, "isFraud", drop=("TransactionID",)),
      "openml_40517": om(40517, "class"),
      "openml_42705": om(42705, "101"),
      "openml_43121": om(43121, "target", drop=("id",)),
      "openml_41991": om(41991, "class"),
      "openml_45916": om(45916, "label"),
      "openml_23513": om(23513, "TARGET_B", drop=("TARGET_D", "CONTROLN")),
      "openml_42571": om(42571, "loss", drop=("id",)),
      "openml_46805": om(46805, "Completion_rate_for_first_time_full_time_target"),
      "openml_46856": om(46856, "target", drop=("ID",)),
      "openml_6331": om(6331, "loss", drop=("id",)),
      "openml_41039": om(41039, "class"),
      "openml_45672": om(45672, "y"),
      "openml_45668": om(45668, "y"),
  }
  for n in ("alpha", "beta", "gamma", "delta"):
    reg[f"pascal_{n}"] = (lambda n=n: r_pascal_ascii(*P(n), 500))
  reg["pascal_zeta"] = lambda: r_pascal_ascii(*P("zeta"), 2000)
  return reg


def main():
  R, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
  os.makedirs(out, exist_ok=True)
  reg = registry(R)
  for n in names:
    t0 = time.time()
    try:
      s = Stats()
      for X, y in reg[n]():
        s.add(X, y)
      res = {"name": n, **s.summary()}
    except Exception as e:  # report and continue with the next dataset
      res = {"name": n, "error": f"{type(e).__name__}: {e}"}
    res["bytes_on_disk"] = sum(os.path.getsize(p) for p in glob.glob(f"{R}/{n}/**/*", recursive=True)
                               if os.path.isfile(p))
    res["seconds"] = round(time.time() - t0, 1)
    with open(f"{out}/{n}.json", "w") as fh:
      json.dump(res, fh, indent=1)
    print(n, res.get("rows"), res.get("features"), res.get("error", ""), flush=True)


if __name__ == "__main__":
  main()
