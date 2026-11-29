#!/usr/bin/env python3
"""Detect missing values the data source already filled in (before our prep), per numeric column. Report only.

Two rules on the column's CSV text (the text is the value grid: its decimal places):
  mean_offgrid    >= 2 cells hold v, v equals mean(other cells) at v's printed precision, and v prints more decimals
                  than the column's grid (99th percentile of the other cells' decimals). Integer columns whose mean
                  happens to sit on a value (kc2 lOComment, adult fnlwgt, madelon V436) are on-grid, so not flagged.
  repeated_spike  one non-integer value holds >= SPIKE_SHARE of a non-integer column with >= SPIKE_DISTINCT other values and
                  >= SPIKE_RATIO times the count of the next most frequent value (uploader fill at a rounded mean,
                  median or constant, e.g. electricity vicprice / transfer).
  python3 source_fill.py <task_dir | csv> ...      # one line per dataset, then one per hit
"""
import json
import os
import sys

import numpy as np
import pandas as pd

SPIKE_SHARE, SPIKE_DISTINCT, SPIKE_RATIO, MIN_ROWS = 0.05, 10, 10.0, 20


def _decimals(text):
    """Decimal places of each cell's text; scientific notation counts as off any decimal grid (99)."""
    t = text.str.strip()
    frac = t.str.partition(".")[2].str.rstrip("0")
    return frac.str.len().where(~t.str.contains("e", case=False, regex=False), 99)


def detect_column(text):
    """Hits for one column given as strings (NaN for missing). [] for non-numeric or short columns."""
    text = text.dropna().astype(str)
    num = pd.to_numeric(text, errors="coerce")
    if len(text) < MIN_ROWS or num.isna().any() or num.nunique() < 3:
        return []
    a, dec = num.to_numpy(np.float64), _decimals(text).to_numpy()
    hits = []
    v = a[np.argmin(np.abs(a - a.mean()))]
    on_v = a == v
    k, rest = int(on_v.sum()), a[~on_v]
    if k >= 2 and len(rest) >= MIN_ROWS:
        dv = int(dec[on_v].max())
        grid = float(np.percentile(dec[~on_v], 99))
        if abs(v - rest.mean()) <= 0.5 * 10.0 ** -min(dv, 15) * (1 + 1e-9) and dv > grid:
            hits.append({"rule": "mean_offgrid", "value": float(v), "cells": k, "share": round(k / len(a), 6),
                         "value_decimals": dv, "grid_decimals": grid})
    vals, counts = np.unique(a, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    top, kt = vals[order[0]], int(counts[order[0]])
    second = int(counts[order[1]]) if len(order) > 1 else 0
    grid_rest = float(np.percentile(dec[a != top], 99)) if kt < len(a) else 0.0
    top_dec = int(dec[a == top].max())  # an integer spike (0 in sparse columns) is on every grid: natural, not a fill
    if (kt / len(a) >= SPIKE_SHARE and len(vals) - 1 >= SPIKE_DISTINCT and grid_rest >= 1 and top_dec >= 1
            and kt >= SPIKE_RATIO * max(second, 1) and not any(h["value"] == top for h in hits)):
        hits.append({"rule": "repeated_spike", "value": float(top), "cells": kt, "share": round(kt / len(a), 6),
                     "next_count": second, "rel_to_mean": round(float(abs(top - a[a != top].mean()) /
                                                                       max(a[a != top].std(), 1e-12)), 6)})
    return hits


def detect(df, label_col=None):
    """{column: [hits]} over a frame read with dtype=str (the text is the grid)."""
    out = {}
    for c in df.columns:
        if c == label_col:
            continue
        h = detect_column(df[c])
        if h:
            out[c] = h
    return out


def summary(hits):
    """Record for meta.json: columns, cells per rule, the hits."""
    cells = {}
    for hs in hits.values():
        for h in hs:
            cells[h["rule"]] = cells.get(h["rule"], 0) + h["cells"]
    return {"detector": "source_fill.py v1", "columns": len(hits), "cells_by_rule": cells, "hits": hits}


def read_task(path):
    """A CC18 task dir (repeat0_fold0 train+test = the whole dataset) or one CSV, as strings."""
    if os.path.isdir(path):
        return pd.concat([pd.read_csv(os.path.join(path, f"repeat0_fold0_sample0_{s}.csv"), dtype=str)
                          for s in ("train", "test")], ignore_index=True)
    return pd.read_csv(path, dtype=str)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        df = read_task(p)
        s = summary(detect(df))
        print(f"{os.path.basename(p.rstrip('/'))}: {s['columns']} columns flagged, cells {json.dumps(s['cells_by_rule'])}")
        for c, hs in s["hits"].items():
            for h in hs:
                print(f"    {c}: {json.dumps(h)}")
