"""Scorer column_correlation: per column, max |Spearman rho| to any other column on the training fold.

Constant columns are dropped from the correlations and score -1 (ranked last). Ties in a column get average
ranks. ctx: train_csv, columns (the numerical candidates). Needs numpy.
"""
import csv

import numpy as np


def _avg_ranks(x):
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    avg = np.cumsum(counts) - (counts + 1) / 2.0  # 0-based mean rank of each distinct value
    return avg[inv]


def score(ctx):
    with open(ctx.train_csv, newline="") as f:
        rd = csv.reader(f)
        head = next(rd)
        idx = [head.index(c) for c in ctx.columns]
        data = np.array([[float(row[i]) for i in idx] for row in rd], dtype=np.float64)
    if np.isnan(data).any():
        raise ValueError(f"{ctx.train_csv}: NaN in a candidate column (datasets must be NaN-free, CLAUDE.md)")
    const = np.all(data == data[:1], axis=0)
    keep = np.flatnonzero(~const)
    out = {c: -1.0 for c in ctx.columns}
    if len(keep) < 2:
        return out | {ctx.columns[j]: 0.0 for j in keep}
    r = np.column_stack([_avg_ranks(data[:, j]) for j in keep])
    rho = np.corrcoef(r, rowvar=False)
    rho = (rho + rho.T) / 2.0  # corrcoef is symmetric only to an ulp
    np.fill_diagonal(rho, 0.0)
    best = np.round(np.abs(rho).max(axis=0), 12)  # ulp noise across numpy/BLAS must not reorder ties
    for j, v in zip(keep, best):
        out[ctx.columns[j]] = float(v)
    return out
