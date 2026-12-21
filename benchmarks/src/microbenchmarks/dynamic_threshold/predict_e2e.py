#!/usr/bin/env python3
"""Microbenchmark cost curves x node-size histograms -> predicted T(tau), checked against the e2e sweep.
Model 0 = fixed tree shape, Model 1 = + tree-shape term from entry-root subtrees. No parameter is fit
to the e2e curve. Design: ariel_notes/results/2026-12-16_dynamic_histogram_microbench_design/DESIGN.md 4-5.

  predict_e2e.py predict --nodes_csv finder_microbench_nodes_<tag>.csv --binner hist64 \
      --node_dir <S2 dir> --dataset_key HIGGS --e2e_csv <sweep.csv> --out_dir <dir>
  predict_e2e.py summarize --out_dir <dir>      # C1 (3 of 4), C2 (binner ratio), C3 over all rows
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import sys
from collections import defaultdict

import numpy as np

CLASS_EDGES = [0, 100, 200, 400, 1000, 10000, math.inf]  # summarize_nodes.py descendant classes
BANDS = {"hist64": (200, 750), "hist256": (530, 1800)}    # paper bands widened 1.5x (C1)
PARTITION_NS_PER_ROW = 15.0  # split + leaf value per row, existing 1-thread coarse chrono (DESIGN 4)


def open_text(path):
    """Plain or gzipped CSV: `path`, else `path`.gz (large per-node CSVs are committed gzipped)."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    return open(path)


def die(msg):
    sys.exit(f"predict_e2e: {msg}")


# ---------- microbenchmark costs ----------
EVAL = "EvaluateProjection"          # finder call per projection (was "Level A")
NODE = "FindBestConditionOblique"    # whole oblique split search per node (was "Level B")
LEGACY_LEVEL = {"A": EVAL, "B": NODE}  # CSVs written before the 2026-12-19 rename


def load_nodes(path, level, threads, ap, arm_order):
    """{arm: (n_rows array, ns_per_call array)} for one cell. level: EVAL or NODE."""
    out = defaultdict(lambda: ([], []))
    with open_text(path) as f:
        for r in csv.DictReader(f):
            lv = LEGACY_LEVEL.get(r["level"], r["level"])
            if (lv, int(r["threads"]), r["arm_order"]) != (level, threads, arm_order):
                continue
            if level == EVAL and r["ap"] != ap:
                continue
            out[r["arm"]][0].append(int(r["n_rows"]))
            out[r["arm"]][1].append(float(r["ns_per_call"]))
    if not out:
        die(f"no rows for level={level} threads={threads} ap={ap} arm_order={arm_order} in {path}")
    return {a: (np.array(n, float), np.array(c, float)) for a, (n, c) in out.items()}


def bin_means(n, c, min_rows, idx=None):
    """Geometric bins of ratio 2^(1/4) as in finder_microbench: (n_mean, cost_mean) sorted by n."""
    if idx is not None:
        n, c = n[idx], c[idx]
    b = np.floor(4 * np.log2(n / min_rows) + 1e-9).astype(int)
    keys = np.unique(b)
    nm = np.array([n[b == k].mean() for k in keys])
    cm = np.array([c[b == k].mean() for k in keys])
    return nm, cm


class Curve:
    """c(n) interpolated in log n between bin means; constant per row above the last bin."""

    def __init__(self, nm, cm):
        self.ln, self.c, self.n_last = np.log(nm), cm, nm[-1]

    def __call__(self, n):
        n = np.asarray(n, float)
        inside = np.interp(np.log(np.clip(n, 1, self.n_last)), self.ln, self.c)
        return np.where(n > self.n_last, self.c[-1] * n / self.n_last, inside)


def parity(nm_e, cm_e, nm_h, cm_h):
    """First size where the histogram becomes cheaper than exact, interpolated in log n."""
    grid = np.exp(np.linspace(math.log(max(nm_e[0], nm_h[0])), math.log(min(nm_e[-1], nm_h[-1])), 400))
    d = Curve(nm_e, cm_e)(grid) - Curve(nm_h, cm_h)(grid)
    for i in range(1, len(grid)):
        if d[i - 1] < 0 <= d[i]:
            f = -d[i - 1] / (d[i] - d[i - 1])
            return math.exp(math.log(grid[i - 1]) + f * (math.log(grid[i]) - math.log(grid[i - 1])))
    return math.nan


def affine(nm, cm, lo, hi):
    """(fixed ns, ns per row) least squares over bins with lo <= n <= hi."""
    sel = (nm >= lo) & (nm <= hi)
    if sel.sum() < 2:
        return math.nan, math.nan
    row, fixed = np.polyfit(nm[sel], cm[sel], 1)
    return fixed, row


def bootstrap_parity(cost, arm, min_rows, reps=500, seed=1):
    rng = np.random.default_rng(seed)
    (ne, ce), (nh, ch) = cost["exact"], cost[arm]
    be = np.floor(4 * np.log2(ne / min_rows) + 1e-9).astype(int)
    bh = np.floor(4 * np.log2(nh / min_rows) + 1e-9).astype(int)
    out = []
    for _ in range(reps):
        ie = np.concatenate([rng.choice(np.flatnonzero(be == k), (be == k).sum()) for k in np.unique(be)])
        ih = np.concatenate([rng.choice(np.flatnonzero(bh == k), (bh == k).sum()) for k in np.unique(bh)])
        out.append(parity(*bin_means(ne, ce, min_rows, ie), *bin_means(nh, ch, min_rows, ih)))
    out = np.array([x for x in out if not math.isnan(x)])
    return (np.percentile(out, 2.5), np.percentile(out, 97.5)) if len(out) else (math.nan, math.nan)


# ---------- node histograms (S2) ----------
def node_hist(path):
    """(sizes, counts per tree)."""
    sizes, counts, trees = defaultdict(float), None, set()
    with open_text(path) as f:
        for r in csv.DictReader(f):
            sizes[int(r["num_examples"])] += float(r["count"])
            trees.add(r["tree"])
    n = np.array(sorted(sizes), float)
    return n, np.array([sizes[int(k)] for k in n]) / len(trees), len(trees)


def entry_stats(path, cut, ntrees):
    """Entry roots at `cut` (n < cut, parent >= cut): (rows per tree, nodes[class], rows[class])."""
    with open_text(path) as f:
        for r in csv.DictReader(f):
            if float(r["band_lo"]) == -1 and int(float(r["band_hi"])) == cut:
                nodes = [float(r[k]) for k in r if k.startswith("sub_nodes")]
                rows = [float(r[k]) for k in r if k.startswith("sub_rows")]
                return float(r["root_rows"]) / ntrees, np.array(nodes), np.array(rows)
    die(f"no entry-root row for cut {cut} in {path} (summarize_nodes.py CUTS)")


# ---------- e2e sweep ----------
def load_e2e(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith('"'):
                p = line.strip().split(",")
                out[int(p[1])] = float(p[3])
    if not out:
        die(f"no data rows in {path}")
    return out


def predict(a):
    cost = load_nodes(a.nodes_csv, EVAL, a.threads, a.ap, a.arm_order)
    for arm in ("exact", a.binner):
        if arm not in cost:
            die(f"arm {arm} missing from the {EVAL} cell")
    P = a.num_projections
    ce, ch = Curve(*bin_means(*cost["exact"], a.min_node_rows)), Curve(*bin_means(*cost[a.binner], a.min_node_rows))
    nm_e, cm_e = bin_means(*cost["exact"], a.min_node_rows)
    nm_h, cm_h = bin_means(*cost[a.binner], a.min_node_rows)
    n_x = parity(nm_e, cm_e, nm_h, cm_h)
    ci = bootstrap_parity(cost, a.binner, a.min_node_rows)
    fe = affine(nm_e, cm_e, n_x / 4, 4 * n_x) if not math.isnan(n_x) else (math.nan, math.nan)
    fh = affine(nm_h, cm_h, n_x / 4, 4 * n_x) if not math.isnan(n_x) else (math.nan, math.nan)

    # Non-finder node cost g(n) = t_node(exact, FindBestConditionOblique) - P c_exact(n), interpolated like the finder
    # costs (it is not affine: ApplyProjection gathers grow superlinearly), plus partition per row.
    if a.other_cost:
        g_fixed, g_row = (float(x) for x in a.other_cost.split(","))
        gcurve = lambda n: g_fixed + g_row * np.asarray(n, float)
        nm_g = nm_e
    else:
        b = load_nodes(a.g_nodes_csv or a.nodes_csv, NODE, a.threads, "-", a.arm_order)
        if "exact" not in b:
            die(f"{NODE} exact arm missing: run --level={EVAL},{NODE} or pass --other_cost FIXED_NS,ROW_NS")
        nm_g, cb = bin_means(*b["exact"], a.min_node_rows)
        gcurve = Curve(nm_g, cb - P * ce(nm_g))
        g_fixed, g_row = affine(nm_g, gcurve(nm_g), 0, 1024)  # reported only
    gc = lambda n: gcurve(n) + PARTITION_NS_PER_ROW * np.asarray(n, float)

    bins = 64 if a.binner == "hist64" else 256
    hist = lambda tau: os.path.join(a.node_dir, f"node_hist_{a.dataset_key}_{bins}_thr{tau}.csv")
    subs = lambda tau: os.path.join(a.node_dir, f"subtree_stats_{a.dataset_key}_{bins}_thr{tau}.csv")
    probes = sorted(int(t) for t in a.probe_taus.split(","))
    ref = a.ref_tau or min(probes, key=lambda t: abs(math.log(t / (400 if bins == 64 else 1000))))
    n_ref, c_ref, _ = node_hist(hist(ref))
    scale = a.trees / a.threads_e2e * 1e-9  # ns per tree -> wall seconds

    def model0(tau):
        per_proj = np.where(n_ref < tau, ce(n_ref), ch(n_ref))
        return scale * P * float((per_proj * c_ref).sum())

    # Class-wise affine costs for the shape term (entry-root stats are aggregated per class).
    def class_cost(curve, nm):
        out = []
        for lo, hi in zip(CLASS_EDGES[:-1], CLASS_EDGES[1:]):
            sel = (nm >= lo) & (nm < hi)
            if sel.sum() >= 2:
                row, fixed = np.polyfit(nm[sel], curve(nm[sel]), 1)
            else:  # beyond the bank: per-row cost of the last bin
                fixed, row = 0.0, float(curve(nm[-1:])[0] / nm[-1])
            out.append((fixed, row))
        return out

    cc_e, cc_h, cc_g = class_cost(ce, nm_e), class_cost(ch, nm_h), class_cost(gc, nm_g)

    def per_row_cost(stats, ntrees, tau):
        """ns per entering row below the entry roots, finder assignment of `tau`."""
        rows_per_tree, nodes, rows = stats
        tot = 0.0
        for k, lo in enumerate(CLASS_EDGES[:-1]):
            fixed, row = cc_h[k] if lo >= tau else cc_e[k]
            tot += P * (fixed * nodes[k] + row * rows[k]) + cc_g[k][0] * nodes[k] + cc_g[k][1] * rows[k]
        return tot / (rows_per_tree * ntrees) if rows_per_tree > 0 else math.nan

    # Cumulative shape term S(tau) per tree in ns, 0 at the largest probe. Both trees of a pair are
    # costed with the tau_lo assignment, so only the change of shape counts (DESIGN 2.3).
    S = {probes[-1]: 0.0}
    for lo, hi in reversed(list(zip(probes[:-1], probes[1:]))):
        ntr_lo, ntr_hi = node_hist(hist(lo))[2], node_hist(hist(hi))[2]
        A, B = entry_stats(subs(lo), hi, ntr_lo), entry_stats(subs(hi), hi, ntr_hi)
        dpr = per_row_cost(A, ntr_lo, lo) - per_row_cost(B, ntr_hi, lo)
        if math.isnan(dpr):  # no node reaches the cut (small dataset): no shape change measurable
            print(f"warning: no entry roots at cut {hi}, shape term {lo}->{hi} set to 0", file=sys.stderr)
            dpr = 0.0
        S[lo] = S[hi] + dpr * 0.5 * (A[0] + B[0])
    lp = np.log(np.array(probes, float))

    def shape(tau):
        return scale * float(np.interp(math.log(tau), lp, [S[t] for t in probes]))

    e2e = load_e2e(a.e2e_csv)
    taus = sorted(e2e)
    m0 = {t: model0(t) for t in taus}
    m1 = {t: m0[t] + shape(t) for t in taus}
    tmin = min(e2e.values())
    rel = lambda m: {t: 1 + (m[t] - min(m.values())) / tmin for t in taus}
    r0, r1, re = rel(m0), rel(m1), {t: e2e[t] / tmin for t in taus}

    os.makedirs(a.out_dir, exist_ok=True)
    pred_path = os.path.join(a.out_dir, f"prediction_{a.dataset_key}_{a.binner}{a.tag}_t{a.threads}.csv")
    with open(pred_path, "w") as f:
        f.write("tau,e2e_s,e2e_rel,model0_delta_s,model0_rel,model1_delta_s,model1_rel\n")
        for t in taus:
            f.write(f"{t},{e2e[t]:.3f},{re[t]:.5f},{m0[t] - min(m0.values()):.3f},{r0[t]:.5f},"
                    f"{m1[t] - min(m1.values()):.3f},{r1[t]:.5f}\n")

    am0, am1, ame = min(m0, key=m0.get), min(m1, key=m1.get), min(e2e, key=e2e.get)
    plateau = [t for t in taus if e2e[t] <= 1.01 * tmin]
    lo_band, hi_band = (float(x) for x in a.band.split(",")) if a.band else BANDS[a.binner]
    c1 = min(plateau) <= am1 <= max(plateau) and lo_band <= am1 <= hi_band
    loss = lambda r, t: r[t] - 1
    l100m, l100e = loss(r1, taus[0]), loss(re, taus[0])
    lbm, lbe = loss(r1, taus[-1]), loss(re, taus[-1])
    within = lambda m, e: e > 0 and m > 0 and 1 / 1.5 <= m / e <= 1.5
    rms = 100 * math.sqrt(np.mean([(r1[t] - re[t]) ** 2 for t in taus]))
    c3 = within(l100m, l100e) and within(lbm, lbe) and rms <= 1.0

    summ = os.path.join(a.out_dir, "validation_summary.csv")
    new = not os.path.exists(summ)
    with open(summ, "a") as f:
        if new:
            f.write("dataset,binner,threads,parity_n,parity_ci_lo,parity_ci_hi,fixed_ns_exact,row_ns_exact,"
                    "fixed_ns_hist,row_ns_hist,g_fixed_ns,g_row_ns,ref_tau,argmin_model0,argmin_model1,"
                    "argmin_e2e,e2e_plateau1_lo,e2e_plateau1_hi,c1_pass,loss100_model1,loss100_e2e,"
                    "loss10000_model1,loss10000_e2e,rms_rel_pp,c3_pass\n")
        f.write(f"{a.dataset_key},{a.binner}{a.tag},{a.threads},{n_x:.0f},{ci[0]:.0f},{ci[1]:.0f},{fe[0]:.1f},"
                f"{fe[1]:.3f},{fh[0]:.1f},{fh[1]:.3f},{g_fixed:.1f},{g_row:.2f},{ref},{am0},{am1},{ame},"
                f"{min(plateau)},{max(plateau)},{int(c1)},{l100m:.4f},{l100e:.4f},{lbm:.4f},{lbe:.4f},"
                f"{rms:.2f},{int(c3)}\n")
    print(f"{a.dataset_key} {a.binner}{a.tag} T={a.threads}: parity {n_x:.0f} [{ci[0]:.0f}, {ci[1]:.0f}] | argmin "
          f"model0 {am0} model1 {am1} e2e {ame} (1% plateau {min(plateau)}-{max(plateau)}) | C1 {c1} | "
          f"loss@{taus[0]} {l100m:.3f} vs {l100e:.3f}, loss@{taus[-1]} {lbm:.3f} vs {lbe:.3f}, "
          f"RMS {rms:.2f} pp | C3 {c3}\nwrote {pred_path}")


def summarize(a):
    rows = list(csv.DictReader(open(os.path.join(a.out_dir, "validation_summary.csv"))))
    by = defaultdict(list)
    for r in rows:
        by[(r["binner"], r["threads"])].append(r)
    for (binner, t), rs in sorted(by.items()):
        n1 = sum(int(r["c1_pass"]) for r in rs)
        n3 = sum(int(r["c3_pass"]) for r in rs)
        print(f"{binner} T={t}: C1 {n1}/{len(rs)} datasets (pass needs >= 3 of 4), C3 {n3}/{len(rs)}")
    for t in sorted({r["threads"] for r in rows}):
        for ds in sorted({r["dataset"] for r in rows}):
            d = {r["binner"]: int(r["argmin_model1"]) for r in rows if r["dataset"] == ds and r["threads"] == t}
            if "hist64" in d and "hist256" in d:
                ratio = d["hist256"] / d["hist64"]
                print(f"C2 {ds} T={t}: tau256/tau64 = {ratio:.2f} -> {'pass' if 1.5 <= ratio <= 4 else 'FAIL'}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("predict")
    q.add_argument("--nodes_csv", required=True)
    q.add_argument("--binner", required=True, choices=["hist64", "hist256"])
    q.add_argument("--node_dir", required=True, help="S2 node_hist_* and subtree_stats_* files")
    q.add_argument("--dataset_key", required=True, help="key in the S2 file names, e.g. HIGGS")
    q.add_argument("--e2e_csv", required=True)
    q.add_argument("--out_dir", required=True)
    q.add_argument("--num_projections", type=int, required=True)
    q.add_argument("--threads", type=int, default=48, help="microbench replica count to use")
    q.add_argument("--ap", default="real", choices=["real", "none"])
    q.add_argument("--arm_order", default="alternate", choices=["alternate", "blocked"])
    q.add_argument("--min_node_rows", type=int, default=8)
    q.add_argument("--trees", type=int, default=240)
    q.add_argument("--threads_e2e", type=int, default=48)
    q.add_argument("--probe_taus", default="100,200,400,1000,2500,10000")
    q.add_argument("--ref_tau", type=int, default=0, help="0 = probe nearest 400 (64 bins) / 1000 (256)")
    q.add_argument("--other_cost", default="", help=f"FIXED_NS,ROW_NS instead of the {NODE} estimate")
    q.add_argument("--g_nodes_csv", default="", help=f"{NODE} source when --nodes_csv has none (exact arm only)")
    q.add_argument("--band", default="", help="LO,HI for C1 instead of the paper band of --binner")
    q.add_argument("--tag", default="", help="suffix for prediction file names")
    s = sub.add_parser("summarize")
    s.add_argument("--out_dir", required=True)
    a = p.parse_args()
    predict(a) if a.cmd == "predict" else summarize(a)


if __name__ == "__main__":
    main()
