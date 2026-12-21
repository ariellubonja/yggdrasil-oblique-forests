#!/usr/bin/env python3
""""SPO-GBT clearly beats method X" for X = AA-GBT, XGBoost, LightGBM, CatBoost: the KDD28 recommended rule F
(select_spo_clearly_beats_aa.py) with X in place of AA, and its mirror (X clearly beats SPO-GBT).

Rule F: 5-seed mean effect > floor (AUC edge 0.005, relative RMSE reduction 1 %), BH q=0.05 on the one-sided paired t over
seed-averaged fold effects (1-split sets: over seed effects), effect > 0 in every seed. BH families as in the two source
scripts: the main suites (spaa, wide, cc18, multiclass, regression) and the large-scale suite, each per method.
SPO cells: kdd28_hao seeds 1-5 (the source scripts' files). Library cells: 300 trees, depth 5, defaults otherwise, same
folds and seeds. Self-check: the AA-GBT flags must equal the source scripts' pass_rec / pass_a. Run from the repo root."""
import csv
import glob
import math
import pathlib
import statistics as st
import sys

from scipy import stats

REPO = pathlib.Path(__file__).resolve().parents[3]
R = REPO / "benchmarks/results/kdd28/runs"
MAIN = REPO / "benchmarks/results/kdd28/floats/accuracy/tab-accuracy-hao-vs-ydf-params-single-machine/derived"
WT = R / "2026-11-23_wide_tall_candidates_spo_vs_aa_hao"
LIB_FILES = [R / "2026-12-19_gbdt_libraries_vs_ydf_spo_aa_same_box_timing_m7i_4threads/library_rows_300trees.csv",
             R / "2026-12-19_gbdt_300trees_depth5_xgboost_lightgbm_catboost_spo_beats_aa_datasets/gbdt_300trees_all_rows.csv"]
OUT = REPO / "benchmarks/results/kdd28/runs/2026-12-19_gbdt_libraries_vs_ydf_spo_aa_same_box_timing_m7i_4threads/spo_clearly_beats_methods_per_dataset.csv"
SEEDS = (1, 2, 3, 4, 5)
AUC_FLOOR, REG_FLOOR = 0.005, 0.01
MEMBER = {"spaa": "kdd28_tabarena33", "cc18": "kdd28_cc18_10fold", "wide": "kdd28_wide_datasets",
          "multiclass": "kdd28_tabarena_multiclass", "regression": "kdd28_regression",
          "wide_tall_candidates": "kdd28_wide_tall_candidates"}
METHODS = ["aa", "xgboost", "lightgbm", "catboost"]
X, C = R / "2026-11-20_regression_multiclass_tabarena_tabred", R / "2026-11-20_cc18_seeds"
HS, HW = R / "2026-11-06_hao_seeds/distacc/results.csv", R / "2026-11-06_hao_seeds/wide_eval/distacc/results.csv"
# suite -> (metric, spo arm, aa arm, {seed: (spo file, aa file)}, file has a seed column for several seeds), kdd28_hao rows
SRC = {"spaa": ("test_auc", "single:SPO", "single:AA", {s: (HS, HS) for s in SEEDS}),
       "wide": ("test_auc", "single:SPO", "single:AA", {s: (HW, HW) for s in SEEDS}),
       "cc18": ("test_auc", "cc18_spo", "cc18_aa", {s: (C / f"kdd28_hao/seed{s}/cc18/results.csv",) * 2 for s in SEEDS}),
       "multiclass": ("test_auc", "single:SPO", "single:AA",
                      {s: (X / f"kdd28_hao/seed{s}/distacc/results.csv", X / f"kdd28_ydf/seed{s}/distacc/results.csv") for s in SEEDS}),
       "regression": ("test_rmse", "single:SPO", "single:AA",
                      {s: (X / f"kdd28_hao/seed{s}/reg/results.csv", X / f"kdd28_ydf/seed{s}/reg/results.csv") for s in SEEDS})}
MULTI_SEED = {HS, HW}


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def load_main():
    """{(suite, dataset): {"spo": {seed: {fold: v}}, "aa": ...}} for the main suites."""
    cells = {}
    for suite, (metric, sa, aa, paths) in SRC.items():
        for s, (ps, pa) in paths.items():
            for path, arm, key in ((ps, sa, "spo"), (pa, aa, "aa")):
                for r in read(path):
                    if r["rc"] == "0" and r["arm"] == arm and (path not in MULTI_SEED or r["seed"] == str(s)):
                        cells.setdefault((suite, r["dataset"]), {}).setdefault(key, {}).setdefault(s, {})[r["fold"]] = float(r[metric])
    return cells


def load_wide_tall():
    cells = {}
    for table, metric in (("distacc_stamped", "test_auc"), ("reg", "test_rmse")):
        for prof, arm, key in (("kdd28_hao", "single:SPO", "spo"), ("kdd28_ydf", "single:AA", "aa")):
            for p in glob.glob(str(WT / f"cells/{prof}/seed*/*/{table}/results.csv")):
                for r in read(p):
                    if r["rc"] == "0" and r["arm"] == arm:
                        cells.setdefault(("wide_tall_candidates", r["dataset"]), {}).setdefault(key, {}).setdefault(
                            int(r["seed"]), {})[r["fold"]] = float(r[metric])
                        cells[("wide_tall_candidates", r["dataset"])]["metric"] = metric
    return cells


def tstats(x):
    n = len(x)
    m = st.mean(x)
    if n < 2:
        return m, None, None, None
    sd = st.stdev(x)
    se = sd / math.sqrt(n)
    if se == 0 and m == 0:
        return m, sd, 1.0, 1.0
    t = m / se if se > 0 else math.copysign(math.inf, m)
    return m, sd, float(stats.t.sf(t, n - 1)), float(stats.t.sf(-t, n - 1))


def bh(items, q=0.05):
    ps = sorted(((p, k) for p, k in items if p is not None), key=lambda x: x[0])
    n = len(ps)
    kmax = max([i + 1 for i, (p, _) in enumerate(ps) if p <= q * (i + 1) / n], default=0)
    return {k for _, k in ps[:kmax]}


def compare(spo, x, reg):
    """Rule statistics of SPO vs method x ({seed: {fold: v}} each). Positive effect = SPO better."""
    seeds = sorted(s for s in spo if s in x)
    if seeds != list(SEEDS):
        return None
    folds = sorted(spo[seeds[0]])
    if any(sorted(spo[s]) != folds or sorted(x[s]) != folds for s in seeds):
        sys.exit(f"ERROR: fold sets differ: {folds} vs {[sorted(x[s]) for s in seeds]}")
    eff = {s: {f: ((x[s][f] - spo[s][f]) / x[s][f] if reg else spo[s][f] - x[s][f]) for f in folds} for s in seeds}
    es = [st.mean(eff[s].values()) for s in seeds]
    m, _, p, pm = tstats([st.mean(eff[s][f] for s in seeds) for f in folds])
    _, _, ps, psm = tstats(es)
    k = len(folds)
    spo_m = st.mean(st.mean(spo[s].values()) for s in seeds)
    x_m = st.mean(st.mean(x[s].values()) for s in seeds)
    return dict(folds=k, effect=m, floor=REG_FLOOR if reg else AUC_FLOOR, p=p if k > 1 else ps, p_mirror=pm if k > 1 else psm,
                seeds_pos=sum(e > 0 for e in es), seeds_neg=sum(e < 0 for e in es), spo_mean=spo_m, x_mean=x_m,
                valid=reg or min(spo_m, x_m) > 0.5)


def main():
    cells = load_main()
    for k, v in load_wide_tall().items():
        cells[k] = v
    for f in LIB_FILES:
        for r in read(f):
            suite = {v: k for k, v in MEMBER.items()}.get(r["suite"])  # trunks etc.: not in these suites
            if suite is None or (suite, r["dataset"]) not in cells:
                continue
            v = float(r["test_rmse"] if r["task"] == "reg" else r["test_auc"])
            cells[(suite, r["dataset"])].setdefault(r["lib"], {}).setdefault(int(r["seed"]), {})[str(r["fold"])] = v
    rows = []
    for (suite, d), c in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1].lower())):
        reg = (SRC[suite][0] if suite in SRC else c["metric"]) == "test_rmse"
        for m in METHODS:
            if m not in c or "spo" not in c:
                continue
            r = compare(c["spo"], c[m], reg)
            if r:
                rows.append(dict(suite=suite, dataset=d, method=m, metric="rel_rmse_red" if reg else "auc_edge", **r))
    for m in METHODS:
        for fam in ("main", "wide_tall"):
            rs = [r for r in rows if r["method"] == m and (r["suite"] == "wide_tall_candidates") == (fam == "wide_tall")]
            ok, okm = bh([(r["p"], id(r)) for r in rs]), bh([(r["p_mirror"], id(r)) for r in rs])
            for r in rs:
                r["spo_clearly_beats"] = r["valid"] and r["effect"] > r["floor"] and id(r) in ok and r["seeds_pos"] == 5
                r["method_clearly_beats"] = r["valid"] and -r["effect"] > r["floor"] and id(r) in okm and r["seeds_pos"] == 0
    # self-check: AA flags reproduce the source scripts (pass_rec for the main suites, pass_a for large-scale)
    ref = {(r["suite"], r["dataset"]): r["pass_rec"] == "True" for r in read(MAIN / "spo_clearly_beats_aa_per_dataset.csv")
           if r["profile"] == "kdd28_hao"}
    ref.update({("wide_tall_candidates", r["dataset"]): r["pass_a"] == "True" for r in read(WT / "derived/candidates_per_dataset.csv")})
    bad = [(r["suite"], r["dataset"]) for r in rows if r["method"] == "aa" and ref.get((r["suite"], r["dataset"])) != r["spo_clearly_beats"]]
    if bad:
        sys.exit(f"ERROR: AA flags differ from the source scripts: {bad[:8]}")
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"AA self-check OK ({sum(r['method'] == 'aa' for r in rows)} rows). wrote {OUT.relative_to(REPO)}")
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        print(f"{m:9s} n={len(rs):3d} SPO clearly beats: {sum(r['spo_clearly_beats'] for r in rs):3d}  "
              f"{m} clearly beats SPO: {sum(r['method_clearly_beats'] for r in rs):3d}")


if __name__ == "__main__":
    main()
