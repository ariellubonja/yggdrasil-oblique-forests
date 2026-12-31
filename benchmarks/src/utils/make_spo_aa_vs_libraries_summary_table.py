#!/usr/bin/env python3
"""Body of the SPO/AA-GBT vs XGBoost/LightGBM/CatBoost summary (vectorized adaptive paper), one row per dataset family.

Score: SPO/AA = per-dataset means of the KDD28 SPO-vs-AA rule outputs (load_spo_aa()), libraries = mean over every suite fold x seeds 1-5
(300 trees, depth 5, defaults otherwise). Regression: RMSE / label std. Beaten by SPO / Beats SPO: datasets where SPO-GBT clearly beats the
method / the method clearly beats SPO-GBT (KDD28 rule F and its mirror, select_spo_clearly_beats_methods.py). Means and counts
over datasets with library scores (n_lib). Speedup:
geometric mean of SPO-GBT train time / method train time, fold 0 seed 1, same box, 48 threads, median of 3 repeats (n_time).
AA Exact = optimized AA-GBT, exact splits (same scores as main's AA). AA Pre-Hist. = pre-binned, 255 bins, binning time included.
XGB (Exact) = tree_method exact (XEXACT run), XGB (Hist.) = the library default, the one the score columns use.
Run from the repo root."""
import csv
import math
import pathlib
import sys

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[3]
KDD = REPO / "benchmarks/results/kdd28"
MAIN = KDD / "floats/accuracy/tab-accuracy-hao-vs-ydf-params-single-machine/derived"
WIDE_TALL = KDD / "runs/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/derived"
RUNS = KDD / "runs"
NEW = RUNS / "2026-12-19_gbdt_libraries_vs_ydf_spo_aa_same_box_timing_m7i_4threads"
OLD = RUNS / "2026-12-19_gbdt_300trees_depth5_xgboost_lightgbm_catboost_spo_beats_aa_datasets/gbdt_300trees_all_rows.csv"
OUT = REPO / "paper/vectorized_adaptive_spaa27/tables/table_spo_aa_vs_libraries_summary_body.tex"
TIME = RUNS / "2026-12-28_gbdt_libraries_vs_ydf_spo_aa_same_box_timing_m7i_48threads"
XEXACT = RUNS / "2026-12-30_xgboost_exact_vs_hist_gbt_and_rf_suites_48threads"
CLEAR = NEW / "spo_clearly_beats_methods_per_dataset.csv"
SUITE = {"spaa": "kdd28_tabarena33", "cc18": "kdd28_cc18_10fold", "wide": "kdd28_wide_datasets",
         "multiclass": "kdd28_tabarena_multiclass", "regression": "kdd28_regression",
         "wide_tall_candidates": "kdd28_wide_tall_candidates"}
LIBS = [("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("catboost", "CatBoost")]
METHODS = [("aa", "AA-GBT")] + LIBS
TIMED = ["aa_opt", "aa_opt_bin", "xgboost_exact"] + [m for m, _ in LIBS]  # speedup columns


# TabReD members of kdd28_tabarena33 and kdd28_regression (chronological holdout, one fold), the other sets are TabArena.
TABRED = {"ecom-offers", "homecredit-default", "homesite-insurance", "cooking-time", "delivery-eta", "maps-routing", "sberbank-housing", "weather"}
# Win counts, one column pair per method (user, 2026-12-29). Also used by make_rf_vs_libraries_table.py.
WIN_GROUPS = " & ".join(r"\multicolumn{2}{c}{%s}" % n for n in ("AA (Exact)", "XGBoost", "LightGBM", "CatBoost"))
WIN_RULES = "".join(r"\cmidrule(lr){%d-%d}" % (9 + 2 * i, 10 + 2 * i) for i in range(4))
WIN_HEADS = " & ".join([r"\shortstack{Beaten\\by SPO} & \shortstack{Beats\\SPO}"] * 4)
# (row label, source, suite key, metric, dataset filter)
ROWS = [
    ("TabArena binary", "main", "spaa", "auc_edge", lambda ds: ~ds.isin(TABRED)),
    ("TabReD binary", "main", "spaa", "auc_edge", lambda ds: ds.isin(TABRED)),
    ("OpenML CC18", "main", "cc18", "auc_edge", None),
    (r"OpenML ${\ge}100$ features", "main", "wide", "auc_edge", None),
    ("TabArena multiclass", "main", "multiclass", "auc_edge", None),
    ("Large-scale", "wide_tall", "wide_tall_candidates", "auc_edge", None),
    ("TabArena regr.", "main", "regression", "rel_rmse_red", lambda ds: ~ds.isin(TABRED)),
    ("TabReD regr.", "main", "regression", "rel_rmse_red", lambda ds: ds.isin(TABRED)),
    ("Large-scale regr.", "wide_tall", "wide_tall_candidates", "rel_rmse_red", None),
]


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def label_std():
    std = {r["dataset"]: float(r["label_std"]) for r in read(MAIN / "extra_label_std.csv")}
    std.update({r["dataset"]: float(r["label_std"]) for r in read(WIDE_TALL / "what_changed.csv") if r["label_std"]})
    return std


def load_spo_aa():
    """Rows as (source, suite, metric, effect, floor, sig, spo, aa, scale)."""
    std = label_std()
    out = []
    for src, path, sig_col in (
        ("main", MAIN / "spo_clearly_beats_aa_per_dataset.csv", "pass_rec"),
        ("wide_tall", WIDE_TALL / "candidates_per_dataset.csv", "pass_a"),
    ):
        for r in read(path):
            if src == "main" and r["profile"] != "kdd28_hao":
                continue
            # Invalid rows (AUC <= 0.5 in an arm) are left out, as in the rule.
            if r["valid"] != "True":
                continue
            assert r["seeds"] == "5", r
            scale = std[r["dataset"]] if r["metric"] == "rel_rmse_red" else 1.0
            out.append(dict(src=src, suite=r["suite"], metric=r["metric"],
                            dataset=r["dataset"], effect=float(r["effect"]),
                            floor=float(r["floor"]), sig=r[sig_col] == "True",
                            spo=float(r["spo_mean"]) / scale,
                            aa=float(r["aa_mean"]) / scale))
    return out


def fmt(x):
    return f"{x:.4f}".lstrip("0")


def load():
    d = pd.DataFrame(load_spo_aa())
    d["member"] = d.suite.map(SUITE)
    libs = pd.concat([pd.read_csv(NEW / "library_rows_300trees.csv"), pd.read_csv(OLD)])
    libs = libs.drop_duplicates(["suite", "dataset", "fold", "lib", "seed"])
    if (libs.trees_fit != 300).any():
        sys.exit("ERROR: library rows with trees_fit != 300")
    n = libs.groupby(["suite", "dataset"]).size()
    if (n % 15).any():
        sys.exit(f"ERROR: library cells missing (not folds x 5 seeds x 3 libs): {list(n[n % 15 > 0].index)[:5]}")
    libs["score"] = libs.test_rmse.where(libs.task == "reg", libs.test_auc)
    lm = libs.groupby(["suite", "dataset", "lib"]).score.mean().unstack("lib").reset_index().rename(columns={"suite": "member"})
    d = d.merge(lm, on=["member", "dataset"], how="left")
    std = label_std()
    reg = d.metric == "rel_rmse_red"
    for lib, _ in LIBS:
        d.loc[reg, lib] = d.loc[reg, lib] / d.loc[reg, "dataset"].map(std)
    return d.merge(load_times(), on=["member", "dataset"], how="left")


def xgb_exact_times(family, arm):
    """Timing cells of the XGBoost Exact run as (member, dataset, arm="xgboost_exact", rep, s)."""
    x = pd.read_csv(XEXACT / "cells.csv")
    x = x[(x.family == family) & (x.arm == arm) & (x.phase == "timing")]
    if (x.status != "OK").any() or (x.threads != 48).any():
        sys.exit("ERROR: failed or non-48-thread XGBoost Exact timing cells")
    return x.assign(arm="xgboost_exact").rename(columns={"suite": "member", "train_s": "s"})[["member", "dataset", "arm", "rep", "s"]]


def load_times():
    """Median train time per (member, dataset) as <arm>_s, only sets with 3 repeats of every speedup column (drops the 6 big sets)."""
    c = pd.read_csv(TIME / "cells.csv")
    if (c.rc != 0).any() or (c.threads != 48).any() or c[c.arm == "aa_opt_bin"].bin_s.isna().any():
        sys.exit("ERROR: failed, non-48-thread or binning-time-less timing cells")
    c["s"] = c.train_s + c.bin_s.fillna(0)
    c = pd.concat([c[c.arm.isin(["spo", *TIMED])], xgb_exact_times("gbt", "exact")])
    k = c.groupby(["member", "dataset", "arm"]).rep.nunique().unstack("arm")
    t = c.groupby(["member", "dataset", "arm"]).s.median().unstack("arm")[(k == 3).all(axis=1)]
    return t.rename(columns=lambda a: f"{a}_s").reset_index()


def clear_counts():
    """{(suite, dataset, method): (SPO clearly beats method, method clearly beats SPO)} from rule F and its mirror."""
    c = pd.read_csv(CLEAR)
    return {(r.suite, r.dataset, r.method): (bool(r.spo_clearly_beats), bool(r.method_clearly_beats)) for r in c.itertuples()}


def main():
    d = load()
    cc = clear_counts()
    lines = ["% auto-generated by benchmarks/src/utils/make_spo_aa_vs_libraries_summary_table.py -- regenerate, do not hand-edit",
             "% SPO/AA: KDD28 SPO-vs-AA per-dataset means (kdd28_hao / kdd28_ydf, seeds 1-5). Libraries: "
             f"{NEW.relative_to(REPO)}/library_rows_300trees.csv + {OLD.relative_to(REPO)}",
             f"% Speedup: {TIME.relative_to(REPO)}/cells.csv (m7i.metal-24xl, SMT off, turbo on, 48 threads, one cell at a time, median of 3)",
             f"% XGB (Exact): {XEXACT.relative_to(REPO)}/cells.csv (same settings and box type, 2026-12-30/31)",
             "% Unequal comparison, accepted (user, 2026-12-29): both AA columns run the optimized GBT code, SPO the normal build. The same",
             "% optimizations speed up SPO-GBT by only 2-8 % (Epsilon 1.9 %, SUSY 8.2 %, 2026-12-12), not worth a costly SPO rerun.",
             r"\begin{tabular}{@{}lrrrrrrr@{\hspace{4pt}}cccccccc@{\hspace{6pt}}cccccc@{}}", r"\toprule",
             r" & & \multicolumn{5}{c}{Mean Test AUC} & & " + WIN_GROUPS +
             r" & \multicolumn{6}{c}{Speedup over YDF SPO-GBT (Exact)} \\",
             r"\cmidrule(lr){3-7}" + WIN_RULES + r"\cmidrule(l){17-22}",
             r"Suite & $n$ & \shortstack{YDF SPO-GBT\\(Exact)} & \shortstack{YDF AA-GBT\\(Exact)} & \shortstack{XGBoost\\\cite{chen2016xgboost}}"
             r" & \shortstack{\smash[b]{LightGBM}\\\cite{ke2017lightgbm}} & \shortstack{CatBoost\\\cite{prokhorenkova2018catboost}} & & "
             + WIN_HEADS
             + r" & \shortstack{YDF AA-GBT\\(Exact)} & \shortstack{YDF AA-GBT\\(Pre-Hist.)} & \shortstack{XGB\\(Exact)} & \shortstack{XGB\\(Hist.)} & LGBM & CatB \\", r"\midrule"]
    section = {"auc_edge": "Classification (AUC)"}
    prev = None
    for label, src, suite, metric, keep in ROWS:
        if metric != prev:
            if prev is not None:
                lines.append(r"\midrule")
            lines.append(r"\multicolumn{22}{@{}l}{\textit{%s}} \\" % section.get(metric, "Regression (RMSE / label std)"))
        prev = metric
        g = d[(d.src == src) & (d.suite == suite) & (d.metric == metric)]
        if keep is not None:
            g = g[keep(g.dataset)]
        h, tt = g[g.xgboost.notna()], g[g.spo_s.notna()]
        avg = [h[m].mean() for m in ["spo"] + [m for m, _ in METHODS]]
        top = (min if metric == "rel_rmse_red" else max)(avg)
        sc = [(r"\textbf{%s}" if v == top else "%s") % fmt(v) for v in avg]
        wins = []
        for m, _ in METHODS:
            f = [cc[(r.suite, r.dataset, m)] for r in h.itertuples() if (r.suite, r.dataset, m) in cc]
            if len(f) != len(h):
                raise SystemExit(f"ERROR: {label} {m}: clearly-beats flags for {len(f)} of {len(h)} datasets")
            wins += [str(sum(a for a, _ in f)), str(sum(b for _, b in f))]
        sp = [(f"{math.exp((tt.spo_s / tt[f'{m}_s']).map(math.log).mean()):.1f}$\\times$" if len(tt) else "--") for m in TIMED]
        n = str(len(h))  # datasets the scores use (library scores present)
        lines.append(f"{label} & {n} & " + " & ".join(sc) + " & & " + " & ".join(wins) + " & " + " & ".join(sp) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
