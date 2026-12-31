#!/usr/bin/env python3
"""tab:train-time-vs-libraries (RF mode), rows as tab:gbdt-libraries-where-spo-outperforms-aa-summary without Large-scale, then HIGGS, SUSY, Epsilon.

Suite rows: run_rf_vs_libraries.py cells (cells.csv). Score = mean over folds x seeds 1-5, then over the datasets every method finished (n).
Beaten by SPO / Beats SPO: the GBT table's rule (select_spo_clearly_beats_methods.py: compare, bh). Speedup: geometric mean over datasets of
SPO-RF time / method time, median of the 3 timing cells (48 threads, exclusive box). AA Pre-Hist. time includes binning.
XGB (Exact, per level): tree_method exact rejects per-node feature sampling, so it draws sqrt(F) features per tree level (gbt.XEXACT run, one seed x 3).
Large sets: speedup_map_by_dataset/large_results.csv (2026-09, one seed). Prints a summary, --tex writes the paper body. Run from the repo root."""
import argparse
import math
import pathlib
import statistics as st
import sys

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "benchmarks/src/utils")]
import make_spo_aa_vs_libraries_summary_table as gbt  # noqa: E402
import select_spo_clearly_beats_methods as rule  # noqa: E402

RUN = REPO / "benchmarks/results/kdd28/runs/2026-12-29_rf_libraries_vs_ydf_spo_aa_timing_48threads_and_auc_5seeds"
LARGE = REPO / "benchmarks/results/runtime/speedup_map_by_dataset/large_results.csv"
OUT = REPO / "paper/vectorized_adaptive_spaa27/tables/table_train_time_vs_libraries_body.tex"
METHODS = ["aa", "xgboost", "lightgbm"]
TIMED = ["aa", "aa_prehist", "xgboost_exact", "xgboost", "lightgbm"]
LARGE_ARMS = {"spo_rf_exact_hwy": "spo", "aa_rf_exact": "aa", "xgboost_rf": "xgboost", "lightgbm_rf": "lightgbm"}


def per_dataset(c):
    """One dict per (suite, dataset): mean scores, rule flags, median times."""
    out, std = [], gbt.label_std()
    exact = gbt.xgb_exact_times("rf", "exact_bylevel").groupby(["member", "dataset"]).s.agg(["median", "size"])
    for (suite, d), g in c.groupby(["suite", "dataset"]):
        reg = g.task.iloc[0] == "reg"
        col, folds = "test_rmse" if reg else "test_auc", set(g[g.arm == "spo"].fold)
        r = dict(suite=suite, dataset=d, reg=reg, bad={a: x.status.iloc[0] for a, x in g[g.status != "OK"].groupby("arm")})
        val = {}
        for a, x in g[(g.status == "OK") & (g.arm != "aa_prehist") & g[col].notna()].groupby("arm"):
            v = {int(s): {str(f): float(z) for f, z in zip(y.fold, y[col])} for s, y in x.groupby("seed")}
            if set(v) == set(rule.SEEDS) and all(len(k) == len(folds) for k in v.values()):
                val[a] = v
                r[a] = st.mean(st.mean(k.values()) for k in v.values()) / (std[d] if reg else 1)
        r["cmp"] = {m: rule.compare(val["spo"], val[m], reg) for m in METHODS if m in val and "spo" in val}
        t = g[(g.phase == "timing") & (g.status == "OK")]
        t = (t.train_s + t.bin_s.fillna(0)).groupby(t.arm).agg(["median", "size"])
        r["t"] = {a: x["median"] for a, x in t.iterrows() if x["size"] == 3}
        if (suite, d) in exact.index and exact.loc[(suite, d), "size"] == 3:
            r["t"]["xgboost_exact"] = exact.loc[(suite, d), "median"]
        out.append(r)
    for m in METHODS:  # BH over every suite dataset, as the main-suite family of the GBT table
        rs = [r["cmp"][m] for r in out if m in r["cmp"]]
        ok, okm = rule.bh([(x["p"], id(x)) for x in rs]), rule.bh([(x["p_mirror"], id(x)) for x in rs])
        for x in rs:
            x["spo_wins"] = x["valid"] and x["effect"] > x["floor"] and id(x) in ok and x["seeds_pos"] == 5
            x["m_wins"] = x["valid"] and -x["effect"] > x["floor"] and id(x) in okm and x["seeds_pos"] == 0
    return out


def suite_rows(ds):
    for label, src, suite, metric, keep in gbt.ROWS:
        if src != "main":
            continue
        g = [r for r in ds if r["suite"] == gbt.SUITE[suite] and (keep is None or bool(keep(pd.Series([r["dataset"]])).iloc[0]))]
        h = [r for r in g if all(m in r for m in ["spo", *METHODS])]
        t = [r for r in g if all(m in r["t"] for m in ["spo", *TIMED])]
        yield dict(label=label, metric=metric, n=len(h), n_time=len(t), left_out=sorted({r["dataset"] for r in g} - {r["dataset"] for r in h}),
                   score=[st.mean(r[m] for r in h) if h else math.nan for m in ["spo", *METHODS]],
                   beaten=[sum(r["cmp"][m]["spo_wins"] for r in h) for m in METHODS], beats=[sum(r["cmp"][m]["m_wins"] for r in h) for m in METHODS],
                   speed=[math.exp(st.mean(math.log(r["t"]["spo"] / r["t"][m]) for r in t)) if t else math.nan for m in TIMED])


def large_rows():
    d = pd.read_csv(LARGE)
    d = d[d.method.isin(LARGE_ARMS)].assign(arm=lambda x: x.method.map(LARGE_ARMS))
    for name, label in (("HIGGS", "HIGGS"), ("SUSY", "SUSY"), ("EPSILON", "Epsilon")):
        g = d[d.dataset == name].groupby("arm")
        s = g.status.first(); auc, t = g.test_auc.mean(), g.train_s.median()
        yield dict(label=label, score=[auc[m] if s[m] == "OK" else s[m] for m in ["spo", *METHODS]],
                   speed=[None if m not in s else t["spo"] / t[m] if s[m] == "OK" else s[m] for m in TIMED])


def tex(rows, large):
    x = lambda v: "---" if v is None else v if isinstance(v, str) else (f"{v:.1f}" if v >= .95 else f"{v:.2f}" if v >= .01 else f"{v:.3f}") + r"$\times$"

    def scores(v, best):
        top = best(z for z in v if not isinstance(z, str))
        return [z if isinstance(z, str) else (r"\textbf{%s}" if z == top else "%s") % gbt.fmt(z) for z in v] + ["---"]
    out = ["% auto-generated by benchmarks/src/utils/make_rf_vs_libraries_table.py -- regenerate, do not hand-edit",
           f"% Suites: {RUN.relative_to(REPO)}/cells.csv (240 full-depth trees, 48 threads, one cell at a time, median of 3 seeds. AUC: seeds 1-5)",
           f"% HIGGS, SUSY, Epsilon: {LARGE.relative_to(REPO)} (2026-09 build, one seed). Em dashes: not run. CatBoost has no RF mode.",
           f"% XGB (Exact, per level): {gbt.XEXACT.relative_to(REPO)}/cells.csv. Exact rejects per-node sampling: sqrt(F) features per tree level.",
           r"\begin{tabular}{@{}lrrrrrrr@{\hspace{4pt}}cccccccc@{\hspace{6pt}}cccccc@{}}", r"\toprule",
           r" & & \multicolumn{5}{c}{Mean Test AUC} & & " + gbt.WIN_GROUPS +
           r" & \multicolumn{6}{c}{Speedup over YDF SPO-RF (Exact)} \\", r"\cmidrule(lr){3-7}" + gbt.WIN_RULES + r"\cmidrule(l){17-22}",
           r"Suite & $n$ & \shortstack{YDF SPO-RF\\(Exact)} & \shortstack{YDF AA-RF\\(Exact)} & \shortstack{XGBoost$^\dagger$\\\cite{chen2016xgboost}}"
           r" & \shortstack{\smash[b]{LightGBM}$^\dagger$\\\cite{ke2017lightgbm}} & \shortstack{CatBoost$^\dagger$\\\cite{prokhorenkova2018catboost}} & & "
           + gbt.WIN_HEADS + r" & \shortstack{YDF AA-RF\\(Exact)} & \shortstack{YDF AA-RF\\(Pre-Hist.)} & \shortstack{XGB (Exact,\\per level)} & \shortstack{XGB\\(Hist.)} & LGBM & CatB \\", r"\midrule"]
    sec = lambda s: r"\multicolumn{22}{@{}l}{\textit{%s}} \\" % s
    cls, reg = [r for r in rows if r["metric"] == "auc_edge"], [r for r in rows if r["metric"] != "auc_edge"]
    for name, rs, best in (("Classification (AUC)", cls, max), ("Regression (RMSE / label std)", reg, min)):
        out.append(sec(name))
        for r in rs:
            cnt = [str(v) for p in zip(r["beaten"], r["beats"]) for v in p] + ["---", "---"]
            out.append(" & ".join([r["label"], str(r["n"]), *scores(r["score"], best), "", *cnt, *map(x, r["speed"]), "---"]) + r" \\")
        out.append(r"\midrule")
    out.append(sec("Large single datasets, classification (AUC)"))
    for r in large:
        out.append(" & ".join([r["label"], "1", *scores(r["score"], max), "", *["---"] * 8, *map(x, r["speed"]), "---"]) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=str(RUN / "cells.csv"))
    ap.add_argument("--tex", action="store_true", help="write the paper body (refuses incomplete cells)")
    a = ap.parse_args()
    c = pd.read_csv(a.cells)
    if "rep" not in c:  # 2026-12-29 run: one seed per timing repeat
        c["rep"] = c.seed
    if c.duplicated(["suite", "dataset", "fold", "seed", "rep", "arm", "phase"]).any() or (c[c.phase == "timing"].threads != 48).any():
        sys.exit("ERROR: duplicate cells or timing cells without 48 threads")
    ds = per_dataset(c)
    rows, large = list(suite_rows(ds)), list(large_rows())
    f = lambda v: "  ".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in v)
    for r in rows:
        print(f"{r['label']:32s} n={r['n']}/{r['n_time']}  score {f(r['score'])} | beaten {f(r['beaten'])} | beats {f(r['beats'])} | speedup {f(r['speed'])} | out {r['left_out']}")
    for r in large:
        print(f"{r['label']:32s} score {f(r['score'])} | speedup {f(r['speed'])}")
    for r in ds:
        if r["bad"]:
            print("not OK:", r["suite"], r["dataset"], r["bad"])
    if a.tex:
        miss = [(r["suite"], r["dataset"]) for r in ds if any(m not in r and m not in r["bad"] for m in ["spo", *METHODS]) and r["dataset"] != "epsilon"]
        if miss:
            sys.exit(f"ERROR: incomplete cells: {miss[:8]}")
        OUT.write_text(tex(rows, large)); print(f"wrote {OUT}")
    else:
        print(tex(rows, large))


if __name__ == "__main__":
    main()
