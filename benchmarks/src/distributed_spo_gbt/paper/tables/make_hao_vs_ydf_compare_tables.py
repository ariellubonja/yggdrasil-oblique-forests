#!/usr/bin/env python3
"""Hao vs YDF parameter comparison table BODIES (tabular only) for sec:accuracy-hao-vs-ydf-params:
tab:accuracy-hao-vs-ydf-params-single-machine (three bodies: SPAA + wide, CC18, multiclass + regression),
tab:accuracy-hao-vs-ydf-params-distributed and tab:accuracy-spo-vs-aa-single-machine (Hao SPO vs AA with check marks, every
dataset incl. the screen picks, two halves side by side, --spo_aa_pages floats). AA-GBT shows only the YDF column: Hao's
settings do not touch AA.
SPAA paper eval: YDF = kdd28_ydf seeds 1-5, Hao = kdd28_hao seeds 1-5. Wide dataset eval: YDF = --wide_ydf_seeds (seed 1).
CC18, multiclass (majority-vs-rest) and regression (test RMSE): both profiles seeds 1-5. Cell = mean over seeds of the
fold-averaged score, +- = sample std (ddof=1) over seeds of that score (since 2026-11-21, before: std over folds of the
seed-averaged score). No +- with 1 seed or when every seed scores the same. Run from the repo root."""
import argparse, pathlib, sys
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "params"))
sys.path.insert(0, str(HERE))
import params as kdd28  # noqa: E402
import evalsuite  # noqa: E402
import make_paper_tables as mpt  # noqa: E402  (ds_label, _delta_color, sources, shapes/categoricals)

ROOT = HERE.parents[4]
R = ROOT / "benchmarks/results/kdd28/runs"
OUT = ROOT / "paper/distributed_spo_gbt_kdd28/tables"
FLOAT = "benchmarks/results/kdd28/floats/accuracy/tab-accuracy-hao-vs-ydf-params-single-machine"
YDF, HAO = "kdd28_ydf", "kdd28_hao"
SEEDS = (1, 2, 3, 4, 5)
DIST_ARMS = ["distacc_single_spo", "distacc_single_aa", "distacc_spo", "distacc_aa"]
SINGLE_ARMS = ["distacc_single_spo", "distacc_single_aa", "distacc_single_aa_spo"]
INPUTS = {  # (profile, csv, profile arms in it), SPAA paper eval
    "ydf": (YDF, R / "2026-11-03_distacc/results.csv", DIST_ARMS),
    "ydf_aaspo": (YDF, R / "2026-11-04_distacc_aaspo/distacc_aaspo.csv", ["distacc_single_aa_spo"]),
    **{f"ydf_s{s}": (YDF, R / f"2026-11-20_ydf_seeds/seed{s}/distacc/results.csv", DIST_ARMS) for s in (2, 3, 4, 5)},
    **{f"ydf_aaspo_s{s}": (YDF, R / f"2026-11-20_ydf_seeds/seed{s}/distacc_aaspo/results.csv", ["distacc_single_aa_spo"])
       for s in (2, 3, 4, 5)},
    "hao": (HAO, R / "2026-11-06_hao_seeds/distacc/results.csv", DIST_ARMS),
    "hao_aaspo": (HAO, R / "2026-11-06_hao_seeds/distacc_aaspo/results.csv", ["distacc_single_aa_spo"]),
}
WIDE_INPUTS = {  # wide dataset eval: kdd28_ydf has seed 1 only
    "ydf": (YDF, R / "2026-11-04_wide_eval/distacc/results.csv", DIST_ARMS),
    "ydf_aaspo": (YDF, R / "2026-11-04_wide_eval/distacc_aaspo/results.csv", ["distacc_single_aa_spo"]),
    "hao": (HAO, R / "2026-11-06_hao_seeds/wide_eval/distacc/results.csv", DIST_ARMS),
    "hao_aaspo": (HAO, R / "2026-11-06_hao_seeds/wide_eval/distacc_aaspo/results.csv", ["distacc_single_aa_spo"]),
}
CC18_ARM = {"cc18_spo": "single:SPO", "cc18_aa_spo": "single:AA+SPO", "cc18_aa": "single:AA"}
CC18_INPUTS = {  # 2026-11-20: kdd28_cc18_10fold, both profiles seeds 1-5 (Hao: SPO arms only)
    **{f"ydf_s{s}": (YDF, R / f"2026-11-20_cc18_seeds/{YDF}/seed{s}/cc18/results.csv", list(CC18_ARM)) for s in SEEDS},
    **{f"hao_s{s}": (HAO, R / f"2026-11-20_cc18_seeds/{HAO}/seed{s}/cc18/results.csv", ["cc18_spo", "cc18_aa_spo"])
       for s in SEEDS},
}
# 2026-11-23: wide AutoML Benchmark sets the wide real-dataset screen selected, Hao SPO vs AA only (user: no YDF SPO, no AA+SPO)
SC = R / "2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao"
AUTOML_INPUTS = {**{f"hao_s{s}": (HAO, SC / f"{HAO}/seed{s}/distacc_stamped/results.csv", ["distacc_single_spo", "distacc_spo"]) for s in SEEDS},
                 **{f"ydf_s{s}": (YDF, SC / f"{YDF}/seed{s}/distacc_stamped/results.csv", ["distacc_single_aa"]) for s in SEEDS}}
AUTOML_SEL, AUTOML_SHAPES = SC / "derived/candidates_per_dataset.csv", SC / "derived/what_changed.csv"
# 2026-11-29: 3 synthetic trunks of the trunk shape x generator screen (user pick), Hao SPO vs AA only, display names
TR = R / "2026-11-23_trunk_shape_and_generator_screen_spo_vs_aa_hao"
TRUNK_INPUTS = {**{f"hao_s{s}": (HAO, TR / f"{HAO}/seed{s}/distacc_stamped/results.csv", ["distacc_single_spo"]) for s in SEEDS},
                **{f"ydf_s{s}": (YDF, TR / f"{YDF}/seed{s}/distacc_stamped/results.csv", ["distacc_single_aa"]) for s in SEEDS}}
TRUNK_SEL, TRUNK_SHAPES = TR / "derived/trunk_per_dataset.csv", TR / "what_changed.csv"
TRUNKS = {"trunk_shift_n16000_f256_k256_auc90_rho0": "Trunk-Linear", "trunk_mix_n16000_f256_k256_auc90_rho0": "Trunk-Mixture",
          "trunk_shift_n100000_f1024_k256_auc90_rho0": "Trunk-Linear"}
# 2026-11-30: BeyondArena sets that pass rule F in the BeyondArena screen, Hao SPO vs AA only.
# Classification rows in the CC18 body, regression rows in the mc_reg body.
BA = R / "2026-11-30_beyondarena_candidates_spo_vs_aa_hao"
BA_CLS, BA_REG = ["covertype", "kick"], ["rossmann_store_sales", "mercedes_benz_greener_manufacturing"]
BA_SHORT = {"rossmann_store_sales": "rossmann", "mercedes_benz_greener_manufacturing": "mercedes_benz"}


def _ba_inputs(dsets, table):
    return {**{f"hao_s{s}_{d}": (HAO, BA / f"cells/{HAO}/seed{s}/{d}/{table}/results.csv", ["distacc_single_spo"])
               for s in SEEDS for d in dsets},
            **{f"ydf_s{s}_{d}": (YDF, BA / f"cells/{YDF}/seed{s}/{d}/{table}/results.csv", ["distacc_single_aa"])
               for s in SEEDS for d in dsets}}


BA_CLS_INPUTS, BA_REG_INPUTS = _ba_inputs(BA_CLS, "distacc_stamped"), _ba_inputs(BA_REG, "reg")
BA_SEL, BA_SHAPES = BA / "derived/candidates_per_dataset.csv", BA / "derived/what_changed.csv"
# 2026-12-01: all 24 wide-and-tall candidates (user), rule-F check marks from select_wide_tall_candidates.py, Hao SPO vs AA, mc_reg body
WT = R / "2026-11-23_wide_tall_candidates_spo_vs_aa_hao"
WT_CLS = ["amex_last_statement", "bnp_paribas", "bosch", "college_scorecard", "crop_mapping", "emnist_balanced", "ieee_cis_fraud",
          "istella", "kdd98", "kitsune", "kuzushiji49", "mslr_web30k", "nbaiot", "porto_seguro_lgb", "prostate", "springleaf", "top_tagging"]
WT_REG = ["allstate_claims", "cooking_time_full", "delivery_eta_full", "loan_default", "maps_routing_full", "weather_full", "yolanda"]
WT_CLS_INPUTS, WT_REG_INPUTS = (
    {**{f"hao_s{s}_{d}": (HAO, WT / f"cells/{HAO}/seed{s}/{d}/{t}/results.csv", ["distacc_single_spo"]) for s in SEEDS for d in ds},
     **{f"ydf_s{s}_{d}": (YDF, WT / f"cells/{YDF}/seed{s}/{d}/{t}/results.csv", ["distacc_single_aa"]) for s in SEEDS for d in ds}}
    for ds, t in ((WT_CLS, "distacc_stamped"), (WT_REG, "reg")))
WT_SEL, WT_SHAPES = WT / "derived/candidates_per_dataset.csv", WT / "derived/what_changed.csv"
# 2026-12-02: HIGGS, SUSY, YouTube-8M rule-F run (user), Hao SPO vs AA, shipped holdout, wide_tall body
HS = R / "2026-12-01_higgs_susy_youtube8m_spo_vs_aa_hao"
HS_CLS, HS_SHORT = ["higgs", "susy", "youtube8m"], {"higgs": "HIGGS", "susy": "SUSY", "youtube8m": "YouTube-8M"}
HS_INPUTS = {**{f"hao_s{s}_{d}": (HAO, HS / f"cells/{HAO}/seed{s}/{d}/distacc_stamped/results.csv", ["distacc_single_spo"])
                for s in SEEDS for d in HS_CLS},
             **{f"ydf_s{s}_{d}": (YDF, HS / f"cells/{YDF}/seed{s}/{d}/distacc_stamped/results.csv", ["distacc_single_aa"])
                for s in SEEDS for d in HS_CLS}}
HS_SEL, HS_SHAPES = HS / "derived/candidates_per_dataset.csv", HS / "derived/what_changed.csv"
X = R / "2026-11-20_regression_multiclass_tabarena_tabred"
MC_INPUTS = {  # TabArena multiclass, majority-vs-rest (kdd28_tabarena_multiclass)
    **{f"ydf_s{s}": (YDF, X / f"{YDF}/seed{s}/distacc/results.csv", SINGLE_ARMS[:2]) for s in SEEDS},
    **{f"ydf_aaspo_s{s}": (YDF, X / f"{YDF}/seed{s}/distacc_aaspo/results.csv", SINGLE_ARMS[2:]) for s in SEEDS},
    **{f"hao_s{s}": (HAO, X / f"{HAO}/seed{s}/distacc/results.csv", SINGLE_ARMS[:1]) for s in SEEDS},
    **{f"hao_aaspo_s{s}": (HAO, X / f"{HAO}/seed{s}/distacc_aaspo/results.csv", SINGLE_ARMS[2:]) for s in SEEDS},
}
REG_INPUTS = {  # TabArena + TabReD regression (kdd28_regression), test RMSE
    **{f"ydf_s{s}": (YDF, X / f"{YDF}/seed{s}/reg/results.csv", SINGLE_ARMS) for s in SEEDS},
    **{f"hao_s{s}": (HAO, X / f"{HAO}/seed{s}/reg/results.csv", ["distacc_single_spo", "distacc_single_aa_spo"]) for s in SEEDS},
}
WIDE_SHAPES = "benchmarks/results/kdd28/floats/accuracy/tab-accuracy-hao-vs-ydf-params-single-machine/derived/wide_shapes.csv"
GEN = "% auto-generated by benchmarks/src/distributed_spo_gbt/paper/tables/make_hao_vs_ydf_compare_tables.py -- regenerate, do not hand-edit\n"
PM = ("% +-: sample std (ddof=1) over seeds of the score averaged over CV folds (1-holdout sets: the holdout score), "
      "none with 1 seed or identical seeds (since 2026-11-21, before: std over folds)\n")


def rel(d):
    return " + ".join(str(v[1].relative_to(ROOT / "benchmarks")) for v in d.values())


def seeds_text(s):
    return f"seed {s[0]}" if len(s) == 1 else "seeds " + (f"{s[0]}-{s[-1]}" if s == list(range(s[0], s[-1] + 1)) else ",".join(map(str, s)))


def load(inputs, key, arm_map=None):
    """rc==0 rows, stamp-checked against the profile and the declared eval suite (exit 2 on drift or gaps)."""
    prof, path, arms = inputs[key]
    x = pd.read_csv(path)
    x = x[x.rc == 0]
    if prof == HAO and arm_map:  # Hao AA cells (identical to YDF AA) are never shown
        x = x[x.arm.map(arm_map) != "single:AA"]
    kdd28.check_frame(x, prof, arms, path.name)
    return x.assign(arm=x.arm.map(arm_map)) if arm_map else x


def load_all(inputs, side, arm_map=None):
    return pd.concat([load(inputs, k, arm_map) for k in inputs if k.startswith(side)])


def per_seed(x, seeds, metric="test_auc"):
    """(dataset, fold, arm, seed) rows with m = metric, after checking every (dataset, fold, arm) has exactly `seeds`
    (exit 2 otherwise), so every seed has every fold."""
    got = x.groupby(["dataset", "fold", "arm"]).seed.agg(lambda v: sorted(int(t) for t in v))
    bad = got[got.map(lambda v: v != seeds)]
    if len(bad):
        sys.exit(f"ERROR: {len(bad)} cells lack seeds {seeds} or repeat one, e.g. {bad.index[0]}: {bad.iloc[0]}")
    return x[["dataset", "fold", "arm", "seed", metric, "train_s"]].rename(columns={metric: "m"})


def stats(f, arm):
    """dataset -> mean (folds of the seed means), count (folds), time (mean train_s), std (ddof=1 over seeds of the
    fold-mean score score_s), nseed. Balanced seeds x folds: mean == mean over seeds of score_s (asserted)."""
    a = f[f.arm == arm]
    g = a.groupby(["dataset", "fold"], as_index=False)[["m", "train_s"]].mean().groupby("dataset")
    score = a.groupby(["dataset", "seed"]).m.mean().groupby("dataset")
    out = g.m.agg(["mean", "count"]).assign(time=g.train_s.mean(), nseed=score.size(),
                                            std=score.std(ddof=1).where(score.nunique() > 1, 0.0))
    if ((out["mean"] - score.mean()).abs() > 1e-12 * out["mean"].abs().clip(lower=1)).any():
        sys.exit(f"ERROR: {arm}: fold-then-seed mean differs from seed-then-fold mean (unbalanced cells)")
    return out


def tiny_sd(sd, text):
    """A nonzero std that prints as all zeros shows as "<" + the smallest printed unit (".0000" -> "<.0001")."""
    return "<" + text[:-1] + "1" if sd > 0 and not any(c in "123456789" for c in text) else text


def num(v, rmse, dec=None):
    """AUC: .xxxx (1.0000 kept whole). RMSE: 4 significant digits, or `dec` decimals (the std follows its mean)."""
    if not rmse:
        t = f"{v:.4f}"
        return t[1:] if t.startswith("0.") else t
    if dec is not None:
        return f"{v:,.{dec}f}".replace(",", "{,}")
    return f"{v:,.0f}".replace(",", "{,}") if abs(v) >= 1000 else f"{v:#.4g}".rstrip(".")


def cell(r, bold, pre="", rmse=False):
    mu = num(r["mean"], rmse)
    dec = (len(mu.split(".")[1]) if "." in mu else 0) if rmse else None
    pm = r["nseed"] > 1 and r["std"] != 0  # seed std, none for 1 seed or identical seeds
    sd = (r"$_{\pm" + tiny_sd(r["std"], num(r["std"], rmse, dec)) + "}$") if pm else r"\phantom{$_{\pm.0000}$}"
    c = (r"{\boldmath\textbf{" + mu + sd + "}}" if pm else r"\textbf{" + mu + "}" + sd) if bold else mu + sd
    return pre + c


def delta(v, ref, rmse):
    """Color value: AUC gain in 1e-3, RMSE reduction in % of the AA RMSE (blue = SPO beats AA, user 2026-12-01)."""
    return (ref - v) / ref * 100 if rmse else (v - ref) * 1e3


def mean_row(name, cols, sub, scale=None, pad=0):
    """Mean over `sub` per column, colored against the AA column. scale: dataset -> label std (mean RMSE / std)."""
    f = (lambda s: (s.loc[sub, "mean"] / pd.Series(scale)[sub]).mean()) if scale else (lambda s: s.loc[sub, "mean"].mean())
    avg = [round(f(s), 4) if s is not None and set(sub) <= set(s.index) else None for s, _ in cols]
    refm = [round(f(r), 4) if r is not None and set(sub) <= set(r.index) else None for _, r in cols]
    top_v = (min if scale else max)(v for v in avg if v is not None)
    return name + " & " + " & ".join(
        "--" if v is None else (mpt._delta_color(delta(v, rv, bool(scale))) if rv is not None else "")
        + (r"\textbf{%s}" if v == top_v else "%s") % f"{v:.4f}"[(0 if v >= 1 else 1):] for v, rv in zip(avg, refm)) + " &" * pad + r" \\"


def load_checks(path):
    """(profile, suite, dataset) -> passes the recommended "SPO clearly beats AA" rule (select_spo_clearly_beats_aa.py)."""
    x = pd.read_csv(ROOT / path)
    return {(r.profile, r.suite, r.dataset): bool(r.pass_rec) for r in x.itertuples()}


BOTH = set()  # datasets in both the TabArena and the CC18 suite (same data, other folds): "$^{*}$" after the name (user 2026-12-01)


def body(hdr, groups, blocks, joint, setup, stretch=1.0, checks=None):
    """groups: [(top label, [sub labels])]. blocks: [(cols, folds, by_source, mean label, scale)], cols = [(stats,
    AA stats to color against or None)] in header order, by_source = [(italic heading, datasets)], scale = None (AUC)
    or dataset -> label std (RMSE, lower is better). Each block ends with its mean and mean-time rows. joint: label of
    a mean over every block's datasets, or None. checks: load_checks() dict, adds a YDF/Hao check-mark column group
    keyed by each block's suite (6th block field)."""
    ncol = sum(len(cs) for _, cs in groups)
    if checks is not None:
        groups = groups + [(r"\shortstack{SPO clearly\\beats AA}", ["YDF", "Ours"])]
    nchk = 2 if checks is not None else 0
    head = [r"\renewcommand{\arraystretch}{%g}%%" % stretch] if stretch != 1 else []  # local to the float's minipage
    head += [r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "".join("|" + ("c" if checks is not None and gi == len(groups) - 1 else "r") * len(cs)
                                     for gi, (_, cs) in enumerate(groups)) + "}",
             r"\toprule"]
    top, rules, j = [], [], 2
    for lab, cs in groups:
        top.append(r"\multicolumn{%d}{c}{%s}" % (len(cs), lab))
        rules.append(r"\cmidrule(lr){%d-%d}" % (j, j + len(cs) - 1))
        j += len(cs)
    head += [" & " + " & ".join(top) + r" \\", "".join(rules),
             "Dataset & " + " & ".join(r"\multicolumn{1}{c}{" + s + "}" for _, cs in groups for s in cs) + r" \\",
             r"\midrule"]
    rows = []
    sec = lambda x: f"{x:,.0f}".replace(",", "{,}") if x >= 10 else f"{x:.1f}"  # noqa: E731
    for bi, (cols, folds, by_source, mean_name, scale, suite) in enumerate(blocks):
        assert len(cols) == ncol
        rmse = scale is not None
        if bi:
            rows.append(r"\midrule")
        for src, datasets in by_source:
            rows.append(mpt.source_row(src, ncol + nchk + 1))
            for ds in datasets:
                have = [s.loc[ds, "mean"] for s, _ in cols if s is not None and ds in s.index]
                best, out = (min if rmse else max)(have), []
                for s, ref in cols:
                    if s is None or ds not in s.index:
                        out.append("--")
                        continue
                    r = s.loc[ds]
                    if r["count"] != folds[ds]:
                        sys.exit(f"ERROR: {ds}: {int(r['count'])} folds, suite has {folds[ds]}")
                    pre = mpt._delta_color(delta(r["mean"], ref.loc[ds, "mean"], rmse)) if ref is not None and ds in ref.index else ""
                    out.append(cell(r, r["mean"] == best, pre, rmse))
                if checks is not None:
                    for prof in (YDF, HAO):
                        if (prof, suite, ds) not in checks:
                            sys.exit(f"ERROR: {prof} {suite} {ds}: no row in the SPO-beats-AA selection")
                        v = checks[prof, suite, ds]  # None: that profile's SPO was not run on this set
                        out.append("--" if v is None else r"\checkmark" if v else "")
                rows.append(mpt.ds_label(ds, "$^{*}$" if ds in BOTH else "") + " & " + " & ".join(out) + r" \\")
        alld = [d for _, ds in by_source for d in ds]  # mean over datasets of the per-dataset mean train_s
        rows += [r"\midrule", mean_row(mean_name, cols, alld, scale, nchk),
                 "Mean time (s) & " + " & ".join("--" if s is None else sec(s.loc[alld, "time"].mean()) for s, _ in cols)
                 + " &" * nchk + r" \\"]
    tail = [r"\bottomrule", r"\end{tabular}}"]
    allds = [d for b in blocks for _, ds in b[2] for d in ds]
    if len(set(allds)) != len(allds):
        sys.exit("ERROR: a dataset sits in two blocks")
    if joint:
        cat = lambda fs: None if any(f is None for f in fs) else pd.concat(fs)  # noqa: E731
        jcols = [(cat([b[0][i][0] for b in blocks]), cat([b[0][i][1] for b in blocks])) for i in range(ncol)]
        tail = [r"\midrule", mean_row(joint, jcols, allds, pad=nchk)] + tail
    return kdd28.add_setup(GEN + PM + hdr + "\n".join(head + rows + tail) + "\n", setup)


def spo_aa_block(spo, aa, folds, by_source, mean_name, scale, suite, checks):
    """tab:accuracy-spo-vs-aa-single-machine units of one block: ("head", text), ("row", 4 cells), ("mean", 4 cells).
    SPO = Hao, AA = YDF (AA ignores Hao's settings). Labels resolve now, while this block's shapes are loaded."""
    rmse, units, alld = scale is not None, [], []
    for head, datasets in by_source:
        units.append(("head", head))
        for d in datasets:
            for s in (spo, aa):
                if s.loc[d, "count"] != folds[d]:
                    sys.exit(f"ERROR: {d}: {int(s.loc[d, 'count'])} folds, suite has {folds[d]}")
            vs, va = spo.loc[d, "mean"], aa.loc[d, "mean"]
            best = (min if rmse else max)(vs, va)
            if checks is not None and (HAO, suite, d) not in checks:
                sys.exit(f"ERROR: {HAO} {suite} {d}: no row in the SPO-beats-AA selection")
            ok = checks.get((HAO, suite, d)) if checks is not None else None
            units.append(("row", [mpt.ds_label(d, "$^{*}$" if d in BOTH else ""),
                                  cell(spo.loc[d], vs == best, mpt._delta_color(delta(vs, va, rmse)), rmse),
                                  cell(aa.loc[d], va == best, "", rmse), r"\checkmark" if ok else ""]))
            alld.append(d)
    m = mean_row(mean_name, [(spo, aa), (aa, None)], alld, scale)
    return units + [("mean", m[:-len(r" \\")].split(" & ") + [""])]


GAP = r"@{\hspace{1.5em}}"


def two_up(units, pages, stretch, hdr, setup):
    """Bodies of `pages` floats, each two side-by-side halves of one 8-column tabular (same scale both sides).
    Splits balance row counts. A half that starts mid-block repeats the block heading with "(cont.)"."""
    n, k = len(units), 2 * pages
    cuts = [0]
    for i in range(1, k):
        c = max(round(n * i / k), cuts[-1] + 1)
        while c < n and units[c][0] == "mean":  # the mean row stays with its block
            c += 1
        while c - 1 > cuts[-1] and units[c - 1][0] == "head":  # no heading at the foot of a half
            c -= 1
        cuts.append(c)
    cuts.append(n)
    halves, cur = [], None
    for a, b in zip(cuts, cuts[1:]):
        h = list(units[a:b])
        if h and h[0][0] != "head" and cur is not None:
            h.insert(0, ("head", cur + " (cont.)"))
        halves.append(h)
        cur = next((t for kind, t in reversed(units[:b]) if kind == "head"), cur)

    def seg(u, right):
        if u is None:
            return " & & & "
        kind, x = u
        if kind == "head":
            return r"\multicolumn{4}{@{}l%s}{\textit{%s}}" % ("" if right else GAP, x)
        return " & ".join(x)

    hd = r"Dataset & SPO-GBT & AA-GBT & \shortstack{SPO clearly\\beats AA}"
    out = []
    for p in range(pages):
        L, R = halves[2 * p], halves[2 * p + 1]
        lines = [r"\renewcommand{\arraystretch}{%g}%%" % stretch] if stretch != 1 else []
        lines += [r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrc" + GAP + "lrrc}", r"\toprule",
                  hd + " & " + hd + r" \\", r"\cmidrule(lr){1-4}\cmidrule(lr){5-8}"]
        for i in range(max(len(L), len(R))):
            l, r = (L[i] if i < len(L) else None), (R[i] if i < len(R) else None)
            rule = lambda u: u is not None and i > 0 and u[0] in ("head", "mean")  # noqa: E731
            # \cline adds no vertical space, so the rows of both halves stay level (a \cmidrule would push both)
            rules = (r"\cline{1-4}" if rule(l) else "") + (r"\cline{5-8}" if rule(r) else "")
            if rules:
                lines.append(rules)
            lines.append(seg(l, False) + " & " + seg(r, True) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}}"]
        out.append(kdd28.add_setup(GEN + PM + hdr + "\n".join(lines) + "\n", setup))
    return out


def suite_arg(s):
    try:
        evalsuite.load_suite(s)
    except KeyError as e:
        raise argparse.ArgumentTypeError(e.args[0])
    return s


def set_shapes(shapes_csv, cats_csv, only=None):
    """mpt.SHAPES / mpt.CATS from dataset,rows,features and dataset,categorical,features CSVs (repo-relative)."""
    for d, r in pd.read_csv(ROOT / shapes_csv).drop_duplicates("dataset").set_index("dataset").iterrows():
        if only is None or d in only:
            mpt.SHAPES[d] = (int(r.rows), int(r.features))
    for d, r in pd.read_csv(ROOT / cats_csv).drop_duplicates("dataset").set_index("dataset").iterrows():
        if only is None or d in only:
            mpt.CATS[d] = (int(r.categorical), int(r.features))


def check_float_inputs(*input_dicts):
    """Exit 2 unless every input CSV is listed in the float's inputs.txt (the gate checks the files it names)."""
    listed = {l.split("#")[0].strip() for l in (ROOT / FLOAT / "inputs.txt").read_text().splitlines()} - {""}
    miss = sorted({str(v[1].relative_to(ROOT)) for d in input_dicts for v in d.values()} - listed)
    if miss:
        print(f"ERROR: {len(miss)} input CSVs missing from {FLOAT}/inputs.txt, e.g. {miss[0]}", file=sys.stderr)
        sys.exit(2)


def load_subset(inputs, ds, suite, metric="test_auc"):
    """(YDF frame, Hao frame, folds) of datasets `ds`, checked against `suite` as a row subset, seeds 1-5 everywhere."""
    kdd28._declare_eval(suite, __file__)
    kdd28._EVAL["subset"] = set(ds)
    def side(s):  # files of one "<side>_s<seed>" key prefix are checked as one frame (BeyondArena: one CSV per dataset)
        grp = {}
        for k, (prof, path, arms) in inputs.items():
            if k.startswith(s):
                x = pd.read_csv(path)
                g = grp.setdefault("_".join(k.split("_")[:2]), [prof, arms, [], []])
                g[2].append(x[(x.rc == 0) & x.dataset.isin(ds)])
                g[3].append(path.name)
        xs = [pd.concat(fs) for _, _, fs, _ in grp.values()]
        for (prof, arms, _, names), x in zip(grp.values(), xs):
            kdd28.check_frame(x, prof, arms, "+".join(dict.fromkeys(names)))
        return per_seed(pd.concat(xs), list(SEEDS), metric)
    ay, ah = side("ydf"), side("hao")
    kdd28._EVAL["subset"] = None
    return ay, ah, {d: len(f) for d, f in evalsuite.load_suite(suite)["datasets"].items() if d in ds}


def load_automl(suite):
    """(selection, datasets, YDF frame, Hao frame, folds) of the AutoML sets: the screen's selected_a classification rows."""
    sel = pd.read_csv(AUTOML_SEL)
    ads = sorted(sel[sel.selected_a & (sel.metric == "auc_edge")].dataset, key=str.lower)
    return (sel, ads, *load_subset(AUTOML_INPUTS, ads, suite))


def load_trunks(suite):
    """(rule-F pass per trunk, datasets, YDF frame, Hao frame, folds) of the TRUNKS picks. Every pick must pass rule F."""
    sel = pd.read_csv(TRUNK_SEL).set_index("dataset")
    tds = list(TRUNKS)
    if not sel.loc[tds, "pass_a"].astype(bool).all():
        print(f"ERROR: a picked trunk fails rule F: {sel.loc[tds, 'pass_a'].to_dict()}", file=sys.stderr)
        sys.exit(2)
    for d, r in pd.read_csv(TRUNK_SHAPES).set_index("dataset").loc[tds].iterrows():
        mpt.SHAPES[d], mpt.CATS[d], mpt.SHORT[d] = (int(r.rows), int(r.features)), (0, int(r.features)), TRUNKS[d]
    return (sel.loc[tds, "pass_a"].astype(bool).to_dict(), tds, *load_subset(TRUNK_INPUTS, tds, suite))


def load_beyondarena(suite, dsets, inputs, metric, sel_csv=BA_SEL, shapes_csv=BA_SHAPES, picks_only=True):
    """(rule-F selection, label std, YDF frame, Hao frame, folds) of BeyondArena (or wide-tall) sets. picks_only: all must be selected_a."""
    sel = pd.read_csv(sel_csv).set_index("dataset")
    if picks_only and not sel.loc[dsets, "selected_a"].astype(bool).all():
        print(f"ERROR: a pick fails rule F: {sel.loc[dsets, 'selected_a'].to_dict()}", file=sys.stderr)
        sys.exit(2)
    shp = pd.read_csv(shapes_csv).set_index("dataset").loc[dsets]
    for d, r in shp.iterrows():
        mpt.SHAPES[d], mpt.CATS[d] = (int(r.rows), int(r.features)), (int(r.categorical_encoded), int(r.features))
        if d in BA_SHORT:
            mpt.SHORT[d] = BA_SHORT[d]
    return (sel.loc[dsets, "selected_a"].astype(bool).to_dict(), shp.label_std.to_dict(),
            *load_subset(inputs, dsets, suite, metric))


def automl_shapes(ads):
    for d, r in pd.read_csv(AUTOML_SHAPES).set_index("dataset").loc[ads].iterrows():
        mpt.SHAPES[d], mpt.CATS[d] = (int(r.rows), int(r.features)), (int(r.categorical_encoded), int(r.features))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--eval_suite", default="kdd28_tabarena33", type=lambda s: kdd28._declare_eval(s, __file__))
    ap.add_argument("--wide_eval_suite", default="kdd28_wide_datasets", type=suite_arg,
                    help="suite of the second block, declared (strict checks) while its inputs load")
    ap.add_argument("--cc18_eval_suite", default="kdd28_cc18_10fold", type=suite_arg)
    ap.add_argument("--mc_eval_suite", default="kdd28_tabarena_multiclass", type=suite_arg)
    ap.add_argument("--reg_eval_suite", default="kdd28_regression", type=suite_arg)
    ap.add_argument("--automl_eval_suite", default="kdd28_wide_real_candidates", type=suite_arg,
                    help="suite of the CC18 body's AutoML block (row subset: the screen's selected sets)")
    ap.add_argument("--trunk_eval_suite", default="kdd28_trunk_generator_screen", type=suite_arg,
                    help="suite of the CC18 body's synthetic trunk block (row subset: TRUNKS)")
    ap.add_argument("--beyondarena_eval_suite", default="kdd28_beyondarena_candidates", type=suite_arg,
                    help="suite of the BeyondArena blocks (row subset: BA_CLS in the CC18 body, BA_REG in the mc_reg body)")
    ap.add_argument("--wide_tall_eval_suite", default="kdd28_wide_tall_candidates", type=suite_arg,
                    help="suite of the wide-and-tall blocks (all 24 sets: WT_CLS + WT_REG, mc_reg body)")
    ap.add_argument("--tall_eval_suite", default="kdd28_higgs_susy_youtube8m", type=suite_arg,
                    help="suite of the HIGGS/SUSY/YouTube-8M block (wide_tall body)")
    ap.add_argument("--wide_ydf_seeds", default="1", help="comma list: kdd28_ydf seeds every wide cell must have")
    ap.add_argument("--dataset_shapes", default=mpt.SHAPES_CSV)
    ap.add_argument("--wide_dataset_shapes", default=WIDE_SHAPES, help="dataset,rows,features of the wide block")
    ap.add_argument("--dataset_categoricals", default=mpt.CATS_CSV)
    ap.add_argument("--derived", default=FLOAT + "/derived", help="cc18_/extra_{shapes,categoricals}.csv, extra_label_std.csv")
    ap.add_argument("--single_arraystretch", type=float, default=1.0, help="row height factor, single-machine bodies")
    ap.add_argument("--dist_arraystretch", type=float, default=1.0, help="row height factor, distributed body")
    ap.add_argument("--spo_aa_pages", type=int, default=2, help="floats of tab:accuracy-spo-vs-aa-single-machine")
    ap.add_argument("--spo_aa_arraystretch", type=float, default=1.0, help="row height factor, SPO vs AA bodies")
    ap.add_argument("--beats_aa", default=FLOAT + "/derived/spo_clearly_beats_aa_per_dataset.csv",
                    help="select_spo_clearly_beats_aa.py output: check-mark column, empty string = no column")
    a = ap.parse_args()
    check_float_inputs(INPUTS, WIDE_INPUTS, CC18_INPUTS, AUTOML_INPUTS, TRUNK_INPUTS, MC_INPUTS, REG_INPUTS,
                       BA_CLS_INPUTS, BA_REG_INPUTS, WT_CLS_INPUTS, WT_REG_INPUTS, HS_INPUTS)
    chk = load_checks(a.beats_aa) if a.beats_aa else None
    spec, wspec = evalsuite.load_suite(a.eval_suite), evalsuite.load_suite(a.wide_eval_suite)
    cspec, mspec, rspec = (evalsuite.load_suite(s) for s in (a.cc18_eval_suite, a.mc_eval_suite, a.reg_eval_suite))
    if set(spec["datasets"]) & set(wspec["datasets"]):
        sys.exit(f"ERROR: --eval_suite and --wide_eval_suite share datasets {sorted(set(spec['datasets']) & set(wspec['datasets']))}")
    fold_n = lambda sp: {d: len(f) for d, f in sp["datasets"].items()}  # noqa: E731
    ydf_seeds = sorted(int(s) for s in kdd28.load_profile(YDF + ".distacc_single_spo")["seeds"])  # 1-5 since 2026-11-20
    hao_seeds = sorted(int(s) for s in kdd28.load_profile(HAO)["seeds"])
    wide_ydf_seeds = sorted(int(s) for s in a.wide_ydf_seeds.split(","))
    if not set(wide_ydf_seeds) <= set(ydf_seeds):
        sys.exit(f"ERROR: --wide_ydf_seeds {wide_ydf_seeds} not in the {YDF} seeds {ydf_seeds}")
    arms = ["distacc_single_spo", "distacc_single_aa", "distacc_single_aa_spo", "distacc_spo", "distacc_aa"]
    setup = kdd28.setup_line(YDF, arms) + "\n" + kdd28.setup_line(HAO, arms)
    y = per_seed(load_all(INPUTS, "ydf"), ydf_seeds)
    h = per_seed(pd.concat([load(INPUTS, "hao"), load(INPUTS, "hao_aaspo")]), hao_seeds)
    kdd28._declare_eval(a.wide_eval_suite, __file__)  # each block's inputs are checked against their own suite
    wy = per_seed(load_all(WIDE_INPUTS, "ydf"), wide_ydf_seeds)
    wh = per_seed(pd.concat([load(WIDE_INPUTS, "hao"), load(WIDE_INPUTS, "hao_aaspo")]), hao_seeds)
    kdd28._declare_eval(a.cc18_eval_suite, __file__)
    cy, ch = (per_seed(load_all(CC18_INPUTS, s, CC18_ARM), list(SEEDS)) for s in ("ydf", "hao"))
    kdd28._declare_eval(a.mc_eval_suite, __file__)
    my, mh = (per_seed(load_all(MC_INPUTS, s), list(SEEDS)) for s in ("ydf", "hao"))
    kdd28._declare_eval(a.reg_eval_suite, __file__)
    ry, rh = (per_seed(load_all(REG_INPUTS, s), list(SEEDS), "test_rmse") for s in ("ydf", "hao"))
    setup += (f"\n% wide block: eval suite {a.wide_eval_suite}, profile {YDF} {seeds_text(wide_ydf_seeds)}, "
              f"profile {HAO} {seeds_text(hao_seeds)}")
    ds, wds = sorted(spec["datasets"]), sorted(wspec["datasets"])
    cds, mds, rds = (sorted(s["datasets"]) for s in (cspec, mspec, rspec))
    BOTH.update(set(ds) & set(cds))
    print(f"in both TabArena and CC18: {sorted(BOTH)}")
    by_src = mpt.sources(ds)
    mpt.sources(wds)  # exits if a wide dataset is in none or several benchmark manifests
    wlab = r"OpenML ${\ge}100$ column datasets"  # user's wording (2026-11-20)
    if wide_ydf_seeds != ydf_seeds:
        k = len(wide_ydf_seeds)
        wlab += rf", \textbf{{YDF-parameter runs have only {k} seed{'s' if k > 1 else ''}}}"
    tabred = {d for d in rds if d in {"cooking-time", "delivery-eta", "maps-routing", "sberbank-housing", "weather"}}
    r_src = [(r"TabArena regression (test RMSE, lower is better, color: \% RMSE change)", [d for d in rds if d not in tabred]),
             (r"TabReD regression (test RMSE)", [d for d in rds if d in tabred])]
    std = pd.read_csv(ROOT / a.derived / "extra_label_std.csv").set_index("dataset")["label_std"].to_dict()
    n = lambda k: f"{k} seed" + ("s" if k > 1 else "")  # noqa: E731
    Y, H = rf"\shortstack{{YDF\\{n(len(ydf_seeds))}}}", rf"\shortstack{{Ours\\{n(len(hao_seeds))}}}"
    single_arms = [("SPO-GBT", "single:SPO", True), ("AA+SPO-GBT", "single:AA+SPO", True), ("AA-GBT", "single:AA", False)]
    dist_arms = [(f"SPO-GBT dist.\\ $W{{=}}{w}$", f"{w}:SPO", True) for w in (1, 4, 8, 16, 32)] + \
                [(r"AA-GBT dist.\ $W{=}4$", "4:AA", False)]

    def cols(spec_arms, yf, hf):  # AA: the YDF column only (Hao's settings do not touch AA, user 2026-11-20)
        aa = stats(yf, next(arm for _, arm, hao in spec_arms if not hao))  # SPO cells colored vs AA (user 2026-12-01)
        return [c for _, arm, hao in spec_arms
                for c in ([(stats(yf, arm), aa), (stats(hf, arm), aa)] if hao else [(stats(yf, arm), None)])]
    groups = lambda spec_arms: [(lab, [Y, H] if hao else [Y]) for lab, _, hao in spec_arms]  # noqa: E731
    hdr = ("% source: IN-PROCESS reruns, YDF = kdd28_ydf mean over seeds 1-5, Hao = kdd28_hao mean over seeds 1-5, SPAA paper eval, "
           + rel(INPUTS) + "\n" f"% source (wide block): YDF = kdd28_ydf mean over {seeds_text(wide_ydf_seeds)}, Hao = kdd28_hao "
           "mean over seeds 1-5, wide dataset eval, " + rel(WIDE_INPUTS) + "\n")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_shapes(a.dataset_shapes, a.dataset_categoricals)
    set_shapes(a.wide_dataset_shapes, a.dataset_categoricals, set(wspec["datasets"]))
    main_blocks = lambda sa: [(cols(sa, y, h), fold_n(spec), by_src, f"Mean ({len(ds)} datasets)", None, "spaa"),  # noqa: E731
                              (cols(sa, wy, wh), fold_n(wspec), [(wlab, wds)], f"Mean ({len(wds)} wide datasets)", None, "wide")]
    S = lambda f: stats(f, "single:SPO")  # noqa: E731
    A = lambda f: stats(f, "single:AA")  # noqa: E731
    # tab:accuracy-spo-vs-aa-single-machine (user 2026-12-05): own float, Hao SPO vs AA, every dataset, two halves per page
    sa = spo_aa_block(S(h), A(y), fold_n(spec), by_src, f"Mean ({len(ds)} datasets)", None, "spaa", chk)
    wseeds = "" if wide_ydf_seeds == ydf_seeds else f", AA-GBT {n(len(wide_ydf_seeds))}"
    sa += spo_aa_block(S(wh), A(wy), fold_n(wspec), [(r"OpenML ${\ge}100$ columns" + wseeds, wds)],
                       f"Mean ({len(wds)} wide datasets)", None, "wide", chk)
    (out / "table_accuracy_hao_vs_ydf_params_single_machine_body.tex").write_text(
        body(hdr, groups(single_arms), main_blocks(single_arms), None, setup, a.single_arraystretch))  # no all-41 mean (user 2026-11-21)
    mpt.SHAPES.clear(), mpt.CATS.clear()  # CC18 shares names with SPAA sets (other files, other shapes)
    set_shapes(f"{a.derived}/cc18_shapes.csv", f"{a.derived}/cc18_categoricals.csv")
    sa += spo_aa_block(S(ch), A(cy), fold_n(cspec), [("OpenML CC18 (10 CV folds)", cds)], f"Mean ({len(cds)} CC18 datasets)",
                       None, "cc18", chk)
    # AutoML block (2026-11-23): Hao SPO and AA only, the screen's selected classification sets, eval-suite subset
    sel, ads, ay, ah, afolds = load_automl(a.automl_eval_suite)
    if set(ads) & set(cds):
        sys.exit(f"ERROR: AutoML block shares datasets with CC18: {sorted(set(ads) & set(cds))}")
    automl_shapes(ads)
    if chk is not None:
        chk.update({(p, "automl", d): (bool(s) if p == HAO else None) for d, s in zip(sel.dataset, sel.selected_a) if d in ads
                    for p in (YDF, HAO)})
    sa += spo_aa_block(S(ah), A(ay), afolds, [(r"OpenML AutoML ${\ge}100$ columns$^{\dagger}$", ads)],
                       f"Mean ({len(ads)} AutoML datasets)", None, "automl", chk)
    # trunk block (2026-11-29): Hao SPO and AA only, 3 synthetic trunks, eval-suite subset, display names from TRUNKS
    tpass, tds, ty, th, tfolds = load_trunks(a.trunk_eval_suite)
    if chk is not None:
        chk.update({(p, "trunk", d): (tpass[d] if p == HAO else None) for d in tds for p in (YDF, HAO)})
    sa += spo_aa_block(S(th), A(ty), tfolds, [("Synthetic trunk", tds)], f"Mean ({len(tds)} trunk datasets)", None, "trunk", chk)
    (out / "table_accuracy_hao_vs_ydf_params_single_machine_cc18_body.tex").write_text(body(
        f"% source: YDF = kdd28_ydf, Hao = kdd28_hao, mean over seeds 1-5, eval suite {a.cc18_eval_suite}, {rel(CC18_INPUTS)}\n",
        groups(single_arms), [(cols(single_arms, cy, ch), fold_n(cspec), [("OpenML CC18 (binary, 10 CV folds)", cds)],
                               f"Mean ({len(cds)} CC18 datasets)", None, "cc18")], None,
        f"% eval suite {a.cc18_eval_suite}, profiles {YDF}.cc18_*, {HAO}.cc18_*, seeds 1-5", a.single_arraystretch))
    mpt.SHAPES.clear(), mpt.CATS.clear()
    set_shapes(f"{a.derived}/extra_shapes.csv", f"{a.derived}/extra_categoricals.csv")
    sa += spo_aa_block(S(mh), A(my), fold_n(mspec), [(r"TabArena multiclass, majority vs.\ rest", mds)],
                       f"Mean ({len(mds)} multiclass datasets)", None, "multiclass", chk)
    sa += spo_aa_block(S(rh), A(ry), fold_n(rspec), [(h_, d_) for h_, (_, d_) in zip(
        ("TabArena regression (RMSE)", "TabReD regression (RMSE)"), r_src) if d_],
        f"Mean RMSE / label std ({len(rds)} datasets)", std, "regression", chk)
    (out / "table_accuracy_hao_vs_ydf_params_single_machine_mc_reg_body.tex").write_text(body(
        f"% source: YDF = kdd28_ydf, Hao = kdd28_hao, mean over seeds 1-5, eval suites {a.mc_eval_suite} + {a.reg_eval_suite}, "
        f"{rel(MC_INPUTS)} + {rel(REG_INPUTS)}\n", groups(single_arms),
        [(cols(single_arms, my, mh), fold_n(mspec), [("TabArena multiclass, majority class vs.\\ rest (test AUC)", mds)],
          f"Mean ({len(mds)} multiclass datasets)", None, "multiclass"),
         (cols(single_arms, ry, rh), fold_n(rspec), [s for s in r_src if s[1]],
          f"Mean RMSE / label std ({len(rds)} datasets)", std, "regression")], None,
        f"% eval suites {a.mc_eval_suite}, {a.reg_eval_suite}: profile arms distacc_single_* (+ --task regression), seeds 1-5",
        a.single_arraystretch))
    # BeyondArena blocks (2026-11-30): Hao SPO and AA only, eval-suite subsets
    bpass, _, by, bh, bfolds = load_beyondarena(a.beyondarena_eval_suite, BA_CLS, BA_CLS_INPUTS, "test_auc")
    if chk is not None:
        chk.update({(p, "beyondarena", d): (bpass[d] if p == HAO else None) for d in BA_CLS for p in (YDF, HAO)})
    sa += spo_aa_block(S(bh), A(by), bfolds, [(r"BeyondArena$^{\dagger}$", BA_CLS)], f"Mean ({len(BA_CLS)} BeyondArena datasets)",
                       None, "beyondarena", chk)
    rpass, rstd, bry, brh, brfolds = load_beyondarena(a.beyondarena_eval_suite, BA_REG, BA_REG_INPUTS, "test_rmse")
    if chk is not None:
        chk.update({(p, "beyondarena", d): (rpass[d] if p == HAO else None) for d in BA_REG for p in (YDF, HAO)})
    sa += spo_aa_block(S(brh), A(bry), brfolds, [(r"BeyondArena regression$^{\dagger}$ (RMSE)", BA_REG)],
                       f"Mean RMSE / label std ({len(BA_REG)} BeyondArena datasets)", rstd, "beyondarena", chk)
    # wide-and-tall blocks (2026-12-01): all 24 sets of the wide-tall candidate run (user), Hao SPO and AA only, rule-F check marks
    wtpass, _, wty, wth, wtfolds = load_beyondarena(a.wide_tall_eval_suite, WT_CLS, WT_CLS_INPUTS, "test_auc", WT_SEL, WT_SHAPES, False)
    wrpass, wrstd, wry, wrh, wrfolds = load_beyondarena(a.wide_tall_eval_suite, WT_REG, WT_REG_INPUTS, "test_rmse", WT_SEL, WT_SHAPES, False)
    if chk is not None:
        chk.update({(p, "wide_tall", d): ({**wtpass, **wrpass}[d] if p == HAO else None) for d in WT_CLS + WT_REG for p in (YDF, HAO)})
    sa += spo_aa_block(S(wth), A(wty), wtfolds, [("Wide and tall", WT_CLS)], f"Mean ({len(WT_CLS)} wide-and-tall datasets)",
                       None, "wide_tall", chk)
    sa += spo_aa_block(S(wrh), A(wry), wrfolds, [("Wide and tall regression (RMSE)", WT_REG)],
                       f"Mean RMSE / label std ({len(WT_REG)} wide-and-tall datasets)", wrstd, "wide_tall", chk)
    # HIGGS/SUSY/YouTube-8M block (2026-12-02): Hao SPO and AA only, rule-F check marks, display names from HS_SHORT
    hspass, _, hsy, hsh, hsfolds = load_beyondarena(a.tall_eval_suite, HS_CLS, HS_INPUTS, "test_auc", HS_SEL, HS_SHAPES, False)
    mpt.SHORT.update(HS_SHORT)
    if chk is not None:
        chk.update({(p, "higgs_susy_youtube8m", d): (hspass[d] if p == HAO else None) for d in HS_CLS for p in (YDF, HAO)})
    sa += spo_aa_block(S(hsh), A(hsy), hsfolds, [("Tall", HS_CLS)], f"Mean ({len(HS_CLS)} tall datasets)", None,
                       "higgs_susy_youtube8m", chk)
    sa_hdr = ("% SPO = kdd28_hao.distacc_single_spo, AA = kdd28_ydf.distacc_single_aa (Hao's settings do not touch AA), seeds 1-5 "
              f"(wide dataset eval AA: {seeds_text(wide_ydf_seeds)}), check mark = Hao row of {a.beats_aa} or the screen's rule F\n"
              f"% sources: {rel(INPUTS)} + {rel(WIDE_INPUTS)} + {rel(CC18_INPUTS)} + {rel(AUTOML_INPUTS)} + {rel(TRUNK_INPUTS)} + "
              f"{rel(MC_INPUTS)} + {rel(REG_INPUTS)} + {rel(BA_CLS_INPUTS)} + {rel(BA_REG_INPUTS)} + {rel(WT_CLS_INPUTS)} + "
              f"{rel(WT_REG_INPUTS)} + {rel(HS_INPUTS)}\n")
    sa_setup = (f"% eval suites {a.eval_suite}, {a.wide_eval_suite}, {a.cc18_eval_suite}, {a.automl_eval_suite} (subset), "
                f"{a.trunk_eval_suite} (subset), {a.mc_eval_suite}, {a.reg_eval_suite}, {a.beyondarena_eval_suite} (subset), "
                f"{a.wide_tall_eval_suite}, {a.tall_eval_suite}\n" + kdd28.setup_line(YDF, arms) + "\n" + kdd28.setup_line(HAO, arms))
    for i, t in enumerate(two_up(sa, a.spo_aa_pages, a.spo_aa_arraystretch, sa_hdr, sa_setup)):
        (out / f"table_accuracy_spo_vs_aa_single_machine{'' if i == 0 else f'_part{i + 1}'}_body.tex").write_text(t)
    mpt.SHAPES.clear(), mpt.CATS.clear()
    set_shapes(a.dataset_shapes, a.dataset_categoricals)
    set_shapes(a.wide_dataset_shapes, a.dataset_categoricals, set(wspec["datasets"]))
    mpt.SHAPE_BELOW = True  # 11 numeric columns: shape under the name keeps the font readable
    (out / "table_accuracy_hao_vs_ydf_params_distributed_body.tex").write_text(
        body(hdr, groups(dist_arms), main_blocks(dist_arms), None, setup, a.dist_arraystretch, chk))
    print(f"wrote {4 + a.spo_aa_pages} bodies under {out} ({len(ds)} + {len(wds)} | {len(cds)} | {len(mds)} + {len(rds)} datasets)")


if __name__ == "__main__":
    main()
