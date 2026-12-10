#!/usr/bin/env python3
"""Inputs of fig:column-replication-w16-r0-to-50pct{,-regression} (2026-12-01): W = 16, r = 0..0.25 (--rmax 0.5: ..0.5), Hao, seeds 1-5.
colrep = runs/2026-11-30_colrep_w16_r0_to_25pct_... random arm + the 2026-11-21 W = 16 cells it reused (seeds 2-5,
r = 0.05..0.25), skipped duplicate cells filled from the cell they equal. r0/single/single_means = the W = 16 rows of
derived/hao_{cls,reg}/ (select_where_spo_beats_aa_hao.py). Since 2026-12-02 also the 4 wide real sets (WR + N3 W = 16 cells) and
the BeyondArena / wide-and-tall picks (NEW2: r = 0 = their colrep r = 0 or reg_dist 16:SPO cells, single SPO / AA = the screens).
placement = prior_model_gain and column_correlation arms (r = 0.01..0.25), every set but NO_PLACEMENT. Since 2026-12-03 sets
with F < 16 columns are dropped (user: idle workers at W = 16), F = the cells' held_cols, listed in w16_columns.csv.
w1_means (2026-12-04) = SPO W = 1 / distributed AA means: derived/w1_means.csv (table rows) + W1RUN (the other sets). Run from the repo root."""
import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "benchmarks/src/distributed_spo_gbt/params"))
import params as kdd28  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RUNS = ROOT / "benchmarks/results/kdd28/runs"
NEW = RUNS / "2026-11-30_colrep_w16_r0_to_25pct_where_spo_beats_aa_seeds1to5_hao/random"
OLD = RUNS / "2026-11-21_colrep_w4_to_w32_r5pct_where_spo_beats_aa_hao"
GRID = [0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25]
S = range(1, 6)
EXTRA = [0.3, 0.35, 0.4, 0.45, 0.5]  # --rmax 0.5: the recorded 2026-11-21 W = 16 cells, every seed
EXTRA1 = [0.3, 0.4, 0.5, 0.75, 1.0]  # --rmax 1 (user grid 2026-12-07): 0.3-0.5 as above, 0.75 and 1 from GAP
GAP = RUNS / "2026-12-07_colrep_w16_gap_points_r30_40_50_75_100pct_random_and_placement_25sets_no_prostate_seeds1to5_hao"
GAP_R = [0.75, 1.0]  # GAP random r; GAP placement r = 0.3..1 (r = 1 skipped for top_tagging seeds 2-5 and prostate: = random r = 1)
GAP_ARMS = {"random": "colrep_w16_r75_100pct", "place": [f"colrep_{s}_w16_r30_40_50_75{t}pct" for s in ("prior_model_gain", "column_correlation") for t in ("", "_100")]}
NEW2 = RUNS / "2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao"  # BeyondArena + wide-and-tall picks
WR = RUNS / "2026-12-01_colrep_w16_r0_to_25pct_random_and_placement_madeline_jasmine_fabert_robert_seeds1to5_hao"
N3 = RUNS / "2026-11-22_colrep_w4_to_w32_r5pct_madeline_jasmine_fabert_robert_hao"  # wide real W = 16 cells at the 0.05 steps
SCR = {"kdd28_beyondarena_candidates": RUNS / "2026-11-30_beyondarena_candidates_spo_vs_aa_hao/cells",
       "kdd28_wide_tall_candidates": RUNS / "2026-11-23_wide_tall_candidates_spo_vs_aa_hao/cells"}  # single SPO / AA
W1RUN = RUNS / "2026-12-03_colrep_w16_baselines_spo_w1_aa_w4_9sets_seeds1to5_hao"  # SPO W = 1 + AA W = 4 of the sets the table lacks
# W1RUN group -> (table, eval suite, task); AA is W-invariant (W1RUN README), so its W = 4 cells are the W = 1 AA reference
W1G = {"wr_cls": ("distacc_stamped", "kdd28_wide_real_candidates", "cls"), "ba_cls": ("distacc_stamped", "kdd28_beyondarena_candidates", "cls"),
       "wt_prostate": ("distacc_stamped", "kdd28_wide_tall_candidates", "cls"), "wt_toptag": ("distacc_stamped", "kdd28_wide_tall_candidates", "cls"),
       "ba_reg": ("reg_dist", "kdd28_beyondarena_candidates", "reg"), "wt_reg": ("reg_dist", "kdd28_wide_tall_candidates", "reg")}
W1_TABLE = HERE / "derived/w1_means.csv"  # make_where_spo_beats_aa_hao_table.py: SPO W = 1 / distributed AA of the table rows
NO_PLACEMENT = set()  # prostate (seed 1 only) in since 2026-12-07, user: "add it, i know it is only 1 seed vs 5"
PSEEDS = {"wt_prostate": [1]}  # placement seeds per group when not all of S
# top_tagging placement (2026-12-07): seed 1 in TT1, seeds 2-5 in TT25, each placement/wt_toptag/seed<s>/
TT1 = RUNS / "2026-12-05_colrep_w16_placement_prior_model_gain_and_column_correlation_prostate_top_tagging_seed1_hao"
TT25 = RUNS / "2026-12-06_colrep_w16_placement_prior_model_gain_and_column_correlation_top_tagging_seeds2to5_pinned_hao"
# new picks: group -> (table, eval suite, task, datasets); r <= 0.25 in NEW2/<g>, r = 0.3..0.5 in NEW2/<g>_r30_to_50
NP = {"ba_cls": ("colrep_distacc_stamped", "kdd28_beyondarena_candidates", "cls", ["covertype", "kick"]),
      "wt_toptag": ("colrep_distacc_stamped", "kdd28_wide_tall_candidates", "cls", ["top_tagging"]),
      "wt_prostate": ("colrep_distacc_stamped", "kdd28_wide_tall_candidates", "cls", ["prostate"]),
      "ba_reg": ("colrep_reg", "kdd28_beyondarena_candidates", "reg", ["mercedes_benz_greener_manufacturing", "rossmann_store_sales"]),
      "wt_reg": ("colrep_reg", "kdd28_wide_tall_candidates", "reg", ["loan_default"])}
# group -> (table dir, eval suite, task); "wr" reads WR/random and N3, the others NEW and OLD
G = {"spaa": ("colrep_distacc", "kdd28_tabarena33", "cls"), "phil": ("colrep_distacc", "kdd28_wide_datasets", "cls"),
     "eps": ("colrep_distacc", "kdd28_wide_datasets", "cls"), "cc18": ("colrep_cc18", "kdd28_cc18_10fold", "cls"),
     "reg": ("colrep_reg", "kdd28_regression", "reg"), "wr": ("colrep_distacc_stamped", "kdd28_wide_real_candidates", "cls")}
KEY = ["dataset", "fold", "seed", "replication"]
# informed placement arms (same run, placement/): group -> (run table, prior r = 0 table), r = 0.01..0.25 only
PLACE = NEW.parent / "placement"
PG = {"spaa": ("colrep_placement", "distacc_stamped"), "phil": ("colrep_placement", "distacc_stamped"),
      "eps": ("colrep_placement", "distacc_stamped"), "cc18": ("colrep_placement_cc18", "cc18_dist"),
      "reg": ("colrep_placement_reg", "reg_dist"), "wr": ("colrep_placement", "distacc_stamped"),
      "ba_cls": ("colrep_placement", "distacc_stamped"), "ba_reg": ("colrep_placement_reg", "reg_dist"),
      "wt_reg": ("colrep_placement_reg", "reg_dist"), "wt_toptag": ("colrep_placement", "distacc_stamped"),
      "wt_prostate": ("colrep_placement", "distacc_stamped")}
PSUITE = {g: v[1] for g, v in list(G.items()) + list(NP.items())}
PTASK = {g: v[2] for g, v in list(G.items()) + list(NP.items())}
PBASE = {g: WR / "placement" if g == "wr" else NEW2 / "placement" / g if g in NP else PLACE / g for g in PG}


def pbase(g, s):
    """Placement root of group g, seed s: top_tagging seeds in TT1 / TT25, prostate (seed 1) in TT1, the rest in PBASE."""
    if g == "wt_prostate":
        return TT1 / "placement" / g
    return ((TT1 if s == 1 else TT25) / "placement" / g) if g == "wt_toptag" else PBASE[g]
MIN_COLS = 16  # = W: a set with F < W leaves workers without columns (user directive 2026-12-03)
# --rmax 1 only (where_spo_beats_aa_reg_w16@2): loan_default dropped (user 2026-12-09), f391/f627 overflow float32
# and distributed SPO diverges at r > 0. Older outputs (pinned @1) keep it.
DROP_R1 = {"loan_default"}
PARMS = {"prior_model_gain": "colrep_prior_model_gain_w16_r0_to_25pct",
         "column_correlation": "colrep_column_correlation_w16_r0_to_25pct"}


def checked(x, suite, arm, label):
    kdd28._declare_eval(suite, __file__)
    kdd28._EVAL["subset"] = set(x.dataset)
    kdd28.check_frame(x, "kdd28_hao", arm if isinstance(arm, list) else [arm], label)
    kdd28._EVAL["subset"] = None
    return x


def placement(task, ds, r0, rand=None):
    ds = ds - NO_PLACEMENT
    """placement.csv: prior_model_gain + column_correlation cells, r = 0.01..0.25, skipped duplicates filled from
    the cell they equal (0 = the chart's r = 0 cell). Each seed's prior r = 0 runs must equal those r = 0 cells."""
    met = "test_auc" if task == "cls" else "test_rmse"
    runs, skips = [], []
    pgrid = GRID + ([r for r in EXTRA1 if r > 0.25] if rand is not None else [])
    for g, (t, p0) in PG.items():
        if PTASK[g] != task:
            continue
        for s in PSEEDS.get(g, S):
            x = pd.read_csv(pbase(g, s) / f"seed{s}/run/{t}/results.csv").query("rc == 0")
            x = checked(x, PSUITE[g], list(PARMS.values()), f"{g} seed{s} placement")
            assert set(x.strategy) == set(PARMS) and (x.seed == s).all(), f"{g} seed{s}: strategies or seeds"
            p = pd.read_csv(pbase(g, s) / f"seed{s}/prior_r0/{p0}/results.csv").query("rc == 0")
            sk = pbase(g, s) / f"seed{s}/run/{t}/skipped_duplicate_replica_counts.csv"  # absent: nothing skipped
            k = pd.read_csv(sk).assign(seed=s) if sk.exists() else pd.DataFrame(columns=["dataset", "seed"])
            if g == "cc18":
                x, p, k = (v.assign(dataset=v.dataset + " (CC18)") for v in (x, p, k))
            mp = p[p.dataset.isin(ds)].merge(r0, on=["dataset", "fold", "seed"], suffixes=("", "_chart"))
            if len(mp) != len(p[p.dataset.isin(ds)]) or (mp[met] != mp[met + "_chart"]).any():
                sys.exit(f"ERROR {task} {g} seed{s}: prior r = 0 runs differ from the chart's r = 0 cells")
            if rand is not None:  # --rmax 1: GAP placement r = 0.3..1 of the same group and seed
                y = pd.read_csv(GAP / f"placement/{g}/seed{s}/run/{t}/results.csv").query("rc == 0")
                y = checked(y, PSUITE[g], GAP_ARMS["place"], f"{g} seed{s} GAP placement")
                assert set(y.strategy) == set(PARMS) and (y.seed == s).all(), f"{g} seed{s} GAP: strategies or seeds"
                if g == "cc18":
                    y = y.assign(dataset=y.dataset + " (CC18)")
                x = pd.concat([x, y])
            runs.append(x)
            skips.append(k)
    x, k = pd.concat(runs), pd.concat(skips)
    x, k = x[x.dataset.isin(ds)], k[k.dataset.isin(ds)]
    pk = KEY + ["strategy"]
    have = x.set_index(pk)
    src = r0.assign(replication=0.0)
    fill = []
    for c in k.itertuples():
        if c.same_as_replication == 0:
            m = src[(src.dataset == c.dataset) & (src.fold == c.fold) & (src.seed == c.seed)].assign(strategy=c.strategy)
        else:
            m = x[(x.dataset == c.dataset) & (x.fold == c.fold) & (x.seed == c.seed) & (x.strategy == c.strategy)
                  & (x.replication == c.same_as_replication)]
        if len(m) != 1 or (c.dataset, c.fold, c.seed, c.replication, c.strategy) in have.index:
            sys.exit(f"ERROR {task}: {len(m)} source cells for skipped {c}, or it was also run")
        fill.append(m.assign(replication=c.replication, same_as_replication=c.same_as_replication))
    if rand is not None:  # r = 1 placement cells not run equal random r = 1 (check_r1.py: 1392 of 1392 equal, 2026-12-08)
        r1 = rand[rand.replication == 1.0]
        for (d, f, s, st), _ in x.groupby(["dataset", "fold", "seed", "strategy"]):
            if not ((x.dataset == d) & (x.fold == f) & (x.seed == s) & (x.strategy == st) & (x.replication == 1.0)).any():
                m = r1[(r1.dataset == d) & (r1.fold == f) & (r1.seed == s)]
                if len(m) != 1:
                    sys.exit(f"ERROR {task}: {len(m)} random r = 1 cells for the missing placement r = 1 of {d} {f} {s} {st}")
                fill.append(m.assign(strategy=st, same_as_replication=1.0))
    x = pd.concat([x] + fill)
    n = x.groupby(["dataset", "fold", "seed", "strategy"]).replication.nunique()
    if x.duplicated(pk).any() or (n != len(pgrid)).any() or set(x.dataset) != ds:
        sys.exit(f"ERROR {task}: placement cells duplicated, incomplete or on other datasets")
    return x.sort_values(["strategy"] + KEY), len(fill)


def columns(x):
    """(dataset, F) with F = owned columns summed over workers of each W = 16 cell's held_cols, equal in every cell."""
    h = x[x.held_cols.notna() & (x.workers == 16)]
    F = h.assign(F=h.held_cols.map(lambda v: sum(int(p.split("+")[0]) for p in v.split(";"))))
    n = F.groupby("dataset").F.nunique()
    if set(n.index) != set(x.dataset) or (n != 1).any():
        sys.exit(f"ERROR column counts: missing or unequal held_cols F for {sorted(set(x.dataset) - set(n[n == 1].index))}")
    return F.groupby("dataset").F.first().reset_index().sort_values("F")


def new_picks(rmax):
    """BeyondArena / wide-and-tall picks: colrep cells (r > 0), r = 0 (cls: the colrep r = 0 cell, reg: reg_dist 16:SPO,
    stamped arm 16:SPO), single SPO rows and single SPO / AA means (fold-then-seed) from the screens."""
    col, r0, sg, mm = ({"cls": [], "reg": []} for _ in range(4))
    for g, (t, suite, task, ds) in NP.items():
        met = "test_auc" if task == "cls" else "test_rmse"
        scr, tt = SCR[suite], "distacc_stamped" if task == "cls" else "reg"
        for s in S:
            x = pd.concat([pd.read_csv(NEW2 / f"{g}/seed{s}/{t}/results.csv")]
                          + ([pd.read_csv(NEW2 / f"{g}_r30_to_50/seed{s}/{t}/results.csv")] if rmax > 0.25 else []))
            x = checked(x.query("rc == 0"), suite, ["colrep_w16_r0_to_25pct", "colrep_w16_r0_to_50pct"], f"{g} seed{s}")
            assert set(x.dataset) == set(ds) and (x.workers == 16).all() and (x.seed == s).all(), f"{g} seed{s}: rows"
            if rmax == 1.0:  # 2026-12-07 grid: no 0.35 / 0.45; r = 0.75, 1 from GAP
                gp = checked(pd.read_csv(GAP / f"random/{g}/seed{s}/{t}/results.csv").query("rc == 0"),
                             suite, GAP_ARMS["random"], f"{g} seed{s} GAP r = 0.75, 1")
                x = pd.concat([x[~x.replication.isin([0.35, 0.45])], gp])
            if task == "cls":
                z = x[x.replication == 0].assign(arm="16:SPO")
            else:
                z = pd.read_csv(NEW2 / f"{g}/seed{s}/reg_dist/results.csv").query("rc == 0 and arm == '16:SPO'")
                z = checked(z, suite, "distacc_spo", f"{g} seed{s} r = 0")
            if set(zip(z.dataset, z.fold)) != set(zip(x.dataset, x.fold)) or z.duplicated(["dataset", "fold"]).any():
                sys.exit(f"ERROR {g} seed{s}: r = 0 cells do not match the colrep folds")
            col[task].append(x[x.replication > 0])
            r0[task].append(z)
        for d in ds:
            a = [pd.read_csv(scr / f"kdd28_hao/seed{s}/{d}/{tt}/results.csv").query("rc == 0 and arm == 'single:SPO'") for s in S]
            b = [pd.read_csv(scr / f"kdd28_ydf/seed{s}/{d}/{tt}/results.csv").query("rc == 0 and arm == 'single:AA'") for s in S]
            a, b = checked(pd.concat(a), suite, "distacc_single_spo", f"{d} single SPO"), pd.concat(b)
            kdd28._declare_eval(suite, __file__)
            kdd28._EVAL["subset"] = {d}
            kdd28.check_frame(b, "kdd28_ydf", ["distacc_single_aa"], f"{d} single AA")
            kdd28._EVAL["subset"] = None
            nf = r0[task][-1].query("dataset == @d").fold.nunique()
            for y, n in ((a, "SPO"), (b, "AA")):
                if y.duplicated(["fold", "seed"]).any() or len(y) != nf * len(S):
                    sys.exit(f"ERROR {d} single {n}: {len(y)} rows, want {nf} folds x {len(S)} seeds")
            sg[task].append(a)
            mean = lambda y: y.groupby("fold")[met].mean().mean()  # noqa: E731
            mm[task].append(pd.DataFrame({"dataset": [d], "task": [task], "single_spo": [mean(a)], "single_aa": [mean(b)]}))
    return col, r0, sg, mm


def w1_means():
    """dataset, task, w1_spo, dist_aa (fold-then-seed means) of W1RUN, each driver CSV checked on its suite and profile."""
    out = []
    for g, (t, suite, task) in W1G.items():
        met = "test_auc" if task == "cls" else "test_rmse"
        a = pd.concat([pd.read_csv(W1RUN / f"{g}/spo_w1/seed{s}/{t}/results.csv") for s in S]).query("rc == 0")
        b = pd.concat([pd.read_csv(W1RUN / f"{g}/aa_w4/seed{s}/{t}/results.csv") for s in S]).query("rc == 0")
        a = checked(a, suite, "distacc_spo", f"{g} SPO W=1")
        kdd28._declare_eval(suite, __file__)
        kdd28._EVAL["subset"] = set(b.dataset)
        kdd28.check_frame(b, "kdd28_ydf", ["distacc_aa"], f"{g} AA W=4")
        kdd28._EVAL["subset"] = None
        if set(a.arm) != {"1:SPO"} or set(b.arm) != {"4:AA"} or set(a.dataset) != set(b.dataset):
            sys.exit(f"ERROR {g}: arms {set(a.arm)} {set(b.arm)} or datasets differ")
        for y in (a, b):
            n = y.groupby("dataset").fold.nunique()
            if y.duplicated(["dataset", "fold", "seed"]).any() or (y.groupby("dataset").size() != n * len(S)).any():
                sys.exit(f"ERROR {g}: W = 1 cells not complete folds x seeds {list(S)}")
        for d in sorted(set(a.dataset)):
            mean = lambda y: y[y.dataset == d].groupby("fold")[met].mean().mean()  # noqa: E731
            out.append({"dataset": d, "task": task, "w1_spo": mean(a), "dist_aa": mean(b)})
    return pd.DataFrame(out)


def main():
    out = {"cls": [], "reg": []}
    skips = {"cls": [], "reg": []}
    ap = argparse.ArgumentParser()
    ap.add_argument("--rmax", type=float, default=0.25, choices=[0.25, 0.5, 1.0])
    a = ap.parse_args()
    extra = EXTRA1 if a.rmax == 1.0 else [r for r in EXTRA if r <= a.rmax]
    old_extra = [r for r in extra if r not in GAP_R] if a.rmax == 1.0 else extra  # recorded cells; GAP_R come from GAP
    grid = GRID + extra
    np_col, np_r0, np_sg, np_mm = new_picks(a.rmax)
    w1_new = w1_means()
    for g, (t, suite, task) in G.items():
        for s in S:
            nd, od = (WR / f"random/seed{s}", N3 / f"seed{s}") if g == "wr" else (NEW / f"{g}/seed{s}", OLD / f"{g}/seed{s}")
            new = pd.read_csv(nd / f"{t}/results.csv").query("rc == 0")
            new = checked(new, suite, "colrep_w16_r0_to_25pct", f"{g} seed{s} new")
            parts = [new]
            if s > 1:  # seeds 2-5 reused the recorded W = 16 cells at the 0.05-step r
                old = pd.read_csv(od / f"{t}/results.csv").query("rc == 0 and workers == 16")
                old = old[old.replication.isin(GRID) & old.dataset.isin(set(new.dataset))]
                parts.append(checked(old, suite, "colrep_w4_to_w32_r0_to_100pct", f"{g} seed{s} 2026-11-21"))
            if old_extra:
                old = pd.read_csv(od / f"{t}/results.csv").query("rc == 0 and workers == 16")
                old = old[old.replication.isin(old_extra) & old.dataset.isin(set(new.dataset))]
                parts.append(checked(old, suite, "colrep_w4_to_w32_r0_to_100pct", f"{g} seed{s} 2026-11-21 r > 0.25"))
            if a.rmax == 1.0:
                gp = pd.read_csv(GAP / f"random/{g}/seed{s}/{t}/results.csv").query("rc == 0")
                parts.append(checked(gp[gp.dataset.isin(set(new.dataset))], suite, GAP_ARMS["random"], f"{g} seed{s} GAP r = 0.75, 1"))
            x = pd.concat(parts)
            if x.duplicated(KEY).any():
                sys.exit(f"ERROR {g} seed{s}: duplicate cells")
            if g == "cc18":
                x = x.assign(dataset=x.dataset + " (CC18)")
            out[task].append(x)
            sk = nd / f"{t}/skipped_duplicate_replica_counts.csv"
            if sk.exists():
                k = pd.read_csv(sk).assign(seed=s)
                if g == "cc18":
                    k = k.assign(dataset=k.dataset + " (CC18)")
                skips[task].append(k)
    for task, xs in out.items():
        d = HERE / "derived" / f"hao_{task}"
        o = HERE / "derived" / f"hao_{task}_w16_r0_to_{round(a.rmax * 100)}pct"
        o.mkdir(parents=True, exist_ok=True)
        x = pd.concat(xs + np_col[task])
        # CC18 rows that are also SPAA/wide rows: same data on other folds, kept only as SPAA rows (user 2026-12-01)
        x = x[~x.dataset.isin({d + " (CC18)" for d in x.dataset if not d.endswith(" (CC18)")})]
        cols = columns(x)
        cols.assign(task=task, kept=cols.F >= MIN_COLS).to_csv(HERE / "derived" / f"w16_columns_{task}.csv", index=False)
        x = x[x.dataset.isin(set(cols.dataset[cols.F >= MIN_COLS]))]
        print(f"{task}: dropped F < {MIN_COLS}: " + ", ".join(f"{d} ({f})" for d, f in cols[cols.F < MIN_COLS].values))
        if a.rmax == 1.0:
            x = x[~x.dataset.isin(DROP_R1)]
        ds = set(x.dataset)
        r0 = pd.read_csv(d / "r0.csv").query("arm == '16:SPO'")
        r0 = pd.concat([r0[r0.dataset.isin(ds)]] + [z[z.dataset.isin(ds)] for z in np_r0[task]])
        src = pd.concat([x, r0.assign(replication=0.0)])
        sk = pd.concat(skips[task])
        skips[task] = [sk[sk.dataset.isin(ds)]]
        fill, same = [], 0
        met = "test_auc" if task == "cls" else "test_rmse"
        have = src.set_index(KEY)[met]
        for k in pd.concat(skips[task]).itertuples():  # same per-worker replica counts = same model
            m = src[(src.dataset == k.dataset) & (src.fold == k.fold) & (src.seed == k.seed)
                    & (src.replication == k.same_as_replication)]
            if len(m) != 1:
                sys.exit(f"ERROR {task}: {len(m)} source cells for skipped {k}")
            run = (k.dataset, k.fold, k.seed, k.replication)
            if run in have.index:  # recorded 2026-11-21 cell: must equal the cell it duplicates
                if have[run] != m[met].iloc[0]:
                    sys.exit(f"ERROR {task}: recorded {run} {have[run]} != its duplicate source {m[met].iloc[0]}")
                same += 1
                continue
            fill.append(m.assign(replication=k.replication, same_as_replication=k.same_as_replication))
        x = pd.concat([x] + fill)
        if x.duplicated(KEY).any():
            sys.exit(f"ERROR {task}: duplicate cells after filling")
        print(f"{task}: {same} recorded cells equal the cell their replica counts duplicate")
        n = x.groupby(["dataset", "fold", "seed"]).replication.nunique()
        if (n != len(grid)).any():
            sys.exit(f"ERROR {task}: incomplete r grid: {n[n != len(grid)].head()}")
        x.sort_values(KEY).to_csv(o / "colrep.csv", index=False)
        r0.to_csv(o / "r0.csv", index=False)
        sg = pd.read_csv(d / "single.csv")
        pd.concat([sg[sg.dataset.isin(ds)]] + [z[z.dataset.isin(ds)] for z in np_sg[task]]).to_csv(o / "single.csv", index=False)
        sm = pd.read_csv(d / "single_means.csv")
        sm = pd.concat([sm[sm.dataset.isin(ds)]] + [z[z.dataset.isin(ds)] for z in np_mm[task]])
        assert set(sm.dataset) == ds and set(r0.dataset) == ds, f"{task}: r0 or single means miss datasets"
        assert not sm.dataset.duplicated().any() and not r0.duplicated(["dataset", "fold", "seed"]).any(), f"{task}: dup"
        sm.to_csv(o / "single_means.csv", index=False, float_format="%.8f")
        w1 = pd.concat([pd.read_csv(W1_TABLE).query("task == @task"), w1_new.query("task == @task")])
        w1 = w1[w1.dataset.isin(ds)]
        assert set(w1.dataset) == ds and not w1.dataset.duplicated().any(), f"{task}: W = 1 means miss or repeat datasets"
        w1.to_csv(o / "w1_means.csv", index=False, float_format="%.8f")
        print(f"wrote {o}: colrep {len(x)} rows ({len(fill)} filled duplicates), r0 {len(r0)}, {len(ds)} datasets")
        pl, nf = placement(task, ds, r0, x if a.rmax == 1.0 else None)
        pl.to_csv(o / "placement.csv", index=False)
        print(f"wrote {o / 'placement.csv'}: {len(pl)} rows ({nf} filled duplicates), r = 0.01..{pl.replication.max():g}")


if __name__ == "__main__":
    main()
