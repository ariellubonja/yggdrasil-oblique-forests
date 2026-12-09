#!/usr/bin/env python3
"""Inputs of fig:column-replication-w16-trunk (2026-12-01, 43 trunks since 2026-12-02): the trunks of kdd28_trunk_table_selected
(the where-SPO-beats-AA table's trunk block), W = 16, random replication,
r = 0, 0.01..0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3..0.5, kdd28_hao seeds 1-5. Cells: the 2026-12-01 fine-grid run
(colrep_w16_r0_to_25pct) first, the 2026-11-30 W = 4..32 trunk run's W = 16 cells for the rest (r = 0, the 0.05 steps of seeds 2-5,
r = 0.3..0.5). Skipped duplicate replica counts are filled from the cell they equal. Single SPO and AA = fig-column-replication-trunk's
derived/single*.csv. The 21 mixture-screen trunks (2026-12-02): r > 0 from MIX_COL (colrep_w16_r0_to_50pct), r = 0 = the 16:SPO cell
and single SPO / AA from MIX (distacc_stamped). Placement arms (2026-12-03): PLACE's prior_model_gain and column_correlation cells,
r = 0.01..0.5, r = 0 = the random arm's r = 0 cell (its prior_r0 reruns must equal it). Writes
derived/{colrep,r0,single,single_means,w1_means}.csv and derived/placement.csv.gz. Run from the repo root."""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "benchmarks/src/distributed_spo_gbt/params"))
import evalsuite  # noqa: E402
import params as kdd28  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RUNS = ROOT / "benchmarks/results/kdd28/runs"
NEW = RUNS / "2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao/trunk"
OLD = RUNS / "2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao"
MIX = RUNS / "2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao"
MIX_COL = RUNS / "2026-12-02_trunk43_spo_w1_aa_w4_and_mix21_colrep_w16_r0_to_50pct_hao/mix_screen/kdd28_hao_colrep_w16"
PLACE = RUNS / "2026-12-02_colrep_w16_placement_prior_model_gain_and_column_correlation_r0_to_50pct_trunk43_seeds1to5_hao"
PREV = HERE.parent / "fig-column-replication-trunk/derived"  # single SPO / AA, checked there (select_trunk_colrep.py)
GRID = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
# --r0_to_100pct (user grid of 2026-12-07, trunks run 2026-12-09): no 0.35 / 0.45, r = 0.75, 1 from GAP2 -> derived_r0_to_100pct/
R100 = "--r0_to_100pct" in sys.argv[1:]
GRID1 = [r for r in GRID if r not in (0.35, 0.45)] + [0.75, 1.0]
GAP2 = RUNS / "2026-12-09_colrep_w16_trunk43_gap_points_random_r75_100pct_and_placement_r75pct_seeds1to5_hao"
OUT = HERE / ("derived_r0_to_100pct" if R100 else "derived")
OUT.mkdir(exist_ok=True)
SUITE, S, T = "kdd28_trunk_table_selected", range(1, 6), "colrep_distacc_stamped"
KEY = ["dataset", "fold", "seed", "replication"]
spec = evalsuite.load_suite(SUITE)
DS = set(spec["datasets"])
OLD_DS = {d for d in DS if spec["members"][d] == "kdd28_trunk_generator_screen"}
MIX_DS = DS - OLD_DS


def checked(df, arm, label, arm_of=None):
    if (df.rc != 0).any():
        sys.exit(f"ERROR {label}: rows with rc != 0")
    df = df[df.dataset.isin(DS)]  # coverage over the union is checked at the end
    evalsuite.check_rows(df.to_dict("records"), spec, label, strict=True, coverage=False)
    arms = [arm] if arm else sorted({p.split(".", 1)[1] for p in df.profile})
    kdd28.check_frame(df, "kdd28_hao", arms, label, arm_of=arm_of)
    return df


parts, fills, same = [], [], 0
for s in S:
    new = checked(pd.read_csv(NEW / f"seed{s}/{T}/results.csv"), "colrep_w16_r0_to_25pct", f"seed{s} 2026-12-01")
    old = pd.read_csv(OLD / f"seed{s}/{T}/results.csv").query("workers == 16")
    old = checked(old[old.replication.isin(GRID)], "colrep_distacc_spo", f"seed{s} 2026-11-30")
    m = new.merge(old, on=KEY, suffixes=("", "_old"))  # seed 1 reran every r: recorded counterparts must be identical
    if (m.test_auc != m.test_auc_old).any() or (m.held_cols != m.held_cols_old).any():
        sys.exit(f"ERROR seed{s}: {len(m)} rerun cells, some differ from the 2026-11-30 run")
    x = pd.concat([new, old.merge(new[KEY], on=KEY, how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")])
    sk = pd.read_csv(NEW / f"seed{s}/{T}/skipped_duplicate_replica_counts.csv").assign(seed=s)
    sk = sk[sk.dataset.isin(DS)]  # the run also covered the 12 dropped shift trunks
    have = x.set_index(KEY).test_auc
    for k in sk.itertuples():  # same per-worker replica counts = same model
        src = x[(x.dataset == k.dataset) & (x.fold == k.fold) & (x.replication == k.same_as_replication)]
        if len(src) != 1:
            sys.exit(f"ERROR seed{s}: {len(src)} source cells for skipped {k}")
        run = (k.dataset, k.fold, s, k.replication)
        if run in have.index:  # recorded 2026-11-30 cell: must equal the cell it duplicates
            if have[run] != src.test_auc.iloc[0]:
                sys.exit(f"ERROR seed{s}: recorded {run} != its duplicate source")
            same += 1
            continue
        fills.append(src.assign(replication=k.replication, same_as_replication=k.same_as_replication))
    parts.append(x)
col = pd.concat(parts + fills, ignore_index=True)
col = col[col.dataset.isin(OLD_DS)]
mparts = []
for s in S:  # mixture trunks: r > 0 from MIX_COL, r = 0 = 16:SPO of MIX (seed 1 reran 10 r = 0 cells there: must be equal)
    mc = checked(pd.read_csv(MIX_COL / f"seed{s}/{T}/results.csv"), "colrep_w16_r0_to_50pct", f"seed{s} mixture colrep")
    r0 = pd.read_csv(MIX / f"kdd28_hao/seed{s}/distacc_stamped/results.csv").query("arm == '16:SPO'")
    r0 = checked(r0, "distacc_spo", f"seed{s} mixture r = 0", arm_of=lambda r: "distacc_spo").assign(replication=0.0)
    m = mc[mc.replication == 0].merge(r0, on=KEY, suffixes=("", "_r0"))
    if len(m) != (mc.replication == 0).sum() or (m.test_auc != m.test_auc_r0).any():
        sys.exit(f"ERROR seed{s}: mixture r = 0 reruns differ from the 2026-12-01 16:SPO cells")
    mc = mc[mc.replication != 0]
    skp = MIX_COL / f"seed{s}/{T}/skipped_duplicate_replica_counts.csv"
    x = pd.concat([mc, r0])
    for k in (pd.read_csv(skp).itertuples() if skp.exists() else []):
        src = x[(x.dataset == k.dataset) & (x.fold == k.fold) & (x.replication == k.same_as_replication)]
        if len(src) != 1:
            sys.exit(f"ERROR seed{s}: {len(src)} source cells for skipped mixture {k}")
        fills.append(src.assign(replication=k.replication, same_as_replication=k.same_as_replication))
        mparts.append(fills[-1])
    mparts.append(x)
    print(f"seed{s}: {len(m)} mixture r = 0 reruns equal the 2026-12-01 cells")
col = pd.concat([col] + mparts, ignore_index=True)
G = GRID
if R100:  # GAP2 random r = 0.75, 1 of both trunk groups
    gp = [checked(pd.read_csv(GAP2 / f"random/{g}/seed{s}/{T}/results.csv"), "colrep_w16_r75_100pct", f"{g} seed{s} GAP2 random")
          for g in ("trunk", "mix") for s in S]
    col, G = pd.concat([col[~col.replication.isin([0.35, 0.45])]] + gp, ignore_index=True), GRID1
n = col.groupby(["dataset", "fold", "seed"]).replication.nunique()
if col.duplicated(KEY).any() or (n != len(G)).any() or len(n) != len(DS) * 5 * 5 or set(col.dataset) != DS:
    sys.exit(f"ERROR: duplicate or missing cells ({len(DS)} trunks x 5 folds x 5 seeds x {len(G)} r)")
col.sort_values(KEY).to_csv(OUT / "colrep.csv", index=False)
col[col.replication == 0].sort_values(KEY).to_csv(OUT / "r0.csv", index=False)  # --r0_csv of the generator (needed by --extra_csv)
pl, pr = [], 0
r0c = col[col.replication == 0].set_index(["dataset", "fold", "seed"]).test_auc
for g in ("trunk", "mix"):
    for s in S:
        x = pd.read_csv(PLACE / f"{g}/seed{s}/colrep_placement/results.csv")
        pl.append(checked(x, None, f"{g} seed{s} placement", arm_of=lambda r: r["profile"].split(".", 1)[1]))
        p0 = checked(pd.read_csv(PLACE / f"{g}/seed{s}/prior_r0/results.csv"), "distacc_spo", f"{g} seed{s} prior r = 0",
                     arm_of=lambda r: "distacc_spo").set_index(["dataset", "fold", "seed"]).test_auc
        if (p0 != r0c.reindex(p0.index)).any():
            sys.exit(f"ERROR {g} seed{s}: prior r = 0 cells differ from the random arm's r = 0 cells")
        pr += len(p0)
pl = pd.concat(pl, ignore_index=True)
PK = ["dataset", "fold", "seed", "strategy", "replication"]
if R100:  # GAP2 placement r = 0.75 (seed 1 also r = 1); r = 1 not run = the random r = 1 cell (check_r1.py)
    gp = [checked(pd.read_csv(GAP2 / f"placement/{g}/seed{s}/run/colrep_placement/results.csv"), None, f"{g} seed{s} GAP2 placement",
                  arm_of=lambda r: r["profile"].split(".", 1)[1]) for g in ("trunk", "mix") for s in S]
    pl = pd.concat([pl[~pl.replication.isin([0.35, 0.45])]] + gp, ignore_index=True)
    r1 = col[col.replication == 1.0].set_index(["dataset", "fold", "seed"])
    have = set(map(tuple, pl[pl.replication == 1.0][["dataset", "fold", "seed", "strategy"]].values))
    fill1 = [r1.loc[[(d, f, s)]].reset_index().assign(strategy=st, same_as_replication=1.0)
             for d, f, s in r1.index for st in ("prior_model_gain", "column_correlation") if (d, f, s, st) not in have]
    pl = pd.concat([pl] + fill1, ignore_index=True)
    print(f"{len(fill1)} placement r = 1 cells filled from random r = 1")
if pl.duplicated(PK).any() or len(pl) != len(DS) * 25 * 2 * (len(G) - 1) or set(pl.dataset) != DS or \
        set(pl.replication) != set(G[1:]) or set(pl.strategy) != {"prior_model_gain", "column_correlation"}:
    sys.exit(f"ERROR: placement cells do not cover trunks x 5 folds x 5 seeds x 2 strategies x {len(G) - 1} r once")
pl.sort_values(PK).to_csv(OUT / "placement.csv.gz", index=False)
print(f"{len(pl)} placement cells, {pr} prior r = 0 cells equal the random arm's r = 0 cells")
sg = pd.read_csv(PREV / "single.csv")
sg = sg[sg.dataset.isin(OLD_DS)]
ms = pd.concat([pd.read_csv(MIX / f"kdd28_hao/seed{s}/distacc_stamped/results.csv") for s in S]).query("arm == 'single:SPO'")
ms = checked(ms, "distacc_single_spo", "mixture single SPO", arm_of=lambda r: "distacc_single_spo")
sg = pd.concat([sg, ms], ignore_index=True)
if set(sg.dataset) != DS or sg.duplicated(["dataset", "fold", "seed"]).any() or len(sg) != len(DS) * 25:
    sys.exit("ERROR: single SPO rows do not cover the trunks x 5 folds x 5 seeds once")
sg.to_csv(OUT / "single.csv", index=False)
ma = pd.concat([pd.read_csv(MIX / f"kdd28_ydf/seed{s}/distacc_stamped/results.csv") for s in S]).query("arm == 'single:AA'")
ma = ma[ma.dataset.isin(MIX_DS)]
if (ma.rc != 0).any() or len(ma) != len(MIX_DS) * 25:
    sys.exit("ERROR: mixture single AA rows")
kdd28.check_frame(ma, "kdd28_ydf", ["distacc_single_aa"], "mixture single AA", arm_of=lambda r: "distacc_single_aa")
mm = pd.read_csv(PREV / "single_means.csv")
mm = pd.concat([mm[mm.dataset.isin(OLD_DS)], pd.DataFrame({"dataset": sorted(MIX_DS), "task": "cls",
                "single_spo": ms.groupby("dataset").test_auc.mean().reindex(sorted(MIX_DS)).values,
                "single_aa": ma.groupby("dataset").test_auc.mean().reindex(sorted(MIX_DS)).values})], ignore_index=True)
mm.to_csv(OUT / "single_means.csv", index=False, float_format="%.10g")
# SPO W = 1 / distributed AA means (W = 1 baseline figures, 2026-12-04): the table generator's trunk block
w1 = pd.read_csv(ROOT / "benchmarks/results/kdd28/floats/accuracy/tab-naive-dist-spo-accuracy-diminishes/derived/trunk_w1_means.csv")
if set(w1.dataset) != DS or w1.dataset.duplicated().any():
    sys.exit("ERROR: trunk_w1_means.csv trunks differ from the suite")
w1.to_csv(OUT / "w1_means.csv", index=False, float_format="%.10g")
print(f"{len(col)} cells ({len(fills)} filled duplicates, {same} recorded cells equal their duplicate source), "
      f"{col.dataset.nunique()} trunks, r = {sorted(col.replication.unique())}")
