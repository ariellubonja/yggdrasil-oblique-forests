#!/usr/bin/env python3
"""Inputs of fig:column-replication-w16-r0-to-50pct{,-regression} (2026-12-01): W = 16, r = 0..0.25 (--rmax 0.5: ..0.5), Hao, seeds 1-5.
colrep = runs/2026-11-30_colrep_w16_r0_to_25pct_... random arm + the 2026-11-21 W = 16 cells it reused (seeds 2-5,
r = 0.05..0.25), skipped duplicate cells filled from the cell they equal. r0/single/single_means = the W = 16 rows of
derived/hao_{cls,reg}/ (select_where_spo_beats_aa_hao.py), minus the 4 wide real sets this grid never ran.
placement = the same run's prior_model_gain and column_correlation arms (r = 0.01..0.25, same datasets). Run from the repo root."""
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
# group -> (table dir, eval suite, task)
G = {"spaa": ("colrep_distacc", "kdd28_tabarena33", "cls"), "phil": ("colrep_distacc", "kdd28_wide_datasets", "cls"),
     "eps": ("colrep_distacc", "kdd28_wide_datasets", "cls"), "cc18": ("colrep_cc18", "kdd28_cc18_10fold", "cls"),
     "reg": ("colrep_reg", "kdd28_regression", "reg")}
KEY = ["dataset", "fold", "seed", "replication"]
# informed placement arms (same run, placement/): group -> (run table, prior r = 0 table), r = 0.01..0.25 only
PLACE = NEW.parent / "placement"
PG = {"spaa": ("colrep_placement", "distacc_stamped"), "phil": ("colrep_placement", "distacc_stamped"),
      "eps": ("colrep_placement", "distacc_stamped"), "cc18": ("colrep_placement_cc18", "cc18_dist"),
      "reg": ("colrep_placement_reg", "reg_dist")}
PARMS = {"prior_model_gain": "colrep_prior_model_gain_w16_r0_to_25pct",
         "column_correlation": "colrep_column_correlation_w16_r0_to_25pct"}


def checked(x, suite, arm, label):
    kdd28._declare_eval(suite, __file__)
    kdd28._EVAL["subset"] = set(x.dataset)
    kdd28.check_frame(x, "kdd28_hao", arm if isinstance(arm, list) else [arm], label)
    kdd28._EVAL["subset"] = None
    return x


def placement(task, ds, r0):
    """placement.csv: prior_model_gain + column_correlation cells, r = 0.01..0.25, skipped duplicates filled from
    the cell they equal (0 = the chart's r = 0 cell). Each seed's prior r = 0 runs must equal those r = 0 cells."""
    met = "test_auc" if task == "cls" else "test_rmse"
    runs, skips = [], []
    for g, (t, p0) in PG.items():
        if G[g][2] != task:
            continue
        for s in S:
            x = pd.read_csv(PLACE / f"{g}/seed{s}/run/{t}/results.csv").query("rc == 0")
            x = checked(x, G[g][1], list(PARMS.values()), f"{g} seed{s} placement")
            assert set(x.strategy) == set(PARMS) and (x.seed == s).all(), f"{g} seed{s}: strategies or seeds"
            p = pd.read_csv(PLACE / f"{g}/seed{s}/prior_r0/{p0}/results.csv").query("rc == 0")
            sk = PLACE / f"{g}/seed{s}/run/{t}/skipped_duplicate_replica_counts.csv"  # absent: nothing skipped
            k = pd.read_csv(sk).assign(seed=s) if sk.exists() else pd.DataFrame(columns=["dataset", "seed"])
            if g == "cc18":
                x, p, k = (v.assign(dataset=v.dataset + " (CC18)") for v in (x, p, k))
            mp = p[p.dataset.isin(ds)].merge(r0, on=["dataset", "fold", "seed"], suffixes=("", "_chart"))
            if len(mp) != len(p[p.dataset.isin(ds)]) or (mp[met] != mp[met + "_chart"]).any():
                sys.exit(f"ERROR {task} {g} seed{s}: prior r = 0 runs differ from the chart's r = 0 cells")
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
    x = pd.concat([x] + fill)
    n = x.groupby(["dataset", "fold", "seed", "strategy"]).replication.nunique()
    if x.duplicated(pk).any() or (n != len(GRID)).any() or set(x.dataset) != ds:
        sys.exit(f"ERROR {task}: placement cells duplicated, incomplete or on other datasets")
    return x.sort_values(["strategy"] + KEY), len(fill)


def main():
    out = {"cls": [], "reg": []}
    skips = {"cls": [], "reg": []}
    ap = argparse.ArgumentParser()
    ap.add_argument("--rmax", type=float, default=0.25, choices=[0.25, 0.5])
    a = ap.parse_args()
    extra = [r for r in EXTRA if r <= a.rmax]
    grid = GRID + extra
    for g, (t, suite, task) in G.items():
        for s in S:
            new = pd.read_csv(NEW / f"{g}/seed{s}/{t}/results.csv").query("rc == 0")
            new = checked(new, suite, "colrep_w16_r0_to_25pct", f"{g} seed{s} new")
            parts = [new]
            if s > 1:  # seeds 2-5 reused the recorded W = 16 cells at the 0.05-step r
                old = pd.read_csv(OLD / f"{g}/seed{s}/{t}/results.csv").query("rc == 0 and workers == 16")
                old = old[old.replication.isin(GRID) & old.dataset.isin(set(new.dataset))]
                parts.append(checked(old, suite, "colrep_w4_to_w32_r0_to_100pct", f"{g} seed{s} 2026-11-21"))
            if extra:
                old = pd.read_csv(OLD / f"{g}/seed{s}/{t}/results.csv").query("rc == 0 and workers == 16")
                old = old[old.replication.isin(extra) & old.dataset.isin(set(new.dataset))]
                parts.append(checked(old, suite, "colrep_w4_to_w32_r0_to_100pct", f"{g} seed{s} 2026-11-21 r > 0.25"))
            x = pd.concat(parts)
            if x.duplicated(KEY).any():
                sys.exit(f"ERROR {g} seed{s}: duplicate cells")
            if g == "cc18":
                x = x.assign(dataset=x.dataset + " (CC18)")
            out[task].append(x)
            sk = NEW / f"{g}/seed{s}/{t}/skipped_duplicate_replica_counts.csv"
            if sk.exists():
                k = pd.read_csv(sk).assign(seed=s)
                if g == "cc18":
                    k = k.assign(dataset=k.dataset + " (CC18)")
                skips[task].append(k)
    for task, xs in out.items():
        d = HERE / "derived" / f"hao_{task}"
        o = HERE / "derived" / f"hao_{task}_w16_r0_to_{round(a.rmax * 100)}pct"
        o.mkdir(parents=True, exist_ok=True)
        x = pd.concat(xs)
        # CC18 rows that are also SPAA/wide rows: same data on other folds, kept only as SPAA rows (user 2026-12-01)
        x = x[~x.dataset.isin({d + " (CC18)" for d in x.dataset if not d.endswith(" (CC18)")})]
        ds = set(x.dataset)
        r0 = pd.read_csv(d / "r0.csv").query("arm == '16:SPO'")
        r0 = r0[r0.dataset.isin(ds)]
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
        sg[sg.dataset.isin(ds)].to_csv(o / "single.csv", index=False)
        sm = pd.read_csv(d / "single_means.csv")
        sm = sm[sm.dataset.isin(ds)]
        assert set(sm.dataset) == ds and set(r0.dataset) == ds, f"{task}: r0 or single means miss datasets"
        sm.to_csv(o / "single_means.csv", index=False, float_format="%.8f")
        print(f"wrote {o}: colrep {len(x)} rows ({len(fill)} filled duplicates), r0 {len(r0)}, {len(ds)} datasets")
        pl, nf = placement(task, ds, r0)
        pl.to_csv(o / "placement.csv", index=False)
        print(f"wrote {o / 'placement.csv'}: {len(pl)} rows ({nf} filled duplicates), r = 0.01..0.25")


if __name__ == "__main__":
    main()
