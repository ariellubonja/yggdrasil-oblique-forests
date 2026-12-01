#!/usr/bin/env python3
"""Inputs of fig:column-replication-trunk (2026-11-30): the 34 trunks of suite kdd28_trunk_colrep_selected, kdd28_hao seeds 1-5.
Writes derived/{colrep,single,single_means}.csv: W = 4/8/16/32 SPO at r = 0..1 (r = 0 run in the same grid), single-machine
SPO on the same build, and single-machine AA (kdd28_ydf) from the trunk screen for the red dotted line. Every source is
checked strictly against its eval suite and profile. Run from the repo root."""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "benchmarks/src/distributed_spo_gbt/params"))
import evalsuite  # noqa: E402
import params as kdd28  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RUN = ROOT / "benchmarks/results/kdd28/runs/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao"
SCREEN = ROOT / "benchmarks/results/kdd28/runs/2026-11-23_trunk_shape_and_generator_screen_spo_vs_aa_hao"
SUITE, S = "kdd28_trunk_colrep_selected", range(1, 6)
spec = evalsuite.load_suite(SUITE)
DS = set(spec["datasets"])


def load(paths, label, profile, arms, arm_of=None):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[df.dataset.isin(DS)]
    if (df.rc != 0).any():
        sys.exit(f"ERROR {label}: {(df.rc != 0).sum()} rows with rc != 0")
    evalsuite.check_rows(df.to_dict("records"), spec, label, strict=True)
    kdd28.check_frame(df, profile, arms, label, arm_of=arm_of)
    if set(df.dataset) != DS or sorted(df.seed.astype(int).unique()) != list(S):
        sys.exit(f"ERROR {label}: datasets or seeds differ from the suite")
    return df


col = load([RUN / f"seed{s}/colrep_distacc_stamped/results.csv" for s in S], "colrep", "kdd28_hao", ["colrep_distacc_spo"])
assert not col.duplicated(["dataset", "fold", "seed", "workers", "replication"]).any()
assert col.groupby(["dataset", "workers"]).size().eq(5 * 5 * 16).all(), "grid incomplete (5 folds x 5 seeds x 16 r)"
sg = load([RUN / f"seed{s}/distacc_stamped/results.csv" for s in S], "single SPO", "kdd28_hao", ["distacc_single_spo"],
          arm_of=lambda r: "distacc_single_spo")
aa = pd.concat([pd.read_csv(SCREEN / f"kdd28_ydf/seed{s}/distacc_stamped/results.csv") for s in S], ignore_index=True)
aa = aa[(aa.arm == "single:AA") & aa.dataset.isin(DS)]
evalsuite.check_rows(aa.to_dict("records"), spec, "single AA (trunk screen)", strict=True)
kdd28.check_frame(aa, "kdd28_ydf", ["distacc_single_aa"], "single AA (trunk screen)", arm_of=lambda r: "distacc_single_aa")
assert aa.groupby("dataset").size().eq(25).all() and set(aa.dataset) == DS, "single AA: 5 folds x 5 seeds per trunk"
col.to_csv(HERE / "derived/colrep.csv", index=False)
sg.to_csv(HERE / "derived/single.csv", index=False)
pd.DataFrame({"single_spo": sg.groupby("dataset").test_auc.mean(), "single_aa": aa.groupby("dataset").test_auc.mean()}).assign(
    task="cls").reset_index()[["dataset", "task", "single_spo", "single_aa"]].to_csv(HERE / "derived/single_means.csv", index=False)
print(f"{len(col)} colrep, {len(sg)} single SPO, {len(aa)} single AA rows, {col.dataset.nunique()} trunks")
