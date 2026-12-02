# runs/2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao

Measurement, stored once. Random replication DONE 2026-12-02 10:45Z (launched 2026-12-01 15:21Z). Index and rules: `benchmarks/results/kdd28/README.md`.

- **What:** column replication at W = 16, r = 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25 (user request
  2026-12-01: the W = 16 grid of `runs/2026-11-30_colrep_w16_r0_to_25pct_where_spo_beats_aa_seeds1to5_hao` on the sets it lacks),
  random replication, seeds 1-5. Groups:
  - `trunk`: the 34 trunks of `kdd28_trunk_colrep_selected`. Seed 1 reruns every r (reproduction check), seeds 2-5 reuse the
    recorded W = 16 cells (r = 0, 0.05, ..., 0.25) of `runs/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao` via
    `--done_csvs`. Duplicate replica counts skipped (170 of 2040 cells per seed).
  - `ba_cls` (covertype, kick), `ba_reg` (rossmann_store_sales, mercedes_benz_greener_manufacturing): the BeyondArena rule-F picks.
  - `wt_reg` (loan_default), `wt_toptag` (top_tagging), `wt_prostate` (prostate): the wide-and-tall rule-F picks.
  - r = 0: `colrep_distacc_stamped --colrep_r0` (classification), `reg_dist` W = 16 SPO (regression, `colrep_reg` runs r > 0 only).
- **Profile:** `kdd28_hao.colrep_w16_r0_to_25pct` (regression r = 0: `kdd28_hao.distacc_spo` at W = 16). In-process MULTI_THREAD,
  2 threads per worker. 300 trees, depth 6, no validation, no early stopping.
- **Eval suites:** `kdd28_trunk_generator_screen` (trunk rows, as the 2026-11-30 trunk run), `kdd28_beyondarena_candidates`,
  `kdd28_wide_tall_candidates`.
- **Data:** folds rebuilt on the boxes from the repo's prep scripts, sha256-checked against the manifests
  (`prep_trunk_generator_screen_folds.py`, `prep_beyondarena_candidate_folds.py`, `prep_wide_tall_candidate_folds.py`).
  Prostate: OpenML now serves a different, unreadable parquet (sha256 9e8f61..., no parquet footer, pin ae6556...), so its 10
  fold files were copied from ariel-ydf-wide-tall-2 (the 2026-11-23 build, box briefly run as m7i.large, type restored). All 10
  fold sha256 equal `kdd28_wide_tall_candidates_manifest.sha256`.
- **Code:** git clone at origin/main aecdb0ce plus uncommitted `benchmarks/data/prep_wide_real_candidate_folds.py` (sha256 manifest
  parser: paths with spaces, kitsune). `bazel build -c opt` (icx) on each box: `train_distributed_gbt` sha256 f171a9eec46b (the
  2026-11-30 W = 16 build), `train_oblique_forest` 2cd6aad5a290.
- **Machines:** ariel-ydf-1 (c8i.96xlarge, trunk, ba_*, wt_reg) and ariel-ydf-8 (c8i.metal-96xl, wt_toptag, wt_prostate), SMT on.
  ariel-ydf-wide-tall-2 had no capacity. Shared-box timing, ballpark only.
  1 h efficiency review (Fable, 16:31Z): prostate was RAM-budget-throttled to 1 cell per driver on ydf-8. Seeds 3-5 moved to
  ariel-ydf-4 (c8i.metal-96xl, same build shas) at 17:04-17:14Z with their CSVs (2, 3, 2 rows), run there with 80 slots, 210 GB,
  7.5 GB/copy + 6. The handoff script's pkill matched nothing (quoting bug), so ydf-8 kept those drivers until they were killed
  by PID at 17:20Z: in-flight cells only, no extra rows written (ydf-8 seed 3-5 CSVs equal the copies). For seeds 3-5 the
  ydf-4 CSVs are the record.
- **ydf-1 groups done 18:20Z** (trunk, ba_cls, ba_reg, wt_reg): 6,490 rows, all rc = 0, no duplicate keys, profile, suite and
  bin_sha f171a9eec46b on every row. Seed-1 trunk: 850 of 850 cells with a recorded W = 16 counterpart identical (AUC, logloss,
  accuracy, held_cols). `params.py check-eval --suite kdd28_trunk_colrep_selected` OK on all 5 trunk CSVs. BeyondArena and
  wide-and-tall CSVs flag only the suite datasets this run does not cover (subset by design). CSVs here as
  `<group>/seed<s>/<table>/results.csv`, logs in ariel_notes (`ydf1/logs_and_cell_logs.tgz`). Models on ydf-1 EBS (stopped).
  Seeds 2-5 trunk CSVs hold only the new r. Their r = 0, 0.05, ..., 0.25 cells are in the 2026-11-30 trunk run.
- **r = 0.3..0.5 (user request 2026-12-01: same r range as the other W = 16 sets):** profile `kdd28_hao.colrep_w16_r0_to_50pct`
  (commit 59bf4a8e, `kdd28_params.json` copied onto the boxes' aecdb0ce checkout), `run_r50.sh`: same driver and settings, r <= 0.25
  counted done through `--done_csvs` on this run's CSVs, r = 0 not rerun. CSVs in `<group>_r30_to_50/seed<s>/<table>/`.
  ydf-1 (19:05-19:24Z): ba_cls, ba_reg, wt_reg, 225 rows, all rc = 0, no duplicate keys, r = 0.3..0.5 only, bin_sha f171a9eec46b,
  eval suite stamped per group. Logs: `ariel_notes/.../ydf1_r50/`. top_tagging and prostate: chained on ydf-8 / ydf-4 after their
  r <= 0.25 units (`run_after_ydf{8,4}_r50.sh`).
- **10 h efficiency review (Opus, 2026-12-01 23:21Z):** prostate seeds 1-2 on ydf-8 ran 1 cell at a time (9 and 10 of 60
  rows after 8 h, projected end Dec 4 19Z) while ydf-8 sat at 1/3 CPU. Moved to ariel-ydf-1 at 23:24-23:35Z: drivers stopped on
  ydf-8 (`systemctl stop`, in-flight cells only, no rows written after the copy), its r = 0.3..0.5 waiter for them killed, CSVs
  copied, folds copied box to box into `/dev/shm/prostate_folds` (ydf-1 disk full, symlinked, 10 fold sha256 equal the manifest),
  then `run_all_ydf1_prostate.sh`: per seed `run.sh wt_prostate` then `run_r50.sh wt_prostate`, 128 slots, 300 GB, 6.5 GB/copy + 6.
  A first launch used ydf-1's older `run.sh` (no wt_prostate group) and was stopped after 5 min with no rows. Review estimate: done
  about Dec 2 13-15Z, about 52 h and $700 saved (estimate, untested). For seeds 1-2 the ydf-1 CSVs are the record.
- **top_tagging (ydf-8) done 2026-12-02 04:25Z:** `wt_toptag/` (r <= 0.25, 60 rows) and `wt_toptag_r30_to_50/` (25 rows), 85 rows,
  17 r per seed, all rc = 0, no duplicate keys, bin_sha f171a9eec46b. ydf-8 then sat idle and its CPU alarm stopped it at 05:21Z (mirrored after).
- **Placement arms (user 2026-12-01: "Run placement for the 7"):** `run_placement.sh` on ydf-8 (2026-12-02 01:53-04:22Z), as the
  2026-11-30 W = 16 placement run: per group and seed r = 0 priors with owner dumps (`run_prior_r0.py`, `kdd28_hao.distacc_spo` or
  reg_dist), `make_placement.py` (prior_model_gain via `show_model` built on the box from aecdb0ce), then `colrep_placement` /
  `colrep_placement_reg` at r = 0.01..0.25 (profiles `colrep_{prior_model_gain,column_correlation}_w16_r0_to_25pct`),
  `--skip_duplicate_replica_counts` on this run's random CSVs. CSVs in `placement/<group>/seed<s>/{prior_r0,run}/`.
  covertype + kick 110 cells, rossmann + mercedes 160, loan_default 550 (fewer than 2 x 11 r where replica counts repeat), all rc = 0,
  no duplicates. Priors 45, all rc = 0. A first launch stopped at once (rc = 2: the random CSVs for held_cols were not on ydf-8),
  copied, relaunched (priors and placement files kept). Placement files: `placement_files_and_owner_dumps.tar.gz`. top_tagging and
  prostate placement: waiting for the user's OK on cost.
- **prostate done 2026-12-02 10:45Z:** seeds 1-2 on ydf-1, seeds 3-5 on ydf-4. `wt_prostate/` (r <= 0.25, profile
  `colrep_w16_r0_to_25pct`) + `wt_prostate_r30_to_50/` (`colrep_w16_r0_to_50pct`): 85 rc = 0 cells per seed (17 r x 5 folds), no
  duplicate keys, bin_sha f171a9eec46b. 2 rc = 1 rows in seed 4 (cells that died within 10 s: f2 r = 0.25, rerun later in the same
  CSV, and f3 r = 0.05, rerun by the r = 0.3..0.5 driver into `wt_prostate_r30_to_50/seed4`). Generators read rc = 0 rows. Machine
  stamps: c8i.metal-96xl (ydf-8, ydf-4) and c8i.96xlarge (ydf-1). Logs: `ariel_notes/.../ydf1_prostate/`, `ydf4/`. All boxes stopped.
- **Checks so far:** smoke (1k trunk 56 cells, mercedes 12 cells) rc = 0, eval-suite pre-flight OK. 26 of 26 smoke cells with a
  recorded counterpart equal the 2026-11-30 trunk run in test AUC, logloss, accuracy and held_cols.
- **Launchers, logs:** `ariel_notes/results/2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao/`.
