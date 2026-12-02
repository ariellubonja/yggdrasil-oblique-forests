# runs/2026-12-01_colrep_w16_r0_to_25pct_random_and_placement_madeline_jasmine_fabert_robert_seeds1to5_hao

Measurement, stored once. Index and rules: `benchmarks/results/kdd28/README.md`.

- **What:** W = 16 column replication on the 4 wide real sets madeline, jasmine, fabert, robert (eval suite
  `kdd28_wide_real_candidates`, dataset list `where_spo_beats_aa_cls@2` minus its other parts), seeds 1-5, 5 folds. The cells the
  W = 16 floats need beyond `runs/2026-11-22_colrep_w4_to_w32_r5pct_madeline_jasmine_fabert_robert_hao` (r = 0, 0.05..0.5) and the
  2026-11-22 screen. Started by session "SPO col-replication per-dataset performance" (scripts), handed over 2026-12-01 (user decision).
  - `random/`: profile `kdd28_hao.colrep_w16_r0_to_25pct`. Seed 1 runs every r = 0.01..0.25 (reproduction check), seeds 2-5 only
    r = 0.01, 0.02, 0.03, 0.04, 0.075, 0.125 (`--done_csvs` = the 2026-11-22 seed CSV). `--skip_duplicate_replica_counts` on the
    2026-11-22 CSVs skipped nothing.
  - `placement/seed<s>/`: `prior_r0/` = r = 0 W = 16 SPO runs with owner dumps (`run_prior_r0.py`, profile `kdd28_hao.distacc_spo`),
    then `make_placement.py` per dump (prior_model_gain uses `show_model` on the r = 0 model), then `run/colrep_placement`: profiles
    `colrep_prior_model_gain_w16_r0_to_25pct`, `colrep_column_correlation_w16_r0_to_25pct`, r = 0.01..0.25.
- **Data:** folds of the 2026-11-22 wide real screen on ariel-ydf-4 (`data/folds_cls`), hashes checked by the driver's eval-suite pre-flight.
- **Code:** clone at origin/main a8efe4df plus the harness files of local commit d0d93299 (dataset lists, driver `--dataset_list`), rows
  stamped `git = a8efe4df-dirty`. icx `bazel build -c opt` on the box: `train_distributed_gbt` f171a9eec46b (the other W = 16 runs'
  build), `train_oblique_forest` 2cd6aad5a290, `show_model` 4f79a84e.
- **Machine:** ariel-ydf-4 (c8i.metal-96xl), shared with the prostate W = 16 cells of
  `runs/2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao` (load ~300-380). In-process MULTI_THREAD, 2 threads per worker.
- **Dates:** 2026-12-01 19:20Z (build) to 2026-12-02 00:26Z.
- **Rows:** random 700 (seed 1 220, seeds 2-5 120 each), all rc = 0, no duplicate keys. Placement 2,200 rc = 0 cells (220 per seed and
  strategy), no duplicate keys among them, plus 11 rc != 0 rows kept as recorded. Prior r = 0: 100 rc = 0 cells, plus 3 rc = -6 rows.
- **Failures and reruns:** 14 cells crashed within seconds, before training, under load. The YDF in-process dataset cache lost files in
  its own work dir ("cannot remove: Directory not empty", "Failed to write open .../cache"). They were 3 seed-4 priors (robert f1-f3)
  and 11 placement cells, mostly robert. All were rerun by the resumable queue (`run_placement_seeds.sh`, SEEDS = 4, then 2-5) and
  succeeded. Generators read rc = 0 rows only. Root cause not investigated (hypothesis, untested: a race inside the dataset-cache
  writer under heavy load).
- **Checks:** seed 1 random vs the 2026-11-22 W = 16 cells: 100 of 100 overlapping cells identical in test AUC and held_cols.
  Profile, bin_sha and eval-suite stamps on every row. `params.py check-eval --suite kdd28_wide_real_candidates` flags only the 13
  suite datasets this run does not cover.
- **Placement files** (TSV + manifests, owner dumps, 47 MB): `ariel_notes/results/<this run>/box/placement_files.tar.gz` (sha256 d84e4731b2142667...).
  Logs: `ariel_notes/results/<this run>/box/`.
