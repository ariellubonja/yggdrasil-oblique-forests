# runs/2026-12-02_colrep_w16_placement_prior_model_gain_and_column_correlation_r0_to_50pct_trunk43_seeds1to5_hao

Measurement, stored once. Index and rules: `benchmarks/results/kdd28/README.md`.

- **What:** column placement arms prior_model_gain and column_correlation at W = 16, r = 0.01..0.5 (profiles
  `kdd28_hao.colrep_{prior_model_gain,column_correlation}_w16_r0_to_50pct`, added 2026-12-02), on the 43 trunks of
  `trunk_table_selected@1` (22 of eval suite `kdd28_trunk_generator_screen`, 21 of `kdd28_trunk_mix_screen`), seeds 1-5, 5 folds.
  User request 2026-12-02: "run mixture on full and the col-rep for the others" (placement to r = 0.5 on all 43 trunks).
  Random-replication counterparts: `runs/2026-12-02_trunk43_spo_w1_aa_w4_and_mix21_colrep_w16_r0_to_50pct_hao` (mixture) and the
  sources of fig:column-replication-w16-trunk (the 22).
- **Steps per group and seed** (`launch/run_placement.sh`, copy of the trunk34 run's): r = 0 W = 16 SPO priors with owner dumps
  (`launch/run_prior_r0.py`, profile `kdd28_hao.distacc_spo`, `--only` now matches exact dataset names), `make_placement.py` per dump
  (prior_model_gain via `show_model` on the r = 0 model), then the driver's `colrep_placement` table with `--dataset_list
  trunk_table_selected@1 --colrep_grid w16_r0_to_50pct`. No `--skip_duplicate_replica_counts`: with F >= 256 every r of the grid
  gives a different per-worker count.
- **Data:** folds of the trunk34 run (`folds34`, the 22) and of the mixture screen (the 21) on ariel-ydf-4, mixture folds rebuilt on
  ariel-ydf-5 for the trunk43 shard. Hashes checked by the driver's eval-suite pre-flight.
- **Code:** the trunk43 run's checkout on each box (origin/main d0d93299 + dataset_lists.{py,json}) plus kdd28_params.json with the
  two new profiles (`launch/incoming/patch_params.py`). Rows stamped `git = d0d93299-dirty`. Binaries built on each box:
  train_distributed_gbt f171a9eec46b, train_oblique_forest 2cd6aad5a290, show_model 4f79a84e8237 (same shas on both boxes).
- **Machines:** ariel-ydf-4 (m8i.metal-96xl): trunk seeds 1-5 (one stream, 240 slots), mixture seeds 1-2 (one stream, 240 slots).
  ariel-ydf-5 (m8i.96xlarge): mixture seeds 3, 4, 5 (one stream each, 160 slots). In-process MULTI_THREAD, 2 threads per worker,
  `--max_weight 16`, memory guard 650 GB per stream (0.7 GB per copy + 3 GB per cell). SMT and turbo on.
- **Dates:** launched 2026-12-02 19:28Z (ydf-4) and 19:30Z (ydf-5). Running.
- **Expected:** 1,075 priors + 34,400 placement cells (43 x 25 x 16 r x 2 strategies). Estimate ~500 cell-hours, ~8-9 h on the two
  boxes (from the random arm's wall time on the same trunks, hypothesis until measured).
- **Launchers, logs:** `launch/` here, logs mirrored to `ariel_notes/results/<this run>/box/` at the end.
