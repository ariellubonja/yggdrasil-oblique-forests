# runs/2026-11-30_colrep_w16_r0_to_25pct_where_spo_beats_aa_seeds1to5_hao

Measurement, stored once. Read by fig:column-replication-w16-r0-to-50pct{,-regression,-trajectories} (random arm, 2026-12-01). Index and rules: `benchmarks/results/kdd28/README.md`.

- **What:** column replication at W = 16 only, r = 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25 (user
  request 2026-11-30), three arms: random replication, `prior_model_gain` (replicas ranked by gain share of a saved r = 0
  model of the same fold, seed and W) and `column_correlation` (max |Spearman| to another column on the training fold).
  Datasets: those of `runs/2026-11-21_colrep_w4_to_w32_r5pct_where_spo_beats_aa_hao` (7 SPAA, philippine, epsilon, 11 CC18 x 10
  folds, 6 regression). Seeds 1-5. r = 0 = the prior r = 0 runs here (new binary, W = 16, every seed).
- **Files:**
  - `random/<group>/seed<s>/<table>/results.csv`: random arm as the driver wrote it. Seed 1 reran every r. Seeds 2-5 ran only the
    new r and reuse the recorded W = 16 cells of the 2026-11-21 run (r = 0.05..0.25) through `--done_csvs`.
  - `placement/<group>/seed<s>/run/<table>/results.csv`: the two strategies (`colrep_placement`, `_cc18`, `_reg`).
  - `placement/<group>/seed<s>/prior_r0/<table>/results.csv`: the r = 0 runs that gave the owner dumps and the prior models.
  - `*/skipped_duplicate_replica_counts.csv`: cells not run because their per-worker replica counts equal a lower r's
    (`same_as_replication`, 0 = the r = 0 cell). Their model is the same by construction (replicas are a prefix of one ranking).
  - `placement_files_and_owner_dumps.tar.gz`: every placement file, manifest and owner dump.
  - `summary.csv`: mean test metric (AUC, or RMSE for regression) per group, dataset, r and arm, over folds and seeds, with
    skipped cells filled from their source cell. Built by `make_summary.py` (ariel_notes dir below).
  - `compare_seed1_vs_recorded.out.txt`: reproduction check.
- **Profile:** `kdd28_hao.colrep_w16_r0_to_25pct` (random) and `kdd28_hao.colrep_{prior_model_gain,column_correlation}_w16_r0_to_25pct`,
  driver `--colrep_grid w16_r0_to_25pct`. P = min(F, 1000), density 1.5, split across workers, BINARY weights. In-process
  MULTI_THREAD workers, 2 threads per worker. No early stopping, 300 trees, depth 6
- **Eval suites:** `kdd28_tabarena33` (spaa), `kdd28_wide_datasets` (phil, eps), `kdd28_cc18_10fold` (cc18), `kdd28_regression` (reg)
- **Machine:** EC2 ariel-ydf-1 (c8i.96xlarge, SMT on). Shared-box timing, ballpark only
- **Date:** 2026-11-30 22:17Z to 2026-12-01 05:39Z
- **Code:** origin/main d26b55d9 plus `code.diff` (random queue) and `code_v2.diff` (placement queue: adds the CC18 and regression
  placement tables), stamped `git=d26b55d9-dirty`. `train_distributed_gbt` sha256 f171a9eec46b, built on the box (same sha as the
  2026-11-30 W = 32 placement run). Launchers, diffs, logs: `ariel_notes/results/2026-11-30_colrep_w16_r0_to_25pct_where_spo_beats_aa_seeds1to5_hao/`.
  Models: `models.tar.zst` (6.2 GB) on ariel-ydf-1 in `~/results/<this run>/` (EBS, kept across stops, not mirrored).
- **Checks:**
  - Linux `check_column_placement.py` 43/43.
  - Reproduction: every seed-1 cell with the same per-worker replica counts as a recorded 2026-11-21 W = 16 cell has identical
    test AUC, log loss, accuracy and RMSE, 785 of 785. 371 seed-1 cells have counts the recorded grid never had.
  - Skip rule: the count formula lround(float32(r) x C_w) matches all 44,250 recorded `held_cols` rows.
  - All cells rc = 0. Eval-suite pre-flight OK on every table.
- **Caveats:**
  - `prior_model_gain` is an oracle: scored from a full r = 0 model on the same training fold, applied from tree 0.
  - At W = 16 small r gives 0-2 replicas per worker on narrow sets (F < ~50), so most of their fine steps are duplicates.
  - Epsilon placement seeds 3-5 hit three global OOMs (2026-12-01 02:49Z, 03:3xZ, 03:42Z) before the driver got
    `--mem_per_copy_gb 12.2 --mem_fixed_gb 20` (without it the RAM budget never binds and /dev/shm work dirs held ~300 GB).
    Killed cells were rerun from scratch, no row comes from a killed cell.
  - Queue restarts (more CPU slots per seed, parallel groups) only changed scheduling. Thread counts per cell are fixed.
