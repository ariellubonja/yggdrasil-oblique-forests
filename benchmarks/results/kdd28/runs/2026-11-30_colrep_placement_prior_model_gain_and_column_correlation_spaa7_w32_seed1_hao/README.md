# runs/2026-11-30_colrep_placement_prior_model_gain_and_column_correlation_spaa7_w32_seed1_hao

Measurement, stored once. No float reads it yet. Index and rules: `benchmarks/results/kdd28/README.md`.

- **What:** column replication at W = 32 with replicas chosen by a score instead of at random (user request 2026-11-30).
  Arms `prior_model_gain` and `column_correlation` through the driver table `colrep_placement`, r = 0.05, 0.1, ..., 0.5,
  0.6, ..., 1.0, seed 1. Datasets and folds are the 7 SPAA sets of `2026-11-21_colrep_w4_to_w32_r5pct_where_spo_beats_aa_hao`
  (credit-g, qsar-biodeg, Marketing_Campaign, hazelnut-spread-contaminant-detection, polish_companies_bankruptcy, jm1: 5 folds.
  homecredit-default: fold 0). 2 strategies x 15 r x 31 (dataset, fold) = 930 cells, all rc = 0, no duplicate keys
- **Baseline:** the recorded random cells (W = 32, seed 1) in `../2026-11-21_colrep_w4_to_w32_r5pct_where_spo_beats_aa_hao/spaa/seed1/colrep_distacc/results.csv`.
  r = 0 anchor = the distacc_spo W = 32 cells in `../2026-11-06_hao_seeds/distacc/results.csv`
- **Files:**
  - `results.csv`: the driver's `colrep_placement/results.csv` as written (`placement_sha` = sha256 of the cell's file)
  - `summary.csv`: per dataset and r, mean test AUC over folds for random (recorded), prior_model_gain, column_correlation,
    plus the r = 0 and r = 1 (random) anchors. Made by `make_summary.py` (in the raw-cells dir)
  - `placements/<strategy>/<dataset>__f<fold>__w32.tsv` + `.manifest.json` (from `make_placement.py`)
  - `owners/<dataset>__f<fold>__w32.tsv`: owner dumps (`--dump_column_placement`) of the r = 0 prior runs
  - `checks/`: Linux check output, random-baseline reproduction (CSV + comparison), prior r = 0 runs CSV
- **Profiles:** `kdd28_hao.colrep_prior_model_gain`, `kdd28_hao.colrep_column_correlation` (copies of `colrep_distacc_spo`
  plus `column_placement`). P = min(F, 1000), density 1.5, split across workers, BINARY weights. In-process MULTI_THREAD
  workers, 2 threads per worker (64 threads per cell). No early stopping, no validation split, 300 trees, depth 6
- **Eval suite:** `kdd28_tabarena33` (SPAA paper eval), passed as `--eval_suite` because `params/eval_suites.json` has no
  `_driver_tables` entry for `colrep_placement`. Pre-flight passed for every table
- **Machine:** EC2 ariel-ydf-1 (c8i.96xlarge, 384 vCPUs, SMT on, as found), box idle otherwise. Up to 6 cells at once
  (`--cpus 384 --max_weight 64`). `machine` column per row. Shared-box timing, ballpark only
- **Date:** 2026-11-30 16:42Z to 16:56Z (whole queue, 14 min)
- **Code:** clean checkout of origin/main d26b55d9 + `code.diff` (the uncommitted column placement change, 24 files,
  md5 2154b593), stamped `git=d26b55d9-dirty`. Built on the box with `bazel build -c opt` (icx): `train_distributed_gbt`
  sha256 f171a9eec46b, `train_oblique_forest` 2cd6aad5a290, `show_model` 4f79a84e8237. Launcher `run.sh`,
  `run_prior_r0.py`, `make_summary.py` and `code.diff`: `ariel_notes/results/2026-11-30_colrep_placement_prior_model_gain_and_column_correlation_spaa7_w32_seed1_hao/`
- **Prior runs (inputs, not result cells):** one r = 0 distributed SPO run per (dataset, fold) at W = 32 gives both the owner
  dump and the prior model of `prior_model_gain`. The driver cannot add `--dump_column_placement`, so `run_prior_r0.py`
  imports the driver's `build_cells` (table `distacc_stamped`, `--dist_axes SPO --workers 32`, profile
  `kdd28_hao.distacc_spo`), appends `--dump_column_placement`, pre-flights with `--print_params_only` +
  `params.py check-effective`, runs the eval-suite pre-flight and the per-cell drift check as the driver does
- **Checks:**
  - First Linux run of the placement code: `check_column_placement.py` on qsar-biodeg (CC18 fold 0, W = 4): 43/43 pass
  - Random baseline reproduced: the new binary's random arm (driver `colrep_distacc`, credit-g, 5 folds, W = 32,
    r = 0.05, 0.3, 1.0) gave test_auc and test_logloss identical to the recorded rows, 15/15. So the recorded random
    cells are the baseline, no random rerun
  - The 31 prior r = 0 runs reproduce the recorded distacc_spo W = 32 cells exactly (test_auc and test_logloss, 31/31)
  - At r = 1 both strategies give AUC and logloss identical to the recorded random r = 1 cells (31/31 per strategy)
  - Manifests: the driver checked strategy, file sha256, num_workers = 32 and the training-fold sha256 for every cell
- **Harness STOP (first attempt):** `STOP colrep_placement: 244 placement files missing (make_placement.py), e.g.
  .../placements/prior_model_gain/kddcup09_appetency__f0__w32.tsv`. `build_cells` checks placement files for every
  dataset in `--tab_folds` before `--only` filters. Rerun with `--tab_folds` = a directory of symlinks to the 7 dataset
  folders (same files, sha-checked by the eval suite and the manifests), no check skipped. Log
  `logs/colrep_placement_attempt1_stop.log` in the raw-cells dir
- **Caveats:** single seed. `prior_model_gain` is an oracle: it is scored from a full 300-tree r = 0 model trained on the
  same training fold, which a real deployment would not have before training. homecredit-default has one fold.
- **Raw cells:** gitignored `ariel_notes/results/2026-11-30_colrep_placement_prior_model_gain_and_column_correlation_spaa7_w32_seed1_hao/ariel-ydf-1/`
  (CSVs, logs, `models.tar.zst` with all models: placement cells, prior r = 0 models, repro cells, Linux check)
