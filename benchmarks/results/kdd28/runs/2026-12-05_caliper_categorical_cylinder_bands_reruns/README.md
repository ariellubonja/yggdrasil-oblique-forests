# runs/2026-12-05_caliper_categorical_cylinder_bands_reruns

Run record. Its rows were copied line by line into the float input CSVs (`caliper_rows.py apply`), so the floats keep
their input layout.

- **Why (user decision 2026-12-05):** cylinder-bands `caliper` is an OpenML nominal with real values (17 values, 0.133 to
  0.533, 27 NaN of 540). It is now categorical: `params/cat_columns.json` registers it (`build_cat_columns.py` no longer
  skips real-valued nominals), both CC18 preps give it ordinal codes 0-16 (sorted values) and a NaN takes the training
  fold's most frequent code (2 = 0.200), not the column mean (0.2753). Only caliper changed (22 fold files checked
  column by column). It is the only real-valued nominal in any suite.
- **Folds:** `kdd28_cc18_10fold` cylinder-bands fold 0-9 and `kdd28_cc18_fold0` task_14954_cylinder-bands rebuilt, manifests
  updated. Old files kept as `*_superseded_caliper_numeric_20261205` (local data roots, ydf-1 `~/results/superseded_folds`).
  GCS `gs://ariel_ydf_bucket/cc18_fold0` overwritten (68/68 files match the manifest).
- **Files:** `cc18/<profile>/seed<s>/cc18/results.csv` (kdd28_ydf, kdd28_hao, seeds 1-5, 300 rows),
  `cathandling/cathandling_cc18/results.csv` (10 tab:ordinal-vs-native arms, kdd28_hao seed 1, 100 rows),
  `scaling/cathandling_cc18/results.csv` (spo_ordinal, spo_trainstd, 20 rows). All rc = 0. Logs per cell, `logs/`
  (`try1/`: a first launch stopped because `--only cylinder-bands` also matched the superseded fold folder, and the
  scaling column list was missing on the box. Both fixed, no cell lost). Models not kept.
- **Swap:** `caliper_rows.py` replaced the cylinder-bands lines of `2026-11-20_cc18_seeds/*` (10 files),
  `2026-12-05_cathandling_categorical_nan_mode_5sets_cc18_hcdr_main_hao` and
  `2026-12-05_spo_feature_scaling_none_vs_trainstd_cc18_tabarena_hao`, and moved the cylinder-bands lines of
  `2026-12-05_categorical_nan_mode_fix_reruns/cc18/*` (same superseded folds) without replacement. Removed lines:
  `outdated/2026-12-05_cylinder_bands_caliper_numeric_rows/` + `manifest.json` (git HEAD sha256 of each file). Every
  other line keeps its bytes.
- **Settings:** argv of `launch_catfix.sh` (cc18 lane, cathandling) and `launch_scaling.sh`
  (runs/2026-12-05_categorical_nan_mode_fix_reruns, runs/2026-12-05_spo_feature_scaling_...), `--only cylinder-bands`:
  `launch_caliper.sh`, `launch_scaling_only.sh`.
- **Machine:** EC2 c8i.96xlarge ariel-ydf-1, 2026-12-05 23:04-23:07 UTC, in-process. Output in /dev/shm (root disk full).
- **Code:** `~/wt/main-20261205` @ 02f477e5 with its binaries (`bin_sha.txt`), C++ identical to origin/main a85c0b7d
  (`git diff 02f477e5 a85c0b7d -- yggdrasil_decision_forests examples` is empty), plus the Python and params files of local
  commit 85a50988 and the updated manifests (stamp `git` = `02f477e5+py85a50988`).
- **Cross-network:** tab:cross-network (fold 0) is rerun for all 34 sets on Vertex the same day
  (`runs/2026-12-05_cross_network_same_day_rerun_cc18_34sets_seeds1to5`).
