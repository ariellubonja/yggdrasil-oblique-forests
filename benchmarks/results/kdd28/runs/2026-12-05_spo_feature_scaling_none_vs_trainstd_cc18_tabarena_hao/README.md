# runs/2026-12-05_spo_feature_scaling_none_vs_trainstd_cc18_tabarena_hao

Measurement, stored once. tab:spo-ordinal-feature-scaling reads it through its float's `inputs.txt`. Replaces the
2026-11-21 off-harness probe (kdd28_ydf, folds with categorical NaN as the mean code; user directive 2026-12-05).

- **Files:** `run/cathandling_cc18/results.csv` (680 rows: 34 CC18 sets x 10 folds x 2 arms), `run/cathandling/results.csv`
  (204 rows: the probe's 22 TabArena/TabReD sets x 5 folds or 1 holdout x 2 arms), all rc = 0, `logs/`, `launch_scaling.sh`,
  `scale_cc18.json`, `scale_tabarena.json` (dataset lists, no categorical columns: every feature is scaled),
  `derived*/` manifests and code checks (scaled CSVs not kept: `transforms.py apply train_std_scale` rebuilds them).
- **Arms:** cathandling `spo_ordinal` (suite folds as they are) and `spo_trainstd` (`train_std_scale`: every feature divided
  by its training-fold std, ddof 0, std < 1e-6 unchanged, no centering), profile `kdd28_hao` (`distacc_single_spo`), seed 1,
  4 threads, 300 trees, no early stopping.
- **Machine:** EC2 c8i.96xlarge ariel-ydf-1, 2026-12-05 17:38-18:3x UTC, shared with the categorical-NaN reruns.
- **Code:** `~/wt/main-20261205` @ origin/main 02f477e5 + params files (eval_suites.json, evalsuite.py, params.py, 3 manifests)
  + transforms.py (train_std_scale) + run_kdd28_ydf_ec2.py (opt-in arm spo_trainstd). First CC18 launch stopped in
  pre-flight (flat dataset list = SPAA eval only): `logs/driver_cc18_try1_flat_json.log`.
- **cylinder-bands rows replaced 2026-12-05 (caliper made categorical):** see `runs/2026-12-05_caliper_categorical_cylinder_bands_reruns`. The old lines are in `outdated/2026-12-05_cylinder_bands_caliper_numeric_rows/`.
