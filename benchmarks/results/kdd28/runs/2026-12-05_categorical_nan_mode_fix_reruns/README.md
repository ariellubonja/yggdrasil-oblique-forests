# runs/2026-12-05_categorical_nan_mode_fix_reruns

Measurement, stored once. tab:accuracy-hao-vs-ydf-params-single-machine and -distributed read it through
`floats/accuracy/tab-accuracy-hao-vs-ydf-params-single-machine/merge_categorical_nan_mode_reruns.py` (derived/catfix/).

- **Why (user directive 2026-12-05):** a categorical NaN must be the training-fold most frequent category, never the mean
  code. Diabetes130US and HR_Analytics (folds fixed 2026-11-29, cells never rerun), adult, credit-approval, cylinder-bands,
  dresses-sales (CC18 prep fixed 2026-12-05) and hcdr_main (wide prep fixed 2026-12-05) are rerun on the current folds.
- **Files:** `spaa/<profile>/seed<s>/{distacc,distacc_aaspo,distacc_exact300}/results.csv` (Diabetes130US, HR_Analytics),
  `wide/...` (hcdr_main, kdd28_ydf seed 1 only, as the table), `cc18/<profile>/seed<s>/cc18/results.csv` (4 CC18 sets),
  2604 rows, all rc = 0. `logs/` (try-1 logs: disk-full stop at 16:04, relaunch resumed), `launch_catfix.sh`, `mem.log`,
  `bin_sha.txt`. Models not kept. The cathandling cells of the same launch are in
  `runs/2026-12-05_cathandling_categorical_nan_mode_5sets_cc18_hcdr_main_hao`.
- **Settings:** the original scripts' argv (run_ydf_seeds.sh, run_hao_seeds.sh, run_hao_spaa_v3.sh, run_cc18_seeds.sh):
  profiles kdd28_ydf and kdd28_hao, seeds 1-5, threads 4 single / 2 per in-process worker, max_weight 16. kdd28_hao seed 1
  adopts the kdd28_ydf seed-1 single:SPO (exact300), single:AA and 4:AA cells (assemble_hao_vs_ydf_params.py rule).
- **Machine:** EC2 c8i.96xlarge ariel-ydf-1, 2026-12-05 16:00-20:48 UTC, in-process MULTI_THREAD workers. Output on a temporary
  150 GB gp3 volume (root disk full), deleted after mirroring.
- **Code:** `~/wt/main-20261205` @ origin/main 02f477e5 + eval_suites.json, evalsuite.py, params.py and the 3 updated hash
  manifests (fold hashes of the fixed sets), built on the box (`bazel build -c opt`). Folds: the suites' current files,
  sha256 == the updated manifests; old folds kept on the box as `*_superseded_categorical_nan_mean_20261205`.
- **cylinder-bands rows moved 2026-12-05 (caliper made categorical):** its `cc18/*` rows sat on folds superseded the same day. They are in `outdated/2026-12-05_cylinder_bands_caliper_numeric_rows/`, the reruns in `runs/2026-12-05_caliper_categorical_cylinder_bands_reruns`.
