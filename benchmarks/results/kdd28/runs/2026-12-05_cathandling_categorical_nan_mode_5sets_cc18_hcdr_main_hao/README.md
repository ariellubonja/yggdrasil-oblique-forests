# runs/2026-12-05_cathandling_categorical_nan_mode_5sets_cc18_hcdr_main_hao

Measurement, stored once. tab:ordinal-vs-native reads it through its float's `inputs.txt`.
- **Files:** `run/cathandling_cc18/results.csv` (400 rows: adult, credit-approval, cylinder-bands, dresses-sales x 10 folds x
  10 arms), `run/cathandling_wide/results.csv` (50 rows: hcdr_main x 5 folds x 10 arms), all rc = 0, `cathandling.log`,
  `derived/` manifests and code checks (transforms rebuild the CSVs).
- **Why:** these 5 sets were refused (non-integer categorical codes) until their folds were rebuilt with the most frequent
  category (2026-12-05). Same arms as runs/2026-12-03 + 2026-12-04 (incl. spo_native_cat), profile kdd28_hao, seed 1, 4 threads.
- **Machine / code:** as `runs/2026-12-05_categorical_nan_mode_fix_reruns` (same launch, `launch_catfix.sh`).
- **cylinder-bands rows replaced 2026-12-05 (caliper made categorical):** see `runs/2026-12-05_caliper_categorical_cylinder_bands_reruns`. The old lines are in `outdated/2026-12-05_cylinder_bands_caliper_numeric_rows/`.
