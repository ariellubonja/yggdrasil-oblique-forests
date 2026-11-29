# runs/2026-11-29_categorical_handling_aa_spo_gbt_spaa_eval_categorical_datasets_linux

Measurement, stored once. Floats read it through their `inputs.txt`. Index and rules: `benchmarks/results/kdd28/README.md`.

- **Files:** `results.csv` (1216 rows, 2026-11-29 second pass), `results_before_categorical_nan_mode.csv` (first pass, 1012 rows),
  `cells_superseded_categorical_nan_mean/` (60 Diabetes130US/HR cells on the old folds), `seed1_catnan_mode_rerun.log`,
  `seed1_meanlabel.log`, `cells/*.json` (one per cell, same rows), `seed1.log`, `seeds2to5.log`, `run_cells.py`,
  `cat_columns.json` (categorical columns of the 22 datasets, from TabArena parquet types / TabReD `cat_*`, counts match
  `benchmarks/data/dataset_properties/kdd28_dataset_categoricals.csv`)
- **What:** single-machine GBT test AUC per categorical handling. Arms `aa_dropped`, `aa_ordinal`, `aa_native` (YDF CATEGORICAL),
  `spo_dropped`, `spo_ordinal`, `spo_native_cat` (SPO projections on numeric columns, native categorical splits on the
  categorical columns). Seed 1 on all 22 SPAA-eval datasets with categoricals (612 cells). Seeds 2-5 on credit-g,
  in_vehicle_coupon_recommendation, bank-marketing, Amazon_employee_access for 5 arms (400 cells), to compare against the macOS
  runs `2026-11-19_ordinal_vs_native` and `2026-11-22_categorical_dropped_vs_ordinal_aa_spo_gbt`, which this run replaces
- **Second pass (2026-11-29):** arms `aa_meanlabel`, `spo_meanlabel` (category -> plain training-fold mean label, unseen ->
  fold positive rate, user choice). Diabetes130US and HR_Analytics rerun on all 8 arms after the fold change (categorical
  NaN -> training-fold most frequent category, REPLICABILITY.md §K). Same box and settings, 264 cells
- **Native categories:** integer codes as strings. Diabetes130US imputed fractional codes become their own category
  (`train_fractional_category_codes` counts them). YDF vocab defaults (max 2000, min frequency 5) apply
- **All-categorical datasets** (Amazon, NATICUSdroid): dropped arms score a constant (AUC .5, `note`)
- **⚠️ PIP YDF USED: upstream wheel, not this fork.** `~/ydf016_venv` holds PyPI `ydf` 0.16.1 (`INSTALLER` = pip, no
  `direct_url.json`, checked on the box 2026-11-29). The fork's changes are not in these numbers. CLAUDE.md "Benchmark runs"
- **Profile:** none (ydf Python package)
- **Settings:** ydf 0.16.1 GBT defaults, 300 trees, validation_ratio 0, early stopping NONE, 4 threads per cell. SPO =
  `split_axis=SPARSE_OBLIQUE`, `sparse_oblique_weights=BINARY`, other SPO params at proto defaults
- **Eval suite:** `kdd28_tabarena33` folds, box `~/spo_vs_gbt/folds`, 306/306 fold CSVs match
  `benchmarks/results/runtime/speedup_map_by_dataset/MANIFEST/inputs.sha256`. TabReD sets have 1 fold
- **Machine:** `ariel-ydf-1` i-0f90f7764082bf21a, c8i.96xlarge (384 vCPU), Linux 6.17 aws, glibc 2.39, venv `~/ydf016_venv`
  (ydf 0.16.1, pandas 3.1.1, numpy 2.5.5). 96 cells in parallel x 4 threads, longest-first. Wall 14.5 min
- **Code:** repo at origin/main 9f018594 plus the uncommitted `run_cells.py` and `cat_columns.json` here (md5 checked on the box)
- **macOS vs Linux (seed 1, 4 datasets x 5 arms, 100 cells):** cell |dAUC| median .0009, p90 .0105, max .0214. Linux
  seed-to-seed |dAUC| median .0005, p90 .0088, max .0420. Fold-mean differences at most .0043 (Amazon spo_ordinal)
- **Date:** 2026-11-29
- **Raw cells:** `cells/` and the logs here, box copy `~/catenc_runs/main/`
- **Read by:** tab:ordinal-vs-native
