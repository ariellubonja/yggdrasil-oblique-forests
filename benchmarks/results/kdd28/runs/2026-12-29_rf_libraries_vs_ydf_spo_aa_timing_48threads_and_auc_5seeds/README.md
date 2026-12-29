# RF mode: YDF SPO-RF and AA-RF vs XGBoost and LightGBM, 48-thread timing and 5-seed scores, 2026-12-29

- Read by `benchmarks/src/utils/make_rf_vs_libraries_table.py` -> `paper/vectorized_adaptive_spaa27/tables/table_train_time_vs_libraries_body.tex` (tab:train-time-vs-libraries).
- **Datasets:** the 100 suite datasets of tab:gbdt-libraries-where-spo-outperforms-aa-summary without the Large-scale rows (`datasets.csv`), same hash-checked folds.
- **Methods:** spo (Exact, exponent 0.5, density 1.5, BINARY), aa (Exact), aa_prehist (pre-binned 255 bins, `bin_s` = binning time), xgboost 3.4.1 (XGBRF), lightgbm 4.7.0 (boosting rf).
  240 trees, full depth, min 1 example per leaf, ceil(sqrt(F)) candidates per node for every method, regression included. Library bins at their defaults. CatBoost has no RF mode.
- **Timing** (`phase = timing`): first fold, 3 repeats, 48 threads, one cell at a time on an otherwise idle m7i.metal-24xl (SMT off, turbo on), every method of a dataset on one box.
- **Scores:** every fold x seeds 1-5, 12,670 of 12,670 present (`validate.py`). `phase = accuracy` cells ran packed on 4-48 cores: their train_s is not a timing.
- **Repeats use seeds 1, 2, 3**, so the timed models could be scored too. Not to be repeated (user, 2026-12-29): the seed changes LightGBM's time by up to 13 %
  (hcdr_main 381 / 420 / 431 s, seed 2 timed twice: 424 and 420 s). `run_rf_vs_libraries_as_run.py` = script of this run, `benchmarks/src/spaa27_experiments/run_rf_vs_libraries.py` = one seed for all repeats.
- **YDF code:** origin/main 0b540b48b + `../2026-12-28_gbdt_libraries_vs_ydf_spo_aa_same_box_timing_m7i_48threads/optimized_aa_and_harness.patch`, one build per box for every YDF method.
- **LightGBM num_leaves** = min(131071, training rows). arms.py asks for 131071 leaves, which LightGBM reserves per tree: on small data that inflated time and memory
  (Bioresponse 23 -> 16 s, 87 -> 2.7 GB). Trees identical (checked on QSAR-TID-11). Packed classification cells reserve 0.3 x rows, same trees on two synthetic sets, retrained at one per row if a tree reached the limit.
  LightGBM RF times of the 2026-09 TabArena run (`speedup_map_by_dataset/suite_results.csv`) are inflated by this. HIGGS, SUSY, Epsilon have more rows than the limit, so they are not affected.
- **Epsilon:** YDF methods only (both libraries ran out of 391 GB on 2026-09-24), so it is in no suite mean. Its timing cells train only, except spo seed 1 (single-core post-processing takes 370 s).
- Two timing cells overlapped a file-reading check on the box and were timed again alone (guillermo LightGBM seed 3: 311 -> 312 s, hcdr_main LightGBM seed 2: 424 -> 420 s). The second value is in `cells.csv`.
- The libraries' RF modes are not standard random forests (see the table's footnote). XGBoost: subsample 0.632 without replacement. LightGBM: one tree at a time.
- Boxes: A = ariel-ydf-big-disc, C = ariel-spaa-ew-3, E = ariel-spaa-ew-5, F = ariel-ydf-2. 2026-12-29 12:18 - 17:46 UTC, 16.9 box-hours, about $82 on demand.
- Raw logs: gitignored `ariel_notes/results/2026-12-29_rf_libraries_vs_ydf_spo_aa_timing_48threads_and_auc_5seeds/box_*/`.
