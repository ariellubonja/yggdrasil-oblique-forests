Measurement, stored once. Library GBDT baselines on every dataset of the former tab:spo-vs-aa-summary (vectorized adaptive paper, removed 2026-12-21), and a
same-box training-time comparison. Index and rules: `benchmarks/results/kdd28/README.md`.

- **Question:** unbiased (no dataset selection) accuracy of XGBoost, LightGBM and CatBoost next to single-machine SPO-GBT and
  AA-GBT, and their training time against SPO-GBT and AA-GBT on the same box (user request 2026-12-19).
- **Library settings:** library defaults except 300 trees and depth 5 (= YDF max_depth 6), no early stopping (no eval set,
  `trees_fit` = 300 in every row), 4 threads, every fold of each dataset's eval suite x seeds 1-5. XGBoost 3.4.1, LightGBM 4.7.0,
  CatBoost 1.2.10. Runner `benchmarks/src/distributed_spo_gbt/gbdt_defaults/run_gbdt_defaults.py --n_trees 300`.
- **Accuracy:** SPO/AA are not rerun: the KDD28 SPO-vs-AA per-dataset means (kdd28_hao / kdd28_ydf, 4 threads, seeds 1-5) are
  reused (user decision 2026-12-19: thread count only changes GBT RNG). Library rows: `library_rows_300trees.csv` (this run) plus
  `../2026-12-19_gbdt_300trees_depth5_xgboost_lightgbm_catboost_spo_beats_aa_datasets/` (23 overlapping and 3 large sets).
  115 of the 124 datasets have library scores. Not run (cost): bosch, istella, kitsune, mslr_web30k, nbaiot, cooking_time_full,
  delivery_eta_full, maps_routing_full, weather_full.
- **Timing:** fold 0, seed 1, one cell at a time per box, 4 threads, m7i.metal-24xl, SMT off, turbo on, apt timers masked, bazel
  server stopped. Per dataset, YDF SPO-GBT (harness, kdd28_hao.distacc_single_spo), AA-GBT (kdd28_ydf.distacc_single_aa) and the
  three libraries ran on the same box (`same_box_timing.csv`, YDF rows `ydf_timing_rows_all.csv`; use the rows of the dataset's
  own box from `datasets.csv`). 113 datasets timed (the 12 heaviest by YDF time not timed). YDF code: origin/main 779d30dd, built
  on each box (md5 differs across boxes: 3a982d38 on A, bc6860a2 on the others; within-box ratios are unaffected).
  The re-timed YDF models differ from the reused accuracy cells by RNG (thread-count and job-cap changes since those runs).
- **Boxes:** A = ariel-ydf-big-disc (i-0a0cf01e612fff17b, retyped r8i.24xlarge -> m7i.metal-24xl for the run, restored after):
  13 large-scale sets. B = ariel-ydf-2: CC18 nomao, Bioresponse. C = ariel-spaa-ew-3, D = ariel-spaa-ew-4: CC18 16 each.
  E = ariel-spaa-ew-5: TabArena, regression, multiclass, wide. 2026-12-19 22:43 - 2026-12-20 02:02 UTC, about $35 on-demand.
- **Harness change:** `run_kdd28_ydf_ec2.py --cc18_arms` (driver only, no model change): the cc18 table otherwise also runs
  cc18_spo / cc18_aa_spo under kdd28_ydf (YDF-default oblique, ~450 s per nomao fold), not needed here. Boxes C and D ran them
  before the flag existed (rows present, unused).
- **Raw box dirs (logs, every CSV):** gitignored `ariel_notes/results/2026-12-19_gbdt_libraries_vs_ydf_spo_aa_same_box_timing_m7i_4threads/box_{A..E}/`.
- **Read by:** `benchmarks/src/utils/make_spo_aa_vs_libraries_summary_table.py` -> `paper/vectorized_adaptive_spaa27/tables/table_spo_aa_vs_libraries_summary_body.tex`.
