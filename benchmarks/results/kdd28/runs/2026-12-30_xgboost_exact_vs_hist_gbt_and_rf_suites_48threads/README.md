# XGBoost tree_method=exact on the datasets of tab:gbdt-libraries-where-spo-outperforms-aa-summary (GBT) and tab:train-time-vs-libraries (RF), 2026-12-30/31

- Runner `benchmarks/src/spaa27_experiments/run_xgboost_exact.py` (settings and loaders of run_gbdt_defaults.py and arms.py at HEAD, only tree_method differs). XGBoost 3.4.1.
- Timing: fold 0, 3 repeats at seed 1, 48 threads, one fit at a time, m7i.metal-24xl, SMT off, turbo on. Scores: every fold (RF x 5 seeds), packed: phase `accuracy` train_s is not a timing.
- GBT: 300 trees, depth 5, clean A/B (hist vs exact). XGBoost GBT has no randomness here, so one seed.
- RF is NOT an A/B against the table: exact rejects colsample_bynode and max_depth=0. Exact samples sqrt(F) features per tree LEVEL, depth cap 2000 (deepest tree 115).
  hist_bylevel is the fair pair for exact_bylevel, hist_bynode is the table's arm.
- Checks: hist scores equal the published ones on 118 of 118 GBT and 99 of 99 RF sets. Time ratio geomean 0.993 (GBT, 0.53-1.63 on single sets) and 1.015 (RF).
- One failed cell: RF hist_bynode on Epsilon (OOM, known). RF exact_bylevel on Epsilon fits (43 GB, AUC .8678 over 5 seeds). It has no 48-thread timing: the child died with the hist arm.
- `summary.txt` rows cover sets with library scores. The table's Large-scale speedup also uses bosch, mslr_web30k, nbaiot (timing only, box_A_extra): with them exact is 2.33x and hist 18.9x over SPO-GBT.
- Boxes: A = ariel-ydf-big-disc, E = ariel-spaa-ew-5, F = ariel-ydf-2, W = ariel-ydf-wide-tall-2 (r8i.48xlarge, prostate scores only). All stopped, big-disc back on r8i.24xlarge. About $75 (estimate).
- Not run: RF rows HIGGS and SUSY, RF timing on Epsilon.
- Read by `benchmarks/src/utils/make_spo_aa_vs_libraries_summary_table.py` (GBT exact) and `make_rf_vs_libraries_table.py` (RF exact_bylevel): speedup columns only. Raw box dirs, `collect.py`, `summary.txt`: gitignored `ariel_notes/results/2026-12-30_xgboost_exact_vs_hist_gbt_and_rf_suites_48threads/`.
