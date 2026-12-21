Measurement, stored once. Library GBDT baselines on the SPO-advantage datasets. Index and rules: `benchmarks/results/kdd28/README.md`.

- **Question:** on the 77 datasets of tab:naive-dist-spo-accuracy-diminishes (34 natural + 43 trunks), how do XGBoost,
  LightGBM and CatBoost compare with single-machine SPO-GBT (kdd28_hao) and AA-GBT (kdd28_ydf), in test score and training time?
- **Settings (user request 2026-12-19):** library defaults except trees = 300 (YDF's) and depth 5 (= YDF max_depth 6, which
  counts the root as depth 1). XGBoost 3.4.1 (lr 0.3, hist 256 bins, min_child_weight 1, lambda 1), LightGBM 4.7.0 (lr 0.1,
  31 leaves, min_child_samples 20, 255 bins), CatBoost 1.2.10 (auto lr, symmetric trees, l2_leaf_reg 3, MVS subsample 0.8,
  254 borders). No early stopping: no eval set is passed, `trees_fit` = 300 in every row. 4 threads per fit (= the YDF rows),
  seeds 1-5, every fold of each dataset's eval suite. Exact params per row in the `params` column.
- **Eval:** the suites' own fold files, sha256-checked against the suite manifests (`data_sha` per row). Categoricals as
  ordinal codes (= the YDF rows). AUC = scikit-learn `roc_auc_score` (YDF rows: ydf_eval_v1), RMSE = numpy. Rows carry no
  `eval_suite` stamp for that reason: the generator checks dataset, fold, data_sha and seed against each row's `suite`.
  **loan_default folds hold +-inf** (f391, f627): XGBoost refuses inf, so the runner maps +-inf to +-float32 max for every
  library (order-preserving, count in `params.inf_cells_to_float32_max`). The YDF rows trained on the same inf values.
- **Machine:** EC2 ariel-ydf-big-disc (i-0a0cf01e612fff17b, r8i.24xlarge, Xeon 6975P-C), 12 shards x 4 pinned physical cores,
  SMT siblings idle, 2026-12-19 03:31-04:49 UTC. The YDF train_s it is compared with come from c8i.metal-96xl accuracy runs
  (4 threads, some on shared boxes): time ratios are approximate.
- **Code:** `benchmarks/src/distributed_spo_gbt/gbdt_defaults/run_gbdt_defaults.py --n_trees 300` on a worktree of
  origin/main 779d30dd. Fold rebuild, shard plan, logs: gitignored `ariel_notes/results/2026-12-19_gbdt_300trees_depth5_xgboost_lightgbm_catboost_spo_beats_aa_datasets/`
  (library-default tree counts: `ariel_notes/results/2026-12-18_gbdt_library_defaults_depth5_xgboost_lightgbm_catboost_spo_beats_aa_datasets/`).
- **Files:** `gbdt_300trees_all_rows.csv` (5955 fits = 397 folds x 3 libraries x 5 seeds).
- **Read by:** `benchmarks/src/utils/make_spo_aa_vs_libraries_summary_table.py` (heavy-dataset library scores) and `select_spo_clearly_beats_methods.py` -> `table_spo_aa_vs_libraries_summary_body.tex` (tab:gbdt-libraries-where-spo-outperforms-aa-summary, vectorized adaptive paper)
  (no float in main.tex yet).
