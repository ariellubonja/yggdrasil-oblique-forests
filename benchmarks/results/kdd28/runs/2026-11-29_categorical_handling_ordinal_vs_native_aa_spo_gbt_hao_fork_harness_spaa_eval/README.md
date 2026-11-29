# runs/2026-11-29_categorical_handling_ordinal_vs_native_aa_spo_gbt_hao_fork_harness_spaa_eval

Measurement, stored once. Floats read it through their `inputs.txt`. Index and rules: `benchmarks/results/kdd28/README.md`.
Replaces the stashed PyPI-ydf runs under `outdated/2026-11-29_categorical_handling_*` (user directive 2026-11-29: rerun
on this fork, through the harness, Hao's params).

- **Files:** `cathandling/results.csv` (1020 rows, all rc = 0): 22 SPAA-eval datasets with categorical columns
  (`cat_columns.json`, 20 TabArena with 5 folds, homecredit-default and homesite-insurance with 1 chronological fold),
  seed 1, 10 arms. `driver.log` (ordinal and native arms, 408 cells), `driver_derived.log` (dropped and mean-label arms,
  612 cells), `cathandling/logs/` (one harness log per cell, argv on line 1), `derived_manifests/<transform>.json`
- **Arms:** `aa_ordinal`, `spo_ordinal`: the suite's fold files as they are (ordinal codes). `aa_native`: AA with
  `--categorical_columns` (YDF CATEGORICAL, CategoricalIsIn splits, YDF dictionary defaults). `spo_native_cat`: SPO with
  `--categorical_columns --oblique_categorical_axis_aligned` (projections over the numerical columns, axis-aligned splits on
  the categorical ones). `*_dropped`, `*_meanlabel`, `*_meanlabel_oof`: registered fold transforms (`params/transforms.py`
  `drop_categoricals`, `mean_label`, `mean_label_oof`: 5 label-stratified parts, seed 1, test rows use the whole training
  fold), rows stamped `eval_suite=kdd28_tabarena33~<transform>` with the SOURCE folds' data_sha. Amazon_employee_access has
  only categorical features: its dropped arms train a constant predictor (AUC .5)
- **Rebuild:** on the box, from the repo root at the commit below:
  `python3 benchmarks/src/distributed_spo_gbt/params/transforms.py apply <transform> --folds ~/spo_vs_gbt/folds --out <derived> --cat_columns <run>/cat_columns.json`
  for each transform, then `python3 benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out <run> --bin_dir <bin> --tab_folds ~/spo_vs_gbt/folds --tables cathandling --profile kdd28_hao --cat_columns <run>/cat_columns.json --derived_root <derived> --cpus 384 --single_threads 4`
- **Profile:** `kdd28_hao` arms `distacc_single_aa` (AA, `--ydf_defaults`) and `distacc_single_spo` (SPO, explicit Hao flags:
  exponent 1, max 1000, density 1.5, BINARY, EXACT, 300 trees)
- **Settings:** 300 trees, depth 6, min examples 5, no validation split, no early stopping, seed 1, 4 threads per cell,
  `num_candidate_attributes` -1. Every row carries the profile stamps (`params.py check-effective`)
- **Eval suite:** `kdd28_tabarena33` (strict pre-flight: dataset, fold, source data_sha, label, metric). Derived arms:
  appendix tier, read only by floats that declare the transform (`eval_suites.json` `_generators`)
- **Machine:** EC2 c8i.96xlarge `ariel-ydf-1` (i-0f90f7764082bf21a), 96 concurrent cells x 4 threads
- **Date:** 2026-11-29 (ordinal and native arms 20:48-20:52 UTC, derived arms 21:10-21:12 UTC)
- **Code:** git `91e6e647` + uncommitted `examples/train_oblique_forest.cc` (`--categorical_columns`,
  `--oblique_categorical_axis_aligned`, byte-identical to the file committed in `4fc82eab`, sha256[:12] `df22681825b7`),
  `accuracy_multi_thread/run_kdd28_ydf_ec2.py` (table `cathandling`),
  `params/{evalsuite,params,transforms}.py`, `params/eval_suites.json`. Binaries built on the box with icx (`bazel build -c opt`),
  `train_oblique_forest` sha256[:12] `2cd6aad5a290` (the rows' `bin_sha`). Model identity check of the binary change: PASS (7 arms, flags off)
- **Raw cells:** `cathandling/logs/`. Models not kept (box `~/catenc_fork_runs/.../cathandling/models`, wiped on stop)
