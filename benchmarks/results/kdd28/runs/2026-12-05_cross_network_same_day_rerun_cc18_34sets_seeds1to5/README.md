# runs/2026-12-05_cross_network_same_day_rerun_cc18_34sets_seeds1to5

Run record. Its 340 cells were written in place into `runs/2026-11-01_cross_network/table3_fullfix{,_seeds}/g*/results.csv`
(user decision 2026-12-05: "Yes, overwrite"), so tab:cross-network and fig:cross-network keep one input layout.

- **Why:** the fold-0 files of adult, credit-approval, cylinder-bands, dresses-sales changed (categorical NaN = mode, then
  caliper categorical), and a rerun of only those 4 sets on a later Vertex day was not comparable with the other 30: the
  30 unaffected sets run 5.7 % slower today (median tree_training_s ratio 1.057, IQR 1.031-1.078). So all 34 sets were rerun
  the same day. The earlier 4-set rerun (`runs/2026-12-05_cross_network_categorical_nan_mode_4sets_seeds1to5`) built its
  cache during the timed cells (seed 4 cache_build_s 19 s) and showed dresses-sales at 0.99x. Here a 1-tree pass built the
  cache first (cache_build_s = 0 in every timed cell, as on 2026-11-01) and dresses-sales is 0.83x (2026-11-01: 0.83x).
  That the cache build caused the 0.99x is a hypothesis this run supports but does not isolate.
- **Checks:** 300 cells of the 30 unaffected sets: test_acc, test_auc and num_conditions identical to 2026-11-01. Of the 4
  rerun sets only cylinder-bands' accuracy changed (caliper). Every file keeps its (dataset, seed, level) cell set, rc = 0.
- **Files:** the results are in the 2026-11-01 files (old lines: `outdated/2026-12-05_cross_network_pre_same_day_rows/`,
  manifest with each file's git HEAD sha256). Here: `launch.sh`, `launch.log`, `launcher_logs/` (warm = 1-tree cache pass,
  timed = the run, `cancelled_try1` = a first launch cancelled at PENDING when caliper became categorical).
  The 8 files stay in `params/output_gate_baseline.txt` (unstamped: the 1ad2062f image prints no effective-params line),
  hashes re-pinned 2026-12-05.
- **Run:** Vertex AI, project ydf-distributed-spo-gbt, us-east1, n2-highmem-4, 1 manager + 4 workers, image
  `train-ydf:colship-fullfix-1ad2062f`, launcher `column_replication/run_vertex_colrep.py` from `git archive 1ad2062f`,
  the 2026-11-01 grouping (4 snake-split groups), seeds 1-5, `--levels 0,ship --num_trees 300 --max_depth 6 --extra_args
  "--cache_root gs://ariel_ydf_bucket/work/cache_cc18_sameday_20261205b --no_checkpoints --reuse_reader --barrier_csv
  --local_projection_count"` (= run_vertex_fixed.sh table3). run_id sameday20261205b. Data `gs://ariel_ydf_bucket/cc18_fold0`
  (68/68 files == `kdd28_cc18_fold0.sha256`). Raw cells `gs://ariel_ydf_bucket/runs/colship-g{0..3}_sameday20261205b/`.
- **Date:** 2026-12-05 22:58-23:37 UTC.
- **Result:** geomean speedup 0.74x (unchanged). Totals 350 s in-worker, 561 s cross-network (2026-11-01: 338, 544).
