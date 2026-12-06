# runs/2026-12-05_cross_network_categorical_nan_mode_4sets_seeds1to5

Run record. Its cells live in `runs/2026-11-01_cross_network/` (overwritten in place), read by tab:cross-network and
fig:cross-network through `build_paper_inputs.py`.

- **Why:** the 4 CC18 sets' fold-0 files held a categorical NaN as the training-fold mean code. Rebuilt 2026-12-05 with the
  most frequent category (`accuracy_multi_thread/column_replication/prep_cc18_fold0.py`), suite hashes updated
  (`params/eval_suites/kdd28_cc18_fold0.sha256`, old ones in `legacy_data_sha`).
- **Files:** the 40 cells (adult, credit-approval, cylinder-bands, dresses-sales x in_worker (r0.00) / ship x seeds 1-5,
  all rc = 0) were written in place into `runs/2026-11-01_cross_network/table3_fullfix{,_seeds}/g*/results.csv`
  (`runs/2026-12-05_categorical_nan_mode_fix_reruns/catfix_rows.py`, seed 1 in table3_fullfix, seeds 1-5 in _seeds), so the
  table keeps one input layout. `launcher.log` (+ two failed collection attempts, no cell lost: missing gcsfs, local SSL certs)
- **Run:** Vertex AI, project ydf-distributed-spo-gbt, us-east1, n2-highmem-4, 1 manager + 4 workers, image
  `train-ydf:colship-fullfix-1ad2062f` (the 2026-11-01 run's), launcher `column_replication/run_vertex_colrep.py` from
  `git archive 1ad2062f`, run_id catfix20261205, `--levels 0,ship --num_trees 300 --max_depth 6 --extra_args "--cache_root
  gs://ariel_ydf_bucket/work/cache_cc18_catfix_20261205 --no_checkpoints --reuse_reader --barrier_csv --local_projection_count"`
  (= run_vertex_fixed.sh table3 + seeds 1-5). Data `gs://ariel_ydf_bucket/cc18_fold0_catmode_20261205` (all 68 files ==
  the updated manifest). Raw cells `gs://ariel_ydf_bucket/runs/colship-catfix_catfix20261205/`
- **Date:** 2026-12-05 17:15-17:43 UTC. Timing is a different Vertex day than the other 30 sets (2026-11-01).
- **Superseded 2026-12-05:** its rows were replaced by the same-day rerun of all 34 sets (`runs/2026-12-05_cross_network_same_day_rerun_cc18_34sets_seeds1to5`), because this rerun's day was not comparable with 2026-11-01 and it built the cache during timed cells.
