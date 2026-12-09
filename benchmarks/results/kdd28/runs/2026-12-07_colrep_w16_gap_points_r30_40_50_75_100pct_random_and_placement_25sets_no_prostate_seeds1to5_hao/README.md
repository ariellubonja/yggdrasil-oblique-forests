# W = 16 column replication: gap points r = 0.3, 0.4, 0.5, 0.75, 1 (random and placement arms), 26 sets

**Labels:** fig:column-replication-w16-r0-to-50pct (and -regression, -trajectories) once the floats move to the 2026-12-07 grid.

- **Request (user, 2026-12-07):** every W = 16 colrep set and arm has r = 0.01..0.25, 0.3, 0.4, 0.5, 0.75, 1 ("lets ensure we have this
  r data for all"), then "run non-prostate, and check your clever hypothesis about r=1 being equivalent everywhere", then "at the end
  start the 1 prostate seed based on what happens with r=1".
- **Cells (all rc = 0, 8482 rows):** random arm (profile `kdd28_hao.colrep_w16_r75_100pct`) r = 0.75, 1 on the 26 W = 16 sets
  (where_spo_beats_aa_cls_w16@1 + _reg_w16@1), seeds 1-5. Placement arms prior_model_gain and column_correlation
  (`colrep_<strategy>_w16_r30_40_50_75_100pct`) r = 0.3, 0.4, 0.5, 0.75, 1 on the 25 sets other than prostate, seeds 1-5, except
  top_tagging seeds 2-5 and prostate (seed 1 only), which ran without r = 1 (`..._w16_r30_40_50_75pct`, see the r = 1 result).
  Placement files reused from the runs that made them (2026-11-30, 2026-12-01 x2, 2026-12-05, 2026-12-06); the driver checked each
  manifest sha and training-fold sha. Layout: `random/<group>/seed<s>/<table>/results.csv`, `placement/<group>/seed<s>/run/<table>/results.csv`.
- **r = 1 result (measured):** at r = 1 every worker holds every column, so the placement arm cannot matter (held features are sorted,
  replicators are in worker order, the random rankings use their own RNG stream). All 1392 r = 1 placement cells (696 per strategy,
  24 sets, top_tagging seed 1 only) equal the random r = 1 cell of the same dataset, fold and seed on test_acc, test_auc,
  test_logloss, test_rmse, num_conditions, num_oblique and num_multi_col (`check_r1.py`). So r = 1 placement = random r = 1; the
  skipped r = 1 placement cells take the random r = 1 value.
- **Reproduction:** the 660 new random r = 1 cells with a recorded W = 16 r = 1 cell (2026-11-21 / 11-22 runs, same eval suite,
  fold, seed) equal it on test_auc, test_rmse and num_conditions.
- **Checks:** every CSV passes the profile check (kdd28_hao + its arm) and the eval-suite check (dataset, fold, data_sha, metric,
  seed, validation, early stopping). Completeness: random 26 sets x folds x 5 seeds x {0.75, 1}; placement every (set, fold, seed,
  strategy) has its grid. No duplicates.
- **Code and boxes:** origin/main a85c0b7d + `overlay.tgz` (harness files of the working tree: params/ with the new profiles, driver),
  built on each box, `train_distributed_gbt` sha256 f171a9eec46b (= the earlier colrep runs). Main run on ariel-ydf-4
  (m8i.metal-96xl, 1.5 TB, $20.32/h) 2026-12-07 21:19Z to 2026-12-08 08:04Z; prostate random seeds 1, 2, 4 and placement on
  ariel-ydf-8 (c8i.metal-96xl, $17.99/h) 00:25Z to 07:35Z; seeds 3, 5 on ariel-ydf-4. ariel-ydf-1 only served data copies.
  W = 16, 2 threads per worker, 300 trees, SMT and turbo on.
- **Incidents:** (1) 2026-12-08 02:24Z OOM on ariel-ydf-8: lane budgets summed to 860 GB on a 755 GB box after a rebalance; two
  prostate cells were killed (one logged rc = -9 in random seed 2, rerun to rc = 0) and three drivers stopped; restarted within
  660 GB, rc = 0 cells resumed. (2) Pipelines were restructured four times on review advice (memory model from measured RSS, two
  top_tagging lanes, more slots for the small sets, prostate moved and rebalanced); every restart resumed from the rc = 0 rows.
- **Cost (on-demand, estimate from box hours):** ariel-ydf-4 ~11.5 h ≈ $234, ariel-ydf-8 ~7.8 h ≈ $140, ariel-ydf-1 ~0.7 h ≈ $12,
  total ≈ $385 (incl. ~$10 idle on ariel-ydf-4 after 08:04Z).
- **Scripts and logs:** `ariel_notes/results/2026-12-07_colrep_w16_gap_points_r30_40_50_75_100pct_random_and_placement_25sets_no_prostate_seeds1to5_hao/`
  (run_gap*.sh, run_prostate*.sh, switch*.sh, check_r1.py, box_ydf4/ and box_ydf8/ results_logs.tgz).
