# W = 16 column replication on the 43 trunks: random r = 0.75, 1 and placement r = 0.75 (r = 1 checked on seed 1)

**Labels:** fig:column-replication-w16-trunk, fig:column-replication-w16-trunk-trajectories (2026-12-09 grid r = 0..1).

- **Request (user, 2026-12-09):** "run trunk if we didn't already. if we have, add it to the paper" (the trunk floats were at r <= 0.5).
- **Cells (all rc = 0, 4730):** the 43 trunks of trunk_table_selected@1 (22 of kdd28_trunk_generator_screen in `random|placement/trunk/`,
  21 of kdd28_trunk_mix_screen in `.../mix/`), 5 folds x seeds 1-5. Random `kdd28_hao.colrep_w16_r75_100pct` r = 0.75, 1 (2150).
  Placement `colrep_<strategy>_w16_r75pct` r = 0.75 (2150) and, seed 1 only, `colrep_<strategy>_w16_r75_100pct` r = 1 (430).
  Placement files reused from runs/2026-12-02_colrep_w16_placement_..._trunk43_seeds1to5_hao (manifest and training-fold sha checked).
- **r = 1 check (measured):** all 430 seed-1 r = 1 placement cells equal random r = 1 of the same trunk, fold and seed on test_acc,
  test_auc, test_logloss and the tree counts (`check_r1.py`), as on the real datasets (1392 of 1392). Seeds 2-5 take the random cell.
- **Data:** the 22 generator trunks were rebuilt on the box (their folds were deleted 2026-12-04 for disk) with
  `benchmarks/data/prep_trunk_generator_screen_folds.py` (venv numpy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0): 220 of 220 fold files
  match `benchmarks/data/kdd28_trunk_generator_screen_manifest.sha256`. Mixture folds from the 2026-12-01 mixture screen. The driver's
  eval-suite pre-flight checked every fold hash.
- **Code and box:** origin/main a85c0b7d + overlay.tgz (params/ with the trunk profiles, driver), built on the box,
  `train_distributed_gbt` sha256 f171a9eec46b. ariel-ydf-4 (m8i.metal-96xl), 2026-12-09 17:41Z to 19:32Z; mix 320 slots, trunk 160
  (pre-launch review), max_weight 16. A first trunk start at 17:41Z failed on the dangling folds (rc = 1, no cells), rerun at 17:57Z.
- **Cost (on-demand):** ~2 h of ariel-ydf-4 ≈ $41.
- **Scripts and logs:** `ariel_notes/results/2026-12-09_colrep_w16_trunk43_gap_points_random_r75_100pct_and_placement_r75pct_seeds1to5_hao/`.
