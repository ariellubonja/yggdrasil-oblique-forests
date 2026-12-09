# W = 16 placement arms (prior_model_gain, column_correlation), prostate + top_tagging, seed 1

- **What:** the two sets the W = 16 placement curves lacked. r = 0.01..0.25 (11 r), both strategies, prostate 5 folds (110 cells),
  top_tagging 1 fold (22 cells), seed 1 only (user 2026-12-05: "run it for 1 seed"). Profiles
  `kdd28_hao.colrep_{prior_model_gain,column_correlation}_w16_r0_to_25pct`, suite `kdd28_wide_tall_candidates`.
- **How:** as the 2026-12-01 trunk34_and_new_picks placement arms: r = 0 priors with owner dumps (`run_prior_r0.py`), `make_placement.py`,
  then the driver's `colrep_placement` with `--skip_duplicate_replica_counts` on the random arm's seed-1 CSVs (dropped none).
- **Box:** ariel-ydf-8 (c8i.metal-96xl, SMT + turbo on), 2026-12-06 04:46Z to 16:03Z, about $212 on-demand (estimate). Code origin/main
  a85c0b7d (no core change since aecdb0ce), built on the box: `train_distributed_gbt` sha256 f171a9eec46b, byte-identical to the
  random arm's binary.
- **Checks:** 132 rows, rc = 0, no duplicate keys, profile, bin_sha, seed and suite stamped on every row. placement_sha equals
  its file on 132 of 132. held_cols equal the random arm's at the same fold and r on 132 of 132. The 6 priors equal the recorded
  seed-1 r = 0 W = 16 cells (AUC and logloss identical). `check_rows(..., coverage=False)` OK on all 4 CSVs. Plain `params.py check-eval`
  stops only on coverage (31-32 of 33 suite datasets absent, subset by design).
- **Efficiency reviews:** pre-launch, 20 min, 1 h, 3 h, 10 h (Opus high). Acted: a rebalance watcher (3 h) to give top_tagging the
  box when prostate ended, then disabled at 10 h (would have discarded ~780 top_tagging trees for ~5 min gain). Nothing else qualified.
- **Files:** CSVs here as `placement/<group>/seed1/{prior_r0,run}/`, placement files and owner dumps in the tarball. Scripts, cell logs,
  models: `ariel_notes/results/2026-12-05_colrep_w16_placement_prior_model_gain_and_column_correlation_prostate_top_tagging_seed1_hao/`.
