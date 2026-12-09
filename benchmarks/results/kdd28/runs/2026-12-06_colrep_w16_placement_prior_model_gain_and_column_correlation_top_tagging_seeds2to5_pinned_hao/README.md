# W = 16 placement arms (prior_model_gain, column_correlation), top_tagging, seeds 2-5

- **What:** completes top_tagging's placement arms to 5 seeds (seed 1 in runs/2026-12-05_..._prostate_top_tagging_seed1_hao). r = 0.01..0.25,
  both strategies, fold 0, 88 cells + 4 priors. Profiles `kdd28_hao.colrep_{prior_model_gain,column_correlation}_w16_r0_to_25pct`, suite
  `kdd28_wide_tall_candidates`. User 2026-12-06: "run the remaining 4 seeds of top-tagging alone ... optimize the box usage".
- **Box:** ariel-ydf-8 (c8i.metal-96xl, SMT + turbo on), same checkout and binary as seed 1 (origin/main a85c0b7d, f171a9eec46b).
- **Method:** 4 seed pipelines, each `numactl --physcpubind` to 48 primary cores, driver --cpus 32 (2 cells), from 21:05Z also the 48 SMT
  siblings (live `taskset`, set_affinity.sh, ~5-8 % faster per tree, noisy). Pinning probe (same models, more box throughput):
  ariel_notes/results/2026-12-06_user_cpu_growth_under_concurrency_dgbt_analysis/.
- **Incident:** v1 (17:59Z) used `--membind` and a low memory model. 3 cells were OOM-killed node-locally at 18:34Z
  (CONSTRAINT_MEMORY_POLICY; a top_tagging cell at r = 0.25 = ~85 GB anon + ~10 GB /dev/shm cache). v2 (18:41Z): no membind,
  20 GB + 17 GB/copy, 175 GB per pipeline. The 3 rc = -9 rows stay in the CSVs; generators read rc = 0 rows (22 per seed).
- **Timeline / cost ($17.99/h):** v2 18:41Z to 03:40Z (9.0 h, ~$162). v1 lost 0.7 h (~$12). Idle until the CPU alarm stopped the box
  at 04:41Z (~$18, the Mac slept so the end was not caught), plus a 0.7 h restart to mirror (~$12).
- **Checks:** 88/88 cells rc = 0, no duplicate keys, profile, bin_sha, seed, git stamped. placement_sha equals its file, held_cols
  equal the random arm's at the same r, on all 88. The 4 priors equal the recorded r = 0 W = 16 cells (AUC and logloss). check_rows
  (coverage=False) OK per seed.
- **Files:** CSVs as placement/wt_toptag/seed<s>/{prior_r0,run}/, placement files + owner dumps in the tarball. Scripts, cell logs,
  models: ariel_notes/results/2026-12-06_colrep_w16_placement_prior_model_gain_and_column_correlation_top_tagging_seeds2to5_pinned_hao/.
