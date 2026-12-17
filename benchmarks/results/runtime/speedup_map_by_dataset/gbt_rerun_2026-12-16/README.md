# SPO-GBT rerun, 2026-12-16/17: parallel prediction update + oblique jobs = min(T, P)

Code: origin/main c060dfc3 + `git revert --no-commit 5e42cd20` (icx 2025.2.1, built on the box). Base for A/B: 6885c576 (SPAA binaries).
Box: ariel-ydf-1 (i-0f90f7764082bf21a), retyped m8i.metal-96xl -> m7i.metal-24xl, SMT off, turbo on, 48 threads, one cell at a time.
Probes on ariel-ydf-3 (SPAA box). Logs and models: `ariel_notes/results/2026-12-16_spo_gbt_rerun_parallel_predict_no_job_cap/` (gitignored).

- `speedup_map_gbt_rerun.csv`: 55 tab:train-time-gbt-depth6 cells (7 narrow F < 480 + Epsilon, YouTube-8M, Trunk 1M x 512, 1M x 2048,
  5 SPO-GBT fullproj arms each), argv = recorded cmd + `--projection_density_factor 1.5` (55/55 checked). Merged into `../speedup_map.csv`
  in place; replaced rows in `superseded_speedup_map_rows.csv`.
- `suite_rerun_spaa_head_check.csv`: 918 suite GBT rows (5 SPO-GBT fullproj + aa_gbt_exact, rep 0, study folds from `folds_spaa/`,
  306 files hash-checked) + 3 large aa_gbt_exact rep 0. `large_aa_rep2_spaa_head_check.csv`: aa_gbt_exact rep 2 (timing repeat).
  Merged by `benchmarks/src/spaa27_experiments/merge_gbt_rerun_2026_12_16.py`; replaced rows in `superseded_*.csv`.
- Kept from September: the 10 trunks with F >= 4096 (cap never bound, trees identical; 30-tree A/B `smoke/ab_30trees_*.csv`:
  -4.1 % .. +8.5 %, no consistent sign).
- `smoke/identity_1thread_*.csv`: 23/23 cells byte-identical trees, base vs head, 1 thread.
- Not rerun: GBT Equal Width columns (spo_gbt_ew*_fullproj, 2026-12-10, pre-cap-removal code), user request.
