# 48-thread GBT timing for Table 1 of the Vect. Adaptive paper (tab:gbdt-libraries-where-spo-outperforms-aa-summary), 2026-12-28/29

- Cells: fold 0, seed 1, 300 trees, depth 6 (libraries max_depth 5), 48 threads, one cell at a time, m7i.metal-24xl, SMT off, turbo on.
  119 small sets x 7 arms x 3 repeats, 6 big sets x 5 arms x 1 repeat. 2529 cells, all rc 0. `cells.csv` (collect.py), `table1.py` = speedups.
- Arms: spo (kdd28_hao), aa (kdd28_ydf, Exact), aa_opt (same, optimized code), aa_opt_bin (+ pre-binned 255), xgboost, lightgbm, catboost.
- Code: origin/main 0b540b48b. spo and aa: plain build. aa_opt*: + `optimized_aa_and_harness.patch` (gbt-speedups-combined, discretize flag,
  2 MiB histogram gate, harness edits), uncommitted, worktree `.claude/worktrees/timing-48t`.
- Harness edits (uncommitted): `--aa_prebinned`, `--cc18_folds`, `*_prebinned255` sub-profiles, drift check on discretize_numerical_features, `--stream_load`.
- Binning: outside train_s for aa_opt_bin, single-threaded at load, reported as bin_s (log timestamps). Libraries include theirs in fit().
- maps_routing_full libraries: the pandas loader was OOM-killed (391 GB) before training. Rerun with --stream_load (same values and layout on a test file).
- Boxes: ew-3 (CC18), ew-5 (other small + 5 big), ydf-big-disc (17 large-scale + epsilon), ydf-2 (maps_routing_full, top_tagging). Every dataset ran all arms on one box.
- top_tagging rc != 0 lines in box_A/logs/progress.log are expected: the set had moved to ydf-2.
- hiva_agnostic is timed but in no Table 1 row, as in the 4-thread run.
- Raw box dirs (logs, every CSV): gitignored `ariel_notes/results/2026-12-28_gbdt_libraries_vs_ydf_spo_aa_timing_48threads/box_*/`.
- Read by: `benchmarks/src/utils/make_spo_aa_vs_libraries_summary_table.py` (speedup columns: median of 3 repeats, AA Exact = aa_opt,
  AA Pre-Hist. = aa_opt_bin with binning time. The 6 big sets have no optimized-AA cells and are left out of the speedups).
- **Unequal comparison, accepted (user, 2026-12-29):** both AA columns run the optimized GBT code, SPO the normal build, so AA's speedup over SPO is
  slightly high. The same optimizations speed up SPO-GBT by only 2-8 % (Epsilon 1.9 %, SUSY 8.2 %, measured 2026-12-12 at exponent 0.5 with the
  old job cap, `ariel_notes/results/2026-12-12_spo_gbt_runtime_breakdown_susy_epsilon/`), not worth a costly SPO rerun. Library columns unaffected.
