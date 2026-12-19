# EW vs vectorized Random binning: per-sample cycle breakdown of the histogram Assign loop (2026-12-11)

Question: why is a correct Equal Width (EW) binner not faster than the AVX "vec" Random binner in SPO-RF training?

Box: ariel-spaa-ew-2 (i-0ae846d7446f802cc, m7i.metal-24xl, 48 cores, SMT off, turbo on), 17:57 to 19:13 UTC, stopped after.
Source: `~/yggdrasil-oblique-forests` at 025a72b3 + revert of 5e42cd20, icx, `-O3 -march=native`.
Flags as the 2026-12-11 EW timing verification: sqrt(F) projections, density 1.5, 64 bins, seed 1.
Sample-projection = one (row, projection) visit of the Assign loop. Counts come from `x86/bin_stats.txt`.

## Variants (measurement only, `bin_loop_variants_measurement_only.patch`, never commit)

All are byte-identical to their reference model family (`x86/model_nodes_md5.txt`): R = Random, v2 = stock EW, v3 = inexact EW.

- `inl_*`: `HistogramBinner::Index` force-inlined (icx leaves it out of line in the paper binary).
- `2p_*`: two passes, lookup into an index buffer (scope `SortFeatures`), then update (scope `SortScanSplits`).
- `null2p`: extra timing-only pass with no lookup (value load, NaN check, index store).
- `lean_*`: one `uint32` increment per sample instead of the 3 read-modify-writes of `CandidateSplit`.
- `lean2_*`, `splith_*`: even and odd samples go to two tables (breaks same-bin store-to-load chains of adjacent samples).
- `simd2p_v2`, `simdlean2p_v2`: 16-lane AVX-512 closed-form EW with threshold-table edge correction, two-pass.
- `stats_*`: counts samples and same-bin-as-previous hits.

## Files

- `budget_table.txt` (from `chrono_cycles.csv`): cycles per sample-projection per scope and arm, 4 cells.
- `timing_summary.txt` (`x86/timing.csv`): end-to-end medians, 240 trees, 48 threads, 4 cells, 3 to 5 reps.
- `treecount_summary.txt`: end-to-end ratio and pool utilisation at 48, 240 and 960 trees.
- `mclear_topdown_single_thread.txt`, `alias_counters_single_thread.txt`, `lean48_counters.txt`: perf stat counters.
- `x86/perf/*.annot.txt`: perf annotate (cycles:pp) of the histogram finder. `x86/asm/`: its disassembly per variant.
- Scripts: `x86_build_variants.sh`, `x86_run_tests.sh`, `x86_run_extra.sh`, `x86_run_lean48.sh`, `x86_run_treecount.sh`,
  `analyze_chrono.py`, `budget_table.py`, `analyze_timing.py`.

## Result in one table (cycles per sample-projection)

| | trunk 1M x 512, depth 10, 48 threads | trunk 1M x 32, depth 6, 1 thread |
|---|---|---|
| NodeTrain, fused vec | 62.8 | 43.8 |
| Assign loop, fused: vec / EW v2 / EW v3 | 13.5 / 14.3 / 10.0 | 13.2 / 14.1 / 9.1 |
| value load + NaN check + index store | 2.5 | 1.3 |
| lookup: vec / EW v2 / EW v3 / EW 16-lane exact | 4.4 / 5.4 / 2.5 / 1.4 | 4.9 / 6.0 / 2.9 / 1.4 |
| update: struct / lean | 5.4 / 3.7 | 4.4 / 1.9 |
| fused minus two-pass (vec) | 1.1 | 2.6 |

## Caveats

- Wall time at 240 trees (5 per thread) is not proportional to CPU work for `lean_v2:R`: fewer cycles, lower pool
  utilisation (0.885). At 960 trees it converges (0.976). Cause not identified. Use `treecount_summary.txt` for that arm.
- The mechanism of the fused-loop penalty is not identified. Ruled out by counters: memory-ordering clears, 4K aliasing,
  branch mispredicts.
- `x86/mclear` run 1 of `lean_v2_R` (70.2 cycles) is an outlier. Six later runs give 57.5 to 57.8.
- Binaries were not copied back (29 files, 8 MB each). Rebuild with `x86_build_variants.sh`.
