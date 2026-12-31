# Finder microbenchmark: Equal Width vs Vec. Random vs Exact, one build with the split loop (2026-12-31)

Question: how much of the Vec. Random over Equal Width gap is per-histogram setup (drawing and sorting thresholds) and how much is
the per-value lookup? Tests the sentence in the paper's "Equal Width as a Bound" paragraph (Overleaf 9a28a57).

## What ran

- Tool: `benchmarks/src/microbenchmarks/dynamic_threshold/finder_microbench.cc` with two new arms, `ew64` and `ew256`
  (`HISTOGRAM_EQUAL_WIDTH`, the harness's 'Equal Width'), EvaluateProjection level only. `build_recipe/finder_microbench.cc` is the file used.
- Build: `0b540b48b` + `vectorized_equal_width_highway.patch` + `regression_split_loop_and_equal_width.patch`, icx, `-O3 -march=native`,
  `training.cc` with `-DBIN_HWY -DBIN_BLK=512 -DBIN_BLK_STRUCT`. This is the recipe of the paper's rooflines (2026-12-30), not `origin/main`:
  vectorized Equal Width exists only as these patches. One binary serves every arm, so Random and Equal Width share the split loop.
- Cells: `--nodes=tree --level=EvaluateProjection --arms=exact,hist64,hist256,ew64,ew256 --threads=1,48 --ap=real`, SPAA RF profile, 5 passes.
- Boxes (m7i.metal-24xl, Xeon 8488C, SMT off, turbo on, apt timers masked): `ariel-ydf-2` (i-0d9b6dbc9812da990) HIGGS, SUSY, Epsilon.
  `ariel-ydf-3` (i-009c80a9da8f19251) YouTube-8M. Arms are compared within a dataset, so within one box.
- Guards in `build_recipe/run_box.sh`: dataset byte sizes, commit sha, `EW_HWY target=AVX3` in the log, binners `avx2_64` and `avx512_256`.

## Files

- `ariel-ydf-2/`, `ariel-ydf-3/`: per dataset the per-bin CSV, the gzipped per-node CSV, the bank histogram and the binary's meta file. Plus logs and provenance.
- `build_recipe/`: what went to the boxes (commit, the two patches, `run_box.sh`, the `finder_microbench.cc` used).
- `fit_setup_and_per_value.csv`, `gap_random_vs_equal_width.csv`: from
  `benchmarks/src/microbenchmarks/dynamic_threshold/analyze_equal_width_gap.py <this dir>` (fit ns_per_call = a + b * n per arm on the per-bin means, relative error).
- Paper figure `fig:split-search-setup-vs-kernel`: `benchmarks/src/microbenchmarks/dynamic_threshold/make_paper_figure_equal_width_setup_vs_kernel.py`
  (YouTube-8M, 1 thread. Exact bars are measured, histogram bars are the fit. "Kernel Time" is all work per row of the call, not the lookup alone).

## Not covered

- The lookup kernel timed alone (SPAA reviewer D). This times the whole finder call.
- GBT (regression finder). The bank is an RF classification tree.

## Results (2026-12-31, 13:25 to 13:59 UTC, both boxes stopped, about 1.4 box-hours, ~$7 on-demand)

All 8 cells ran (4 datasets x 1 and 48 threads), same binary md5 on both boxes, node banks equal to the 2026-12-16 run
(12,251 / 11,352 / 7,794 / 10,894 nodes). Numbers below are the 1-thread fits, `fit_setup_and_per_value.csv`.

| | Vec. Random | Equal Width | gap |
|---|---|---|---|
| setup per histogram, 64 bins | 1,078 to 1,149 ns | 990 to 1,050 ns | 88 to 98 ns (Equal Width is 91 to 92 % of Random) |
| setup per histogram, 256 bins | 3,689 to 3,786 ns | 3,089 to 3,188 ns | 576 to 601 ns (84 to 85 %) |
| per value, 64 bins | 6.70 to 6.91 ns | 5.41 to 5.45 ns | 1.29 to 1.46 ns (Random 1.24 to 1.27x) |
| per value, 256 bins | 6.45 to 6.69 ns | 5.44 to 5.52 ns | 1.01 to 1.18 ns (Random 1.18 to 1.21x) |

- Whole finder call, Random over Equal Width: 1.18 to 1.27x at 64 bins, 1.15 to 1.22x at 256 bins (n = 256, 4096, 65536, both thread counts).
- The gap is mostly the per-value lookup. Setup is half of the gap only at n = 67 to 75 rows (64 bins) and 490 to 595 rows (256 bins),
  6 to 7 % of it at 1,000 rows with 64 bins, under 1 % at 10,000.
- So "what remains over Equal Width is the drawing and sorting of thresholds" is wrong for nodes above about 70 rows (64 bins).
  Equal Width pays 84 to 92 % of Random's per-histogram cost itself: most of that cost is shared (hypothesis for which part:
  zeroing, suffix sum and scan of the bins, untested, the fine EvaluateProjection chrono would split it).
- 48 threads: every cost rises 20 to 35 %, the ratios stay within 0.01 to 0.02.
- Linear fit residual at most 5 % for the four histogram arms. The Exact fit is not linear and is not used.
