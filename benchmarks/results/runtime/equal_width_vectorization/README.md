# Equal Width histogram binning: vectorization study (branch `vectorized-equal-width`)

Question: why was the Equal Width (EW) column of tab:train-time-by-depth 1.45x slower than Vectorized Random, and how fast
can an exact EW lookup be? Runs: 2026-12-10 to 2026-12-18, m7i.metal-24xl (Xeon 8488C, 48 cores, SMT off, turbo on), icx 2025.2.1.

`main` holds the one change that explains the slow column: the EW path of `HistogramBinner::Index` is forced inline.
This branch holds everything else, behind macros in `training.cc` that are all off by default (default build = `main`).

## Headline (train time / Vectorized Random, trunk 1M x 512, depth 10, 64 bins, 240 trees, 48 threads)

| EW version | macros on `training.cc` | time / vec Random |
|---|---|---|
| upstream arithmetic, lookup left as a call (old `main`) | none | 1.45 to 1.49 |
| lookup inlined (now `main`, bf07d481) | none | 1.08 (A/B on main: 24.7 s vs vec 22.9 s. 1.04 was the scalar build) |
| reciprocal + stored-threshold edge check, scalar | `EW_VARIANT=2`, `BIN_FORCE_INLINE` | 1.00 |
| 16 lanes, same loop and update as vec Random | `EW_VARIANT=2`, `BIN_BLK=512`, `BIN_BLK_STRUCT` | 0.92 to 0.96 |
| 16 lanes + one-counter update | `EW_VARIANT=2`, `BIN_BLK=512` | 0.88 to 0.90 |
| Highway kernel (run-time dispatch), stock update | `BIN_HWY`, `BIN_BLK=512`, `BIN_BLK_STRUCT` | 0.92 |
| Highway kernel + one-counter update | `BIN_HWY`, `BIN_BLK=512` | 0.89 |
| + 16-lane MinMax (also helps vec Random: 0.93 to 0.94) | add `BIN_SIMD_MINMAX` | 0.83 to 0.84 |

Every exact variant gave byte-identical models to upstream EW on the cells checked (3 per variant). Not a guarantee:
see "Exactness" in `2026-12-12_ew_binning_lower_bound/README.md`.

## Macros (pass with `--per_file_copt=.*training\\.cc@-D...`)

- `BIN_FORCE_INLINE`: also inline the Random lookup and the AVX kernels (native builds only).
- `EW_VARIANT=1|2|3`: reciprocal with division edge check / stored-threshold edge check (exact) / no edge check (inexact).
- `BIN_TWOPASS`, `BIN_LEAN_UPDATE=K`, `BIN_SPLIT_HIST`, `BIN_SIMD_EW`: whole-node two-pass loop, one-counter update,
  two interleaved tables, 16-lane EW with gathers.
- `BIN_BLK=N` (0 = whole node): blocked two-pass loop with the one-counter update. `BIN_BLK_STRUCT`: stock update instead.
  `BIN_BLK_NOCORR`, `BIN_BLK_NULL`, `BIN_DUP_LOOKUP`, `BIN_DUP_UPDATE`: timing-only probes.
- `BIN_UPMATH` (`BIN_UPMATH_STRICT`): 16-lane AVX-512 kernel with upstream arithmetic (float ops pinned as written).
- `BIN_HWY`: Highway kernel in `histogram_ew_hwy.{h,cc}`, upstream arithmetic, any bin count, `HWY_DYNAMIC_DISPATCH`.
- `BIN_SIMD_MINMAX`: 16-lane `MinMaxNumericalAttribute`. `BIN_STATS`: sample counters.

The AVX-512 kernels need `-march=native` (or a CPU with AVX-512) and 64 bins. `BIN_HWY` has neither limit.

## Runs (each dir: README or summary, scripts, CSVs. Raw logs, perf and asm stay in `ariel_notes/results/<same name>/`)

- `2026-12-11_ew_timing_verification/`: EW vs Random scalar vs vec, EW variants 1 to 3, first asm evidence.
- `2026-12-11_ew_binner_compiler_comparison_icx_gcc_clang/`: icx, gcc 15, clang 21.
- `2026-12-11_ew_vs_vec_binning_cycle_breakdown/`: per-sample cycle budget of the Assign loop.
- `2026-12-12_ew_binning_lower_bound/`: lower bound and `blk512`, MinMax, repeats, ProjEval vs DRAM traffic, lookup-only
  comparison, upstream-arithmetic kernel, Highway kernel, the A/B of the inline change on `main`. The `*.patch` files are
  the code as timed, against 025a72b3 + revert of 5e42cd20.
- `2026-12-28_spaa_train_time_by_depth_252_cells_highway_vs_inlined_vs_vec_random/`: Highway kernel, stock update, on
  every tab:train-time-by-depth cell. 0.91 (64 bins) and 0.90 (256 bins) of Vec. Random. First 256-bin timing.
- `2026-12-29_vec_random_split_loop_vs_equal_width_highway_paired_11_datasets/`: same split loop on both sides,
  Equal Width takes 0.92 of Vec. Random's time (124 of 124 cells). The loop alone gives Vec. Random 3 to 4 %.

## Status

Measurement code. Before any of it goes to `main`: pick one variant, drop the macros, add a fallback for weighted data
and more than 4 classes (one-counter update), and run `benchmarks/src/utils/model_identity_check.sh`.
