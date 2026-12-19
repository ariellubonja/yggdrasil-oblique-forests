# Equal Width binning: lower bound, and whether the measured variants reach it (2026-12-12)

Question: what is the lower bound on the cost of Equal Width (EW) histogram binning in the SPO-RF histogram split finder,
per sample-projection (cycles) and end to end (train_s), and does the best exact variant measured on 2026-12-11
(`simdlean2p_v2`, 16-lane AVX-512) reach it?

Short answer: no. `simdlean2p_v2` sits 3 to 4 cycles per sample-projection above the bound (6 % of train_s on
trunk 1M x 512, 4 to 11 % over the four cells). A new exact variant (`blk512`) reaches the bound within run-to-run noise.

Box: ariel-spaa-ew-2 (i-0ae846d7446f802cc, m7i.metal-24xl, 48 cores, SMT off, turbo on), 2026-12-13 03:03 to 03:41 UTC
(22:03 to 22:41 EST), stopped after. Source: `~/yggdrasil-oblique-forests` at 025a72b3 + revert of 5e42cd20, icx,
`-O3 -march=native`. Cells, flags and sample counts are those of
`../2026-12-11_ew_vs_vec_binning_cycle_breakdown/` (sqrt(F) projections, density 1.5, 64 bins, seed 1).
Sample-projection = one (row, projection) visit of the Assign loop.

## Bound definitions

Scope: the `AssignSamplesToHistogram` loop of `FindSplitLabelClassificationFeatureNumericalHistogram` (the part EW
replaces). The MinMax pass that places the bins is reported separately below.

- **A, zero-cost lookup.** Whatever the binner, each sample needs one read of its projected value and label and one
  histogram counter increment. Measured with the bin index supplied for free (`F_blk_null_t1` in the microbenchmark).
- **B, exact 16-lane lookup at port capacity.** A adds the cheapest exact lookup found: closed form, then one-step
  correction against the 64 thresholds held in registers. Its 512-bit uops can only run on ports 0 and 5, so
  cycles >= (512-bit uops per sample) / 2.
- **C, end to end.** train_s of the best exact variant minus the end-to-end cost of its lookup. That cost is measured by
  running the lookup one or two extra times per block (`blk512_dupL1`, `blk512_dupL2`, models unchanged).
- Reference only: the inexact EW (no edge correction, `EW_VARIANT 3`), 16-lane (`blk512_nocorr`). Not a valid method.

## Results

Cycles per sample-projection, Assign loop.

| | cache-resident, microbenchmark | in situ, trunk 1M x 32, depth 6, 1 thread | in situ, trunk 1M x 512, depth 10, 48 threads |
|---|---|---|---|
| vec (Random, fused loop) | | 13.7 | 13.6 |
| stock-equivalent scalar EW (`inl_v2`) | 11.3 to 12.1 (emulated struct update) | 13.4 | 14.4 |
| `simdlean2p_v2` (best exact, 2026-12-11) | 4.6 | 4.5 | 7.7 |
| `blk512` (exact, new) | 2.0 | 2.3 | 4.1 |
| `blk512` without correction (inexact reference) | 1.4 | | |
| **bound B** (exact lookup at port capacity) | 1.9 | | |
| **bound A** (zero-cost lookup) | 1.2 to 1.3 | 1.5 to 1.6 (estimate) | 3.4 to 3.8 (estimate) |

- Bound A parts: value read at vector speed 0.16 (L1) to 0.32 (L2), one increment per sample 1.16 to 1.20. The update
  issues 6.5 uops per sample and the core renames 6 per cycle, so 1.08 is its floor in this form.
- Bound B: the exact lookup issues 1.42 512-bit uops per sample on ports 0 and 5 (0.84 and 0.96 uops per cycle
  measured), so at least 0.71 cycles. Measured 0.79 (0.88 with the label fused in).
- In situ the blocked variant has no separate lookup scope (a scope per 512 samples would cost about 0.5 cycles). The
  in-situ bound A is `blk512` minus the cache-resident lookup cost (0.68 to 0.74) at 1 thread, and minus 0.25 to 0.74 at
  48 threads (0.25 = the duplication slope below).

End to end, median train_s (240 trees, 48 threads), ratio to vec (`default:R`, the paper binary) in brackets.

| cell | vec | `simdlean2p_v2` | `blk512` (exact) | inexact reference | bound C (zero-cost lookup) | `blk512_mm` (exact, + 16-lane MinMax) |
|---|---|---|---|---|---|---|
| trunk 1M x 512, depth 10 | 22.78 | 21.62 (0.949) | 20.32 (0.892) | 20.19 (0.886) | 20.23 (0.888) | 19.14 (0.841) |
| trunk 1M x 32, depth 6 | 3.182 | 3.109 (0.977) | 2.763 (0.868) | 2.762 (0.868) | 2.75 (0.863) | 2.650 (0.835) |
| trunk 1M x 32, full depth | 12.44 | 11.43 (0.919) | 10.87 (0.874) | 10.78 (0.867) | 10.67 (0.858) | 10.00 (0.801) |
| GiveMeSomeCredit, depth 6 | 0.272 | 0.230 (0.848) | 0.221 (0.813) | 0.217 (0.799) | 0.220 (0.810) | 0.193 (0.713) |

- Bound C uses the mean cost of one extra lookup: 0.085 s (trunk512), 0.017 s (trunk32 d6), 0.195 s (full depth),
  0.001 s (GMSC). These are at or below the run-to-run spread of `blk512` (0.4 to 2.1 %), so read bound C as
  "`blk512` minus at most 1 to 2 %".
- `blk512_mm` comes from a second pass in the same boot. Its ratio uses that pass's own vec (22.77, 3.175, 12.49, 0.271)
  and its own `blk512` rerun (20.08, 2.773, 10.87, 0.221).
- `simdlean2p_v2` replicates 2026-12-11 (0.949, 0.989, 0.916, 0.852 then).

## Verdict

1. **Bound.** Assign cannot go below 1.2 cycles per sample-projection cache-resident (A), about 1.9 with an exact
   lookup (B). In situ that is about 1.5 at 1 thread and 3.4 to 3.8 at 48 threads on trunk512 depth 10, where the two
   largest levels are memory-bound. End to end on trunk512: about 20.2 s, 0.89 of vec.
2. **`simdlean2p_v2` does not reach it.** Assign 4.5 vs 1.5 (1 thread) and 7.7 vs 3.4 to 3.8 (48 threads): 3 to 4 cycles
   left, 6 to 9 % of NodeTrain. End to end 21.62 vs 20.23 s: 1.4 s, 6 % of vec train_s (3.8 to 11.4 % over the cells).
3. **`blk512` reaches it within noise.** At most 0.7 cycles above A, at most 1 to 2 % end to end, and it ties the inexact
   reference (0.892 vs 0.886, 0.868 vs 0.868). Models are byte-identical to stock EW on 3 cells.

What separated `simdlean2p_v2` from the bound (each measured in the microbenchmark, 1 thread, cache-resident):

| change | cycles per sample |
|---|---|
| value gather -> contiguous load (rows are 0..n-1 on the oblique path, checked per 16 rows) | lookup 2.66 -> 1.72 |
| two threshold gathers -> `vpermt2ps` on 4 + 4 registers | lookup 1.72 -> 0.79 |
| label fused into the slot, no `idx < 0` branch, one increment | update 1.92 -> 1.16 |
| 512-sample blocks instead of an n-sized index buffer (in situ, 48 threads) | Assign 6.05 -> 4.09 (trunk512), 9.20 -> 5.14 (trunk32 d6) |

The gather kernel is not port-bound (load ports at 41 % of capacity). Why it takes 2.7 cycles is not identified.

## What is left, and what it is worth

Inside Assign, after `blk512`:

- Edge correction: 0.79 vs 0.31 cycles for the uncorrected 16-lane closed form. Worth at most 0.5 cycles, 0.0 to 0.8 %
  end to end (`blk512` vs `blk512_nocorr`, GMSC 1.7 % with 2.6 % spread). A one-sided correction (one threshold lookup)
  would recover part of it. Hypothesis, untested. It needs a proof that the closed form never errs in one direction.
- Counter update: 1.16 cycles against a 1.08 rename-width floor. Nothing measurable left in this form. Four interleaved
  tables do not help consistently (1.07 vs 1.16 in L1, 1.28 vs 1.20 in L2, and 2.895 vs 2.763 s on trunk32 d6).
- Vectorized update (conflict detection + scatter): hypothesis, untested. Test: add a kernel to the microbenchmark.

Outside Assign, same finder, per sample-projection (trunk512 depth 10, 48 threads):

- **MinMax pass: 7.3 cycles, scalar, more than everything left in Assign.** A 16-lane version (`BIN_SIMD_MINMAX`,
  measured here) costs 1.6 to 2.0 (0.8 at 1 thread). Models byte-identical for Random and EW on 3 cells. End to end it is
  worth 4 to 10 points on top of `blk512` (last column above) and 6 to 12 % for vec itself (`inl_v2_mm:R` 0.939, 0.934,
  0.940, 0.880).
- EntropyTableSetup: 7.6 to 8.0 cycles, up to 10.8 on trunk32 depth 6 (`BuildCountLogCountTable` builds an n-entry
  table per projection). Not touched here. Saving untested.
- ProjEval grows when Assign shrinks at 48 threads: 29.3 -> 32.9 (trunk512) and 13.0 -> 14.5 (trunk32 d6) from `inl_v2`
  to `blk512`, 35.2 with MinMax. No change at 1 thread (9.0 vs 8.8). So a quarter to a third of the Assign saving does
  not reach NodeTrain at 48 threads (trunk512: Assign -10.3, NodeTrain -6.6). Cause: hypothesis, untested (DRAM bandwidth shared by the 48 threads). Test: the same
  arms at 12 and 24 threads, or `perf stat` memory-bandwidth counters.
- Small nodes: on trunk32 full depth a call sees 287 samples on average and `blk512` Assign is 7.3 cycles. The
  per-projection fixed cost (zero and merge 65 bins, load 8 registers, scalar tail) is not separated here.

## Exactness

- `x86/model_nodes_md5.txt`, `x86/model_nodes_md5_mm.txt`: every exact arm (`blk512`, `blk0`, `blk512_t4`, the dup arms,
  `blk512_mm`, `inl_v2_mm`) equals the paper binary on trunk32 depth 8, GMSC depth 10 and trunk512 depth 10 (48 trees).
  `default:EW` is stock EW, `default:R` is vec. `blk512_nocorr` equals `inl_v3` (inexact family).
- `x86/micro/blk_selftest.txt`, `minmax_selftest.txt`: the new kernels against scalar references, contiguous and
  scattered rows, 0 mismatches.
- `x86/micro/exactness.txt` (adversarial values at every threshold +- 3 ulp, 10 ranges):
  - Every table-corrected kernel (scalar v2, `simdlean2p_v2`'s kernel, the new one) equals `std::upper_bound` on the
    threshold table except at x = first threshold, where the closed form can round below 0 and return -1 before any
    correction. Stock has the same early return but another estimate (division by width), so stock and v2 can differ at
    that one value (seen on the Mac: range [-3e6, 5e6], stock 0, v2 -1).
  - Stock's `EqualWidthThresholdIndex`, compiled by icx in the microbenchmark, gives two different answers at 52 of the
    200,464 test values of range [-4.7, 5.1] depending on the loop it is inlined into (48 and 13 in two other ranges).
    454 of the test values sit within 3 ulp of a threshold. clang on the Mac gives 0. Cause not identified.
  - So "byte-identical to stock EW" is a property of the checked cells, not a guarantee.

## Files

- `results_summary.txt` (`summarize.py`): every table. `chrono_cycles.csv` (`analyze_chrono_v2.py`): in-situ scopes.
- `ew_kernel_microbench.cc`: standalone kernels (L = lookup pass, U = update pass, F = whole Assign), exactness check,
  `--only` mode for `perf stat`. Results `x86/micro/micro_t1.csv`, `micro_t48.csv`, `ports_*.txt`.
- `bin_loop_variants_v2_measurement_only.patch` (2026-12-11 patch + `BIN_BLK`, `BIN_BLK_TABLES`, `BIN_BLK_NOCORR`,
  `BIN_BLK_NULL`, `BIN_DUP_LOOKUP`, `BIN_DUP_UPDATE`), `bin_loop_variants_v3_measurement_only.patch` (+ `BIN_SIMD_MINMAX`).
  Measurement only, never commit. `blk_selftest.cc`, `minmax_selftest.cc`: the same code against scalar references.
- Box scripts: `x86_all.sh` -> `x86_microbench.sh`, `x86_build_variants_v2.sh`, `x86_run_tests_v2.sh`. Second pass:
  `x86_all_v3_minmax.sh` -> `x86_build_variants_v3_minmax.sh`, `x86_run_tests_v3_minmax.sh`.
- `x86/`: mirror of `~/ew_lb` (logs, `timing.csv`, `timing_mm.csv`, chrono logs, md5s). Binaries were not copied back
  (14 files, 8 MB each). Rebuild with the build scripts. `ec2_log.txt`: start and stop.

## Arms

- `blk512`: per 512 samples, 16-lane exact slots (`(bin << 2) + label`) into an L1 buffer, then one `uint32` increment
  per sample. `blk0`: the same with one block per node. `blk512_t4`: 4 interleaved tables.
- `blk512_dupL1`, `_dupL2`: 1 or 2 extra lookups of each block into a scratch buffer. `blk512_dupU1`: 1 extra update
  into a scratch table. Timing only, models unchanged.
- `f_blk0_null`: extra timing-only pass that reads values and labels and writes the slot buffer (scope
  `SortInitBuckets`). `f_*`: fine-EP chrono builds.
- `*_mm`: 16-lane `MinMaxNumericalAttribute`.

## Caveats

- 3 reps per cell (5 on GMSC), single seed. GMSC runs take 0.2 s and spread up to 14 %.
- The duplicated lookup runs on L1-resident data. On memory-bound levels the first lookup hides under the memory wait
  (48 threads, 1M samples: exact 3.79, zero-cost 4.02, inexact 4.14 cycles, all equal within noise), so bound C is a lower
  bound on the zero-lookup time.
- The microbenchmark's update uses a synthetic bin stream (same-bin-as-previous rate 0.40, as counted on the trunk
  cells). At rate 0.03 bound A moves by at most 0.23 cycles (1.17 in L1, 1.56 in L2).
- `lean_v2:EW` is again slow on trunk512 (1.076). Not investigated (see the 2026-12-11 README).

## Design decisions

- Bound A measured with a supplied index stream, not derived from uop counts. The uop count is only the cross-check.
- End-to-end bound by duplicating the lookup, not by a null lookup. A null lookup changes the trees.
- Exact = correction against the stored threshold table (as `EW_VARIANT 2`), not stock's division. Identity to stock is
  checked by model md5 on 3 cells.
- 64 thresholds in 8 registers, not gathers. Other bin counts fall back to the scalar path.
- Contiguous rows are detected per 16 rows with a compare, not assumed. Scattered rows take a gather.
- One idea per binary (`blk512` vs `blk512_mm`, `blk0` vs `blk512`, `_t4`, `_nocorr`).
- Same compiler, flags, cells and seeds as 2026-12-11. vec and `simdlean2p_v2` rerun in the same boot.
- MinMax compared by value in the self-test (+0 equals -0). The sign of a zero bound does not reach the thresholds.

## Repeats: vec + 16-lane MinMax vs blk512 + 16-lane MinMax (2026-12-13, main session)

ew-2, 05:31 to ~05:50 UTC. Script `x86_repeats_mm.sh`, outputs `x86/rep_chrono/`, `x86/rep_chrono_cycles.csv`, `x86/rep_timing.csv`.
trunk 1M x 512, depth 10, 64 bins, 48 threads, arms interleaved. Chrono 5 reps at 48 trees, 3 at 240. Plain timing 10 reps at 240.

- NodeTrain 7 % vs train_s 10 % gap: an artifact of converting to cycles. blk512_mm runs at a 3 % higher measured clock
  (2.97 vs 2.88 GHz). In seconds, NodeTrain blk/vec = 0.89 to 0.91 and train_s = 0.89 to 0.90 in every rep, both tree counts.
- MinMax (same code in both arms) is 18 to 26 % slower in the blk arm at 48 threads, spread under 1 %, so not noise.
  ProjEval is 11 to 13 % slower. At 1 thread neither differs (MinMax 0.78 vs 0.79, ProjEval 8.8 vs 9.2 cycles, phase 2
  chrono). Consistent with shared-memory-bandwidth contention when Assign shrinks. Not tested with bandwidth counters.
- Plain timing medians: default:R 23.31, inl_v2_mm:R 21.63 (0.928), blk512_mm:EW 19.37 (0.831). blk512_mm/vec_mm = 0.898
  median. blk512_mm is bimodal: 7 reps at 19.2 to 19.4 s, 3 at 20.2 to 20.3 s (std 0.43 vs 0.11). Cause not identified.

## Why ProjEval grows under blk512: thread sweep + DRAM traffic (2026-12-16, main session)

ew-2 (1 socket, 48 cores, 8 channels DDR5 at 4400 MT/s), 12:35 to 12:40 UTC. Script `x86_projeval_thread_sweep.sh`, analysis
`analyze_projeval_thread_sweep.py`, outputs `x86/sweep/`, `x86/sweep_summary.csv`. trunk 1M x 512, depth 10, 64 bins,
trees = threads, 3 reps, arms `f_inl_v2:R` (vec Random) and `f_blk512:EW`, scalar MinMax. DRAM traffic = uncore IMC
CAS counts, system-wide, over the training window.

| threads | ProjEval ns, vec | ProjEval ns, blk512 | blk/vec | DRAM read GB/s, vec | blk512 | read bytes per sample, vec | blk512 |
|---|---|---|---|---|---|---|---|
| 6 | 6.79 | 6.59 | 0.97 | 23.5 | 27.7 | 65.4 | 62.4 |
| 12 | 7.00 | 6.94 | 0.99 | 47.1 | 55.9 | 67.3 | 65.2 |
| 24 | 7.58 | 7.75 | 1.02 | 91.9 | 107.0 | 69.9 | 68.4 |
| 48 | 10.03 | 10.99 | 1.10 | 145.0 | 162.4 | 72.5 | 71.5 |

- blk512 reads the same DRAM bytes per sample as vec (within 5 %) in 12 to 19 % less time, so its DRAM read rate is higher.
- ProjEval per sample rises with total DRAM read rate along one curve for both arms (6.6 ns at 28 GB/s to 11.0 ns at
  162 GB/s). The blk/vec ProjEval gap is absent at 6 and 12 threads and appears at 24 and 48.
- So the growth is contention that scales with system DRAM traffic, not something in the blk512 code path. 162 GB/s is
  58 % of the 282 GB/s theoretical peak (8 x DDR5-4400), so "bandwidth saturated" is not shown. Which resource queues
  (memory controller, L3, mesh) is not identified.

## Lookup-only comparison: same loop and stock update for vec Random and EW (2026-12-16, main session)

ew-2, 12:48 to 13:10 UTC. `make_v4_lookup_only_patch.py` adds `BIN_BLK_STRUCT` on top of the v3 patch
(`bin_loop_variants_v4_lookup_only_measurement_only.patch`, never commit). Script `x86_all_v4_lookup_only.sh`. Outputs
`x86/v4_timing.csv`, `x86/v4_chrono/`, `x86/v4_chrono_ns.csv`, `x86/model_nodes_md5_v4.txt`.

`blk512s`: 512-sample blocks, two passes, STOCK struct update (3 read-modify-writes) for both split types. Pass 1 is the only
difference: Random = AVX2 search per sample, EW = 16-lane exact kernel (its 16-wide value load and NaN replace ride with it).
Models byte-identical to the paper binary for Random and for EW on 3 cells (trunk32 d8, GMSC d10, trunk512 d10).

Median train_s, 240 trees, 48 threads, 5 interleaved reps, ratio to the paper vec (`default:R`) in brackets:

| cell | default:R | inl_v2:EW (stock loop, scalar exact EW lookup) | blk512s:R | blk512s:EW | blk512s EW / R | blk512:EW (all changes) |
|---|---|---|---|---|---|---|
| trunk 1M x 512, d10 | 22.50 | 22.43 (0.997) | 21.72 (0.965) | 20.79 (0.924) | 0.957 | 20.10 (0.893) |
| trunk 1M x 32, d6 | 3.116 | 3.092 (0.992) | 2.987 (0.959) | 2.844 (0.913) | 0.952 | 2.730 (0.876) |
| trunk 1M x 32, full depth | 12.14 | 11.73 (0.967) | 11.71 (0.965) | 10.67 (0.879) | 0.911 | 10.58 (0.872) |
| GiveMeSomeCredit, d6 | 0.267 | 0.257 (0.964) | 0.249 (0.935) | 0.224 (0.839) | 0.898 | 0.219 (0.821) |

Assign, ns per sample-projection, trunk512 d10, 48 trees, 3 reps: vec stock loop 4.53, vec blocked 3.77, EW blocked 2.30,
blk512 1.35. Whole-node two-pass (`f_blk0s`): lookup pass 2.20 (Random) vs 0.82 (EW), update pass 1.80 vs 1.81.

- Method difference with everything else equal: EW is 4 to 10 % faster end to end (blk512s EW / R).
- The blocked two-pass loop alone speeds vec Random up by 3.5 to 6.5 %, no change of method.
- Of the 3.18 ns Assign gap between paper vec and blk512, 1.47 ns is the lookup, 0.76 ns the loop structure and 0.95 ns
  the update. The last two are open to vec Random.

## 16-lane kernel with upstream arithmetic (no reciprocal, no stored-threshold check) (2026-12-16, main session)

ew-2, 14:19 to 14:50 UTC. `make_v5_upstream_math_patch.py` adds `BIN_UPMATH` on top of the v4 patch
(`bin_loop_variants_v5_upstream_math_measurement_only.patch`, never commit). Script `x86_all_v5_upstream_math.sh`. Outputs
`x86/v5_timing.csv`, `x86/model_nodes_md5_v5.txt`, `x86/v5_kernel_asm_counts.txt`, `x86/logs/kernel_*.asm`.

Kernel = `EqualWidthThresholdIndex` formulas 16-wide: `(x - min) / width - 0.5`, edges `min + range * (j + 0.5 or 1.5) / N`.
Built without `-DEW_VARIANT`, so the scalar tail is the stock function. `up*` = compiler default fp, `upstrict*` =
`#pragma clang fp reassociate(off) reciprocal(off) contract(off)` in the kernel.
Kernel asm: `up512s` 0 vdivps in the loop (2 vdivss hoisted, vmulps, 3 FMAs). `upstrict512s` 3 vdivps, 0 FMA.
Models: all 6 binaries byte-identical to upstream EW (`default:EW`) on trunk32 d8, GMSC d10, trunk512 d10.

Median train_s / vec Random (`default:R`), 240 trees, 48 threads, 64 bins. Reps: 3 (trunk512, trunk32 full), 5 (others).

| loop shape | arithmetic | trunk512 d10 | trunk32 d6 | trunk32 full | GMSC d6 |
|---|---|---|---|---|---|
| upstream EW, paper build | upstream | 1.486 | 1.550 | 1.441 | 1.571 |
| inline only (scalar build) | upstream | 1.044 | 1.054 | 1.002 | 1.014 |
| two passes, stock update | changed (`simd2p_v2`, gathers) | 0.990 | 1.020 | 0.915 | 0.872 |
| two passes, stock update | upstream (`up0s`) | 0.976 | 1.011 | 0.889 | 0.848 |
| two passes, stock update | upstream strict (`upstrict0s`) | 0.979 | 1.016 | 0.897 | 0.867 |
| 512 blocks, stock update | changed (`blk512s`, registers) | 0.930 | 0.924 | 0.881 | 0.851 |
| 512 blocks, stock update | upstream (`up512s`) | 0.931 | 0.924 | 0.884 | 0.841 |
| 512 blocks, stock update | upstream strict (`upstrict512s`) | 0.941 | 0.931 | 0.897 | 0.858 |
| 512 blocks, one-counter update | changed (`blk512`) | 0.904 | 0.891 | 0.881 | 0.826 |
| 512 blocks, one-counter update | upstream (`up512`) | 0.904 | 0.891 | 0.880 | 0.826 |
| 512 blocks, one-counter update | upstream strict (`upstrict512`) | 0.905 | 0.895 | 0.889 | 0.823 |

- The upstream arithmetic, 16-wide, is as fast as the reciprocal + stored-threshold version in every loop shape
  (within 1 %). Real divisions (strict) cost at most 1.6 %.
- So changes 1 and 2 are not needed for speed once the lookup is 16-wide. They only matter for the scalar loop.

## EW lookup written with Highway, dynamic dispatch (2026-12-18, main session)

Box: ariel-spaa-ew-5 (i-0b53a3ee4d4da013a, m7i.metal-24xl, 48 cores, SMT off, turbo on), 19:09 to 20:02 UTC, stopped after.
ew-2 was running another session's timing sweep, so nothing ran there. Same source as ew-2 (025a72b3 + revert of 5e42cd20, icx).
GiveMeSomeCredit train.csv copied from the local repo (md5 01846b58...). ew-5's bazel-bin is left at the x86-64 baseline build.

Files: `histogram_ew_hwy.{h,cc}` (kernel: upstream `EqualWidthThresholdIndex` arithmetic, `hn::ScalableTag<float>`,
`foreach_target.h` + `HWY_DYNAMIC_DISPATCH`), `make_v6_highway_patch.py` (`BIN_HWY`, on top of the v5 patch),
`bin_loop_variants_v6_highway_measurement_only.patch` (never commit), `histogram_ew_hwy_selftest.cc`,
`x86_all_v6_highway.sh`, `x86_v6b_nonnative_dispatch_and_selftest.sh`. Outputs under `x86_ew5/`.
Highway 1.3.0. Comparison binaries (`blk512*`, `up*512*`) were rebuilt on ew-5 from the same patched source.

Median train_s / vec Random (`default:R`), 240 trees, 48 threads, 64 bins. Reps: 3 (trunk512, trunk32 full), 5 (others).

| update | kernel | trunk512 d10 | trunk32 d6 | trunk32 full | GMSC d6 |
|---|---|---|---|---|---|
| | upstream EW, paper build | 1.447 | 1.478 | 1.379 | 1.522 |
| stock | intrinsics, changed arithmetic (`blk512s`) | 0.913 | 0.905 | 0.882 | 0.840 |
| stock | intrinsics, upstream arithmetic (`up512s`) | 0.915 | 0.904 | 0.888 | 0.841 |
| stock | intrinsics, upstream arithmetic strict (`upstrict512s`) | 0.924 | 0.913 | 0.898 | 0.851 |
| stock | Highway (`hwy512s`) | 0.923 | 0.916 | 0.905 | 0.863 |
| stock | Highway, strict fp flags (`hwystrict512s`) | 0.927 | 0.916 | 0.904 | 0.855 |
| one-counter | intrinsics, changed arithmetic (`blk512`) | 0.882 | 0.868 | 0.875 | 0.796 |
| one-counter | intrinsics, upstream arithmetic strict (`upstrict512`) | 0.882 | 0.872 | 0.892 | 0.811 |
| one-counter | Highway (`hwy512`) | 0.890 | 0.874 | 0.889 | 0.826 |
| one-counter | Highway, strict fp flags (`hwystrict512`) | 0.889 | 0.874 | 0.889 | 0.815 |

- Highway is within about 1 % of the hand-written AVX-512 kernels (up to 2.7 % on GMSC, whose spread is 1 to 6 %).
- Models: all 4 Highway binaries byte-identical to upstream EW on trunk32 d8, GMSC d10, trunk512 d10. Dispatched target
  `AVX3_SPR` in every run (15 of 15 logs).
- Kernel asm (`x86_ew5/logs/kernel_hwy*`): 3 vdivps, 0 FMA in both the default and the strict build. icx's fast fp mode
  does not rewrite the Highway kernel (it did rewrite the operator-syntax intrinsics kernel `up512s`: 0 vdivps, 3 FMAs).

Self-test (`histogram_ew_hwy_selftest.cc`, 4.8 M values, 1/3 within 3 ulp of a threshold, 9 ranges, 64 / 256 / 7 bins,
contiguous and scattered rows, NaNs), scalar reference = copy of `EqualWidthThresholdIndex`:
- Mac, NEON, clang, `-ffp-contract=off`: 0 mismatches.
- icx, AVX3_SPR, reference strict: 0 mismatches with the kernel in either fp mode.
- icx, AVX3_SPR, reference in icx default (fast) mode: 94,762 mismatches with the kernel in either mode (64 bins 368 of
  1.6 M, 256 bins 111, 7 bins 46,902). The scalar reference is the side that changes: 2 vdivss + 5 FMAs instead of 6
  vdivss + 0 FMA. Which of the two matches the stored thresholds of a real run was not tested.

Build below the machine ISA (`--copt=-march=x86-64`, overriding `.bazelrc`'s `build:linux --copt=-march=native`):
- The "plain" builds of the first job (`nn_*`) were still native because of that `.bazelrc` line. Ignore them.
- `BIN_FORCE_INLINE` (measurement macro) cannot build there: it forces the AVX2 / AVX-512 Random kernels inline into
  code without those ISAs. `nx_*` are built without it.
- `nx_hwy512s` holds kernels for SSE2, SSSE3, SSE4, AVX2, AVX3, AVX3_DL, AVX3_ZEN4, AVX3_SPR, AVX10_2 and dispatches
  `AVX3_SPR` at run time. Models byte-identical to `nx_default` EW on 3 cells.
- trunk512 d10, 3 reps: `nx_default:R` 27.09 s, `nx_default:EW` 31.37 s, `nx_hwy512s:EW` 23.80 s (0.879 of nx vec Random).
  Native in the same run: `default:R` 22.81, `hwy512s:EW` 21.25 (0.932).
