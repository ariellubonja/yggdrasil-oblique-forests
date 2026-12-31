# Bin lookup timed alone: std::upper_bound vs the two-pass SIMD lookup vs Equal Width (2026-12-31)

Asked by Randal on 2026-11-16 ("time the SIMD lookup alone against `std::upper_bound`, with Equal Width as the bound") and by SPAA reviewer D.
Microbenchmark, not the harness and not a training run: `benchmarks/src/microbenchmarks/bin_lookup/` (README there for arms and checks).

- Box: `ariel-ydf-3` (i-009c80a9da8f19251, m7i.metal-24xl, Xeon Platinum 8488C), SMT off, turbo on, apt timers masked. 17:00 to 17:07 UTC, about $1.
- Build: `origin/main` `a7d0daa7b`, bazel `-c opt -O3 -march=native`, icx 2025.2.1. `provenance.txt`.
- Streams: HIGGS (10.5M rows) and SUSY (4.5M rows), emulated depth-6 trees. SPO-RF 2 trees, SPO-GBT trees 0, 5 and 20 (first 6 projections per node).
  Four processes side by side, one measuring thread each, as the 2026-12-23 branch-misprediction study.
- Every arm's indices were checked against its reference on every lookup (untimed). No mismatch.

## ns per lookup (all depths, range over the four streams)

| arm | 64 bins | 256 bins |
|---|---|---|
| `std::upper_bound` | 15.6 to 18.3 | 23.9 to 27.4 |
| two-pass SIMD (AVX2 / AVX-512) | 1.81 to 2.19 | 1.78 to 2.19 |
| Equal Width, Highway kernel (the paper's) | 0.67 to 0.68 | 0.67 to 0.68 |
| Equal Width, scalar source | 0.46 to 0.49 | 0.46 to 0.50 |
| hand-written "jump-free" search | 15.3 to 18.6 | 23.2 to 27.9 |

- SIMD over `std::upper_bound`: 7.4 to 10.1x at 64 bins, 11.6 to 15.4x at 256 bins.
- SIMD is 2.6 to 3.3x Equal Width (Highway), which is 1.1 to 1.5 ns per value. The whole split search showed a per-value gap of 1.0 to 1.5 ns
  (`../dynamic_histogram_breakeven/finder_microbench_m7i_equal_width_vs_vec_random_vs_exact_one_split_loop_build/`), so the lookup accounts for it.
- Counters per lookup: `std::upper_bound` 79 to 80 instructions and 1.3 to 1.7 branch misses at 64 bins (97 to 98 and 2.3 to 2.8 at 256),
  SIMD 26 to 27 instructions and 0.003 to 0.047 branch misses.
- Cross-check: `std::upper_bound`, 64 bins, HIGGS SPO-RF is 15.6 ns here and 14.5 ns in the 2026-12-23 study (lookup plus count update, `-O2`, standalone icpx).
  Branch misses per lookup are 1.33 here against 1.03 there. Cause of that difference not traced.

## Caveats

- **The "jump-free" arm is not jump-free in this build.** It mispredicts 1.15 to 2.61 branches per lookup, as much as `std::upper_bound`:
  icx turned its source into jumps (inferred from the counters, the binary was not kept). Reviewer D's jump-free comparison is still open.
- **"Equal Width, scalar source" is not scalar code.** 4.0 instructions per lookup cannot be the scalar formula per value, so icx vectorized the
  inlined loop (inferred from the counters). It beats the Highway kernel here, which also loads and checks the row indices per vector.
- Equal Width against `std::upper_bound` over its own thresholds (the library's debug invariant): 1 mismatch in 4.4 billion lookups (SUSY SPO-GBT).
  Hypothesis, untested: the known value-equal-to-the-first-threshold case of `EqualWidthThresholdIndex` (2026-12-30).
- The call overhead of the SIMD and `std::upper_bound` arms is included (one call per value, as `HistogramBinner::SearchIndex`).
- `run_lookup_microbench.sh` did not set `kernel.perf_event_paranoid` in this run. It was set by hand before the first counter was opened.

## Files

`<stream>.lookup.tsv` per arm and depth, `<stream>.txt` the printed totals, `<stream>.log`, `UpperBound.disasm.txt` (the compare is a jump), `provenance.txt`.
Internal paper table `tab:internal-lookup-microbench`: `benchmarks/src/microbenchmarks/bin_lookup/make_internal_lookup_table.py`.
