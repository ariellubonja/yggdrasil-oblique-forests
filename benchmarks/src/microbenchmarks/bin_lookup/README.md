# Bin lookup microbenchmark

Times the histogram bin lookup alone, with no histogram update: for each block of 512 values, write the bin index of every value
into a buffer (the first half of the split loop, `kHistogramBlockSize` in `training.cc`). Asked by Randal on 2026-11-16 and by SPAA reviewer D.

Not the harness and not a training run. The lookup streams come from emulated depth-6 trees on the real rows
(`lookup_stream_emulator.h`): SPO-RF with bootstrap and P = ceil(sqrt(F)), SPO-GBT with all rows and P = F (first 6 projections of
each node measured), sparse BINARY projections, 64 uniform random thresholds between the node's min and max.

## Arms (64 and 256 bins each)

| arm | what |
|---|---|
| `upper_bound` | `std::upper_bound`, one call per value (`HistogramBinner::ScalarIndex`) |
| `jump_free` | hand-written binary search meant to have no data-dependent branch. Not in the library. icx 2025.2 compiles it to jumps (2026-12-31 run) |
| `simd_avx2` (64), `simd_avx512` (256) | the two-pass lookup, one call per value (`Avx2UpperBoundIndex64`, `Avx512UpperBoundIndex256`) |
| `equal_width_scalar` | `EqualWidthThresholdIndex`, inlined, as in the library |
| `equal_width_hwy` | the paper's vectorized Equal Width (Highway, run-time dispatch), scalar tail |

64 bins use the stream's own thresholds. 256 bins draw 256 uniform thresholds in the same range. Equal Width uses the node's min and max.

## Kernels are copies

The library's kernels are static in `training.cc`, so they are copied here:
`EqualWidthThresholdIndex`, `Avx2UpperBoundIndex64`, `Avx512UpperBoundIndex256` from `origin/main` `2337bf09f` (bodies unchanged),
`equal_width_hwy.{cc,h}` from `vectorized_equal_width_highway.patch` (paths renamed only),
`lookup_stream_emulator.h` byte-identical to `common.h` of the 2026-12-23 branch-misprediction study.

Checked on every lookup, untimed, before the timed pass: `jump_free` and the SIMD arms return the index of `std::upper_bound`,
`equal_width_hwy` returns the index of `equal_width_scalar` (exit 5 otherwise). The Equal Width index is also compared with
`std::upper_bound` over its own thresholds and the mismatches are counted in the output.

## Measurement

Per histogram, each arm bins all the node's values, arm order rotated per histogram. Linux: cycles, instructions, branches and
branch misses from `perf_event_open` around the lookup loop only. Output `<prefix>.lookup.tsv`, per arm and depth.

```bash
bash benchmarks/src/microbenchmarks/bin_lookup/run_lookup_microbench.sh <out dir>
```

Runs HIGGS and SUSY, SPO-RF (2 trees) and SPO-GBT (trees 0, 5 and 20), the four processes side by side, one measuring thread each
(the same streams and flags as the 2026-12-23 study, so its `std::upper_bound` numbers are a cross-check).
