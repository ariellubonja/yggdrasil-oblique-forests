# Inlined Equal Width histogram lookup vs main (2026-12-18)

Change: `HistogramBinner::Index` is forced inline for the equal-width path (`EqualWidthThresholdIndex` too). The other
("random") thresholds move to `SearchIndex()`, kept out of line as `Index()` was. Patch: `inline_equal_width_index_main.patch`.

A = `origin/main` 779d30dd. B = A + the patch. Both built on the box with icx 2025.2.1, `-c opt -O3 -march=native`.
Box: ariel-spaa-ew-5 (i-0b53a3ee4d4da013a, m7i.metal-24xl, Xeon 8488C, 48 cores, SMT off, turbo on), 2026-12-19 00:02 to 00:26 UTC.
SPO-RF, sqrt(F) projections (exponent 0.5, max 1000, density 1.5), 48 threads, seed 1, arms interleaved. Script `run_ab.sh`.

## Models

Byte-identical node files, A vs B, on 18 of 18 cells (`model_md5.txt`): RF on trunk 1M x 32 d8, GiveMeSomeCredit d10,
trunk 1M x 512 d10 (EW 64, EW 256, Random 64, Dynamic Random 64) and GBT on trunk 1M x 32 d6, GiveMeSomeCredit d6
(EW 64, EW 256, Random 64). `benchmarks/src/utils/model_identity_check.sh HEAD` on the Mac: PASS, 8 arms.

## Train time (median s, `timing.csv`; reps: 3 for trunk512, trunk32 full and the wide trunk, 5 for the others)

| cell | split | A | B | A / B |
|---|---|---|---|---|
| trunk 1M x 512, d10 | Equal Width 64 | 33.25 | 24.72 | 1.35 |
| trunk 1M x 512, d10 | Equal Width 256 | 33.79 | 25.09 | 1.35 |
| trunk 1M x 512, d10 | Random 64 | 23.00 | 22.92 | 1.00 |
| trunk 1M x 512, d10 | Dynamic Random 64 | 23.00 | 22.92 | 1.00 |
| trunk 1M x 32, d6 | Equal Width 64 / 256 | 4.72 / 4.85 | 3.48 / 3.51 | 1.36 / 1.38 |
| trunk 1M x 32, d6 | Random 64 / Dynamic 64 | 3.22 / 3.21 | 3.17 / 3.19 | 1.02 / 1.01 |
| trunk 1M x 32, full depth | Equal Width 64 / 256 | 17.22 / 21.91 | 12.98 / 17.58 | 1.33 / 1.25 |
| trunk 1M x 32, full depth | Random 64 / Dynamic 64 | 12.59 / 10.67 | 12.44 / 10.65 | 1.01 / 1.00 |
| GiveMeSomeCredit, d6 | Equal Width 64 / 256 | 0.416 / 0.432 | 0.294 / 0.309 | 1.41 / 1.40 |
| GiveMeSomeCredit, d6 | Random 64 / Dynamic 64 | 0.275 / 0.274 | 0.273 / 0.272 | 1.01 / 1.01 |
| trunk 15k x 400k, full depth, 24 trees | Equal Width 64 / 256 | 6.74 / 9.61 | 5.27 / 7.91 | 1.28 / 1.22 |
| trunk 15k x 400k, full depth, 24 trees | Random 64 / Dynamic 64 | 5.14 / 4.10 | 5.08 / 4.06 | 1.01 / 1.01 |

Equal Width: 1.22x to 1.41x faster. Random and Dynamic Random: within 1.6 %, inside the run-to-run spread (1 to 3.5 %).

## Why `SearchIndex()` is `ABSL_ATTRIBUTE_NOINLINE`

`first_attempt_random_lookup_also_inlined/`: the same change without it. icx then inlined the random lookup as well:
Random and Dynamic Random were 1 to 3 % faster on the tall cells and 2.3 % and 4.1 % slower on the 15k x 400k trunk.
Models were identical there too. With `NOINLINE` the random path is a call, as on main, and its timings do not move.
