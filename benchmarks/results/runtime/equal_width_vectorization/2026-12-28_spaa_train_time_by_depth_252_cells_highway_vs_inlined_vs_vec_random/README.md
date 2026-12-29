# Vectorized Equal Width (Highway) on all 252 SPO-RF cells of tab:train-time-by-depth, 2026-12-28

Same cells, flags, boxes and per-box queues as the inlined Equal Width rerun of the same day (`main` 9eceb6100,
`speedup_map_by_dataset/equal_width_rerun_2026-12-28/`). 21 datasets, 6 depths, 64 / 256 bins, 240 trees, 48 threads, seed 1, m7i.metal-24xl.

- Code: `0b540b48b` + revert of `5e42cd20` + `vectorized_equal_width_highway.patch` (this branch's code, plus the Highway kernel at any bin count:
  the branch itself falls back to scalar code unless bins = 64). Macros `BIN_HWY`, `BIN_BLK=512`, `BIN_BLK_STRUCT` (stock update). icx 2025.2.1.
- Checks: 252 of 252 OK, 0 flag differences, kernel (AVX3_SPR) used in 252 of 252 logs. Trees byte-identical to inlined Equal Width on 3 cells per bin
  count (trunk 150k x 4096 d16, Epsilon d16, Shifts d10). Calibration cell per box -6.1 % .. +0.8 % vs recorded.

| Geomean time ratio, 126 cells each | 64 bins | 256 bins |
|---|---|---|
| vs Vec. Random (September rows) | 0.910 (0.73 to 1.01, faster in 124) | 0.895 (0.77 to 1.01, faster in 124) |
| same, 8 real datasets / 13 trunks | 0.918 / 0.904 | 0.907 / 0.887 |
| vs inlined Equal Width (same day, same box) | 0.872 (0.68 to 0.96) | 0.882 (0.67 to 0.98) |

Limits: one timing per cell. This build also has the blocked two-pass loop, which alone made Vec. Random 3.5 to 6.5 % faster in the 2026-12-16
lookup-only test (4 cells, 64 bins). The Vec. Random rows here do not have it, so these ratios are not lookup-only. Not in the paper.

`comparison.csv`: paired times. `train_times_equal_width_highway.csv`: full rows with commands.
