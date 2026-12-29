# Vec. Random with the split loop vs vectorized Equal Width, paired, 2026-12-29

Question: is vectorized Equal Width still faster when Vec. Random has the same split (blocked bin-then-update) loop?

- Per cell, back to back on one box, order rotated: Vec. Random split loop, Equal Width (same binary, `BIN_HWY,BIN_BLK=512,BIN_BLK_STRUCT`) and,
  on 5 datasets, stock Vec. Random (`0b540b48b` + revert of `5e42cd20`). Paper flags, 240 trees, 48 threads, seed 1, one timing per run.
- 11 datasets, 124 cells: Epsilon, SUSY, GiveMeSomeCredit, HIGGS (depths 6 and 10 only) on `ariel-ydf-3`, 7 trunks on `ariel-spaa-ew-2` / `ew-7`.
  The 10 largest or longest datasets are not covered. m7i.metal-24xl. 308 of 308 runs OK, about $20.
- Split-loop Vec. Random trains byte-identical trees to stock (trunk 150k x 4096 d16 and Epsilon d16, 64 and 256 bins).

| Geomean time ratio (95 % interval) | 64 bins | 256 bins | all |
|---|---|---|---|
| Equal Width / Vec. Random, both split loop (124 cells) | 0.927 +- 0.007 | 0.912 +- 0.008 | 0.919 +- 0.006, below 1 in 124 |
| Vec. Random split / stock (60 cells) | 0.971 +- 0.007 | 0.960 +- 0.011 | 0.965 +- 0.006, range 0.89 to 1.01 |
| Equal Width / stock Vec. Random (60 cells) | 0.888 +- 0.013 | 0.864 +- 0.011 | 0.876 +- 0.009 |

The Equal Width kernel also vectorizes the value load and NaN handling, so row 1 is the whole lookup step, not only the bin formula.
