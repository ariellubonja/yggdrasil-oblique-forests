# Instructions executed per bin lookup: scalar `std::upper_bound` vs the AVX2 two-level search

2026-12-18. Static count from the disassembly of the benchmark binary, for the figure example
(x = 11.7, 64 bins, probes T32, T16, T24, T28, T26, T27, result bin 26).

- Box: `ariel-ydf-2` (i-0d9b6dbc9812da990), m7i.metal-24xl, Xeon Platinum 8488C. Started for this, stopped after (about 6 min).
- Code: `origin/main` @ `779d30dd` (`gitsha`). Compiler: icpx 2025.2.1 (`compiler.txt`).
- Builds (`build.sh`, `build.log`, `binaries.md5`):
  - default: `bazel build -c opt //examples:train_oblique_forest` (AVX2 kernel for 64 bins)
  - scalar: same plus `--config=disable_std_upper_bound_vectorization`
- Lookup = from "attribute value in a register" to "bin index known and checked >= 0".

| | scalar | AVX2 |
|---|---|---|
| total | 69 | 29 |
| boundary compares | 6 | 2 |
| conditional branches | 16 | 5 |
| other | 47 | 22 |

## Scalar, 69 (`disasm_scalar_FindSplitHistogram.txt`, lookup inlined into the finder)

- 46ec9e-46eca2: histogram-type dispatch, 2 (cmp, jne)
- 46ed20-46ed38: empty check and setup, 6 (mov, cmp, je, mov, mov, jmp)
- loop 46ed40-46ed63, per probe:
  - x < T (go left), 7: shr, vmovss, vucomiss, ja, mov, test, jle
  - x >= T (go right), 11: shr, vmovss, vucomiss, ja, lea, not, add, jmp, mov, test, jle
  - 3 left + 3 right = 54
- 46ed70-46ed8d: pointer to index and index >= 0 check, 7 (sub, mov, je, shr, test, jle, dec)

## AVX2, 29 (`disasm_default_HistogramBinner_Index.txt` + call site in `disasm_default_FindSplitHistogram.txt`)

`HistogramBinner::Index` is not inlined in the default binary (3 call sites). The kernel is compiled to
AVX-512VL mask compares (`vcmpgeps ymm -> k`), and both loads are folded into the compares.

- call site, 4: lea (46edbb), call (46edc3), spill and reload of the weight around the call (46ed8f, 46edca)
- kernel dispatch in Index, 6: three cmpb + je pairs (equal-width, AVX-512 256-bin, AVX2 64-bin)
- kernel 48844f-48848d, 15: vbroadcastss, vcmpgeps, kortestb, jb, kmovd, movzbl, popcnt, shl, movzbl,
  vcmpgeps, kmovb, popcnt, add, movzbl, dec
- vzeroupper, ret: 2
- index >= 0 check at the call site, 2: test, js (46edc8, 46edd0)

Not measured here: executed-instruction counts from `perf stat`, and timing.
