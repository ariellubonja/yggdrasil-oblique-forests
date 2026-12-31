# SPO-RF threshold (tau) sweep at depth 16, 20 and 24

Randal, 14-Dec-2026: is the curve of speedup against tau more peaked at limited depth than at full depth?
Run 2026-12-30 14:05 to 2026-12-31 05:30 UTC, commit 67bee862b, 660 cells, 0 failed, one run per cell. 240 trees, 48 threads, m7i.metal-24xl.
Grid: tau = 1 (every node takes the histogram) and the 26 thresholds of the 2026-09-22 sweep, 64 bins (AVX2) and 256 bins (AVX-512),
plus one Exact cell per dataset and depth on the same box. HIGGS 11M, SUSY 5M (full files), Epsilon 400k, YouTube-8M 3.9M.
Settings pinned: exponent 0.5, max 1000, density 1.5, min_examples 1, BINARY.
Boxes: ariel-ydf-7 HIGGS, ariel-ydf-8 SUSY and Epsilon, ariel-ydf-5 YouTube-8M, switched to m7i.metal-24xl for the run and back afterwards.

- `curves_vs_exact.txt` (`curves.py`): speedup over Exact at tau = 1, at the best tau and at 10000.
- `loss_vs_best_tau_by_depth.txt` (`compare_depths.py`): time lost against the best tau, with the September full-depth sweep next to it.
  That sweep ran on another commit and box. No full-depth control was run (user decision).

Found: tau = 250 and 1000 stay within 1 % of the best tau at depths 16, 20 and 24. Worst cases: 0.9 % (200 and 300, which bracket 250) and 0.53 % (1000).
The low-tau side gets steeper with depth on every dataset. The tau = 10000 side gets steeper on HIGGS and SUSY, flatter on Epsilon, and barely moves on YouTube-8M.

Figure: `paper/vectorized_adaptive_spaa27/internal/breakeven_by_depth.pdf`, from
`benchmarks/src/microbenchmarks/dynamic_threshold/make_internal_figure_breakeven_by_depth.py <dynamic_histogram_breakeven dir> <out.pdf>`.
Drawn like fig:threshold-sensitivity and shown to its right, only with `\internaltrue` in main.tex (Overleaf 9f5cd77).
