# Split search time with the lookup as its own part, and Scalar Random (2027-01-01)

Data of fig:split-search-setup-vs-kernel (YouTube-8M) and a HIGGS cross-check. Same build recipe as
`benchmarks/results/runtime/dynamic_histogram_breakeven/finder_microbench_m7i_equal_width_vs_vec_random_vs_exact_one_split_loop_build/`
plus `build_recipe/finder_hooks.patch`: one global switch forces `std::upper_bound`, one times the index pass of each 512-value block inside the real finder.
All 13 arms (Exact, Scalar / Vec. Random / Equal Width at 64 and 256 bins, and the lookup-only time of each) come from one binary on the same nodes.

- Boxes: ariel-ydf-3 YouTube-8M, ariel-ydf-2 HIGGS (m7i.metal-24xl), 1 thread, 13:50 to 14:28 UTC, about $5. Both stopped.
- Repeatability: YouTube-8M arms shared with the 2026-12-31 run differ by at most 3.5 % per bin, medians within 1 %.
- Lookup-only time has the empty timed region subtracted once per block. It includes loading the value and the NaN check.
- Setup = intercept of ns = a + b * n. Other = total - setup - lookup. Totals and lookup are measured.
- YouTube-8M, 10,000 rows, 64 bins (us): Exact 136.4. Scalar Random 219.4 (lookup 171.5). Vec. Random 67.7 (20.1). Equal Width 54.3 (7.5).
- Figure: `benchmarks/src/microbenchmarks/dynamic_threshold/make_paper_figure_equal_width_setup_vs_kernel.py`.
