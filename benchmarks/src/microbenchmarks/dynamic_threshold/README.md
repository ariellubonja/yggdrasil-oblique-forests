# Dynamic-threshold microbenchmark

Per-node split-finder cost (Exact VQSort vs vectorized random histogram, AVX2/64 and AVX-512/256 bins) by node size.
The costs predict the switch threshold tau and the shape of the e2e linesearch in `fig:threshold-sensitivity`
(SPAA paper, `app:threshold-sensitivity`). Design, pre-analysis and acceptance criteria:
`ariel_notes/results/2026-12-16_dynamic_histogram_microbench_design/DESIGN.md` (Fable xhigh, 2026-12-16, local notes, not tracked).

No core-library file is touched, so no model identity check applies.

**Primary measurement: the EvaluateProjection level (user decision, 2026-12-19).** The dynamic switch only changes which finder
`EvaluateProjection` dispatches to. Sampling and ApplyProjection do the same work for both finders on a given node, and the finder
always gets a dense projected-values array. They differ across tau only through tree shape, which `predict_e2e.py` models
separately (Model 1). The FindBestConditionOblique level stays a cross-check.

## Files

| file | what |
|---|---|
| `finder_microbench.cc` | EvaluateProjection level: times `EvaluateProjection` (the driver's dispatch call) per projection, after the real `SampleProjection` + `Evaluate`. FindBestConditionOblique level: times `FindBestConditionOblique` per node, threshold forced to 0 or INT_MAX. Node bank: nodes of a tree trained in-process on a materialized bootstrap bag (`--nodes=tree`), or bootstrap-like subsamples. `--threads` runs pinned replicas |
| `summarize_nodes.py` | `dump_forest_nodes --leaves` output into `node_hist_*` and `subtree_stats_*` |
| `predict_e2e.py` | `predict`: cost curves x node histograms into Model 0 (fixed shape) and Model 1 (+ shape term), checked against a sweep. `summarize`: C1 to C3. Reads plain or `.gz` CSVs |
| `run_finder_microbench.sh` | vectorized study: `build`, `s0` (e2e spot check), `s1` (microbench), `s2` (node dumps), `s3` (prediction), `s0chrono` (in-situ chrono), `all`, `rest` |
| `run_scalar_breakeven.sh` | scalar-binner arm: `data`, `build`, `micro`, `sweep` (38-point e2e ladder to tau = 1M), `anchor` (same-box vectorized points) |
| `plot_predicted_vs_measured_speedup.py` | speedup over Exact vs tau: measured e2e and the curve predicted from EvaluateProjection costs, break-evens and best-tau shifts |
| `make_paper_figure_predicted_vs_measured_speedup.py` | the same figure at print size for the paper (`fig:predicted-vs-measured-speedup`), `--bank 65536` or `fullrange` |
| `plot_evaluateprojection_vs_findbestconditionoblique.py` | cost per node and histogram / Exact ratio by node size, both levels side by side, or `--eval_only` with the scalar runs |
| `plot_breakeven_shift.py` | four views of how vectorization moves the break-even (crossover, cost per row, work share, break-even dots) |
| `check_big_node_extrapolation.py` | predicted finder saving with Exact costs measured above the vectorized bank limit (65,536 rows) instead of the flat per-row extrapolation |
| `run_fullrange_bank.sh` | vectorized arms with node banks up to the root: `build`, `gate` (synthetic control within 3 % of 2026-12-16 at 48 threads), `run`, `all` |
| `analyze_fullrange_bank.py` | those banks: cost per row by size, drift, predicted vs measured saving, contention test |

`--arms` also takes `ew64` and `ew256` (Equal Width, `HISTOGRAM_EQUAL_WIDTH`, EvaluateProjection level only, added 2026-12-31). Which Equal Width
kernel runs is a build choice of `training.cc`: the vectorized one exists only as patches (see the `build_recipe/` of
`finder_microbench_m7i_equal_width_vs_vec_random_vs_exact_one_split_loop_build`).

With `finder_hooks.patch` and `-DFINDER_HOOKS` (`build_recipe/` of `finder_microbench_m7i_lookup_inside_split_search_with_scalar_random_one_build`),
`--arms` also takes `scalar64`, `scalar256` (`std::upper_bound` in the same binary) and `<histogram arm>_lookup` (time inside the bin lookup only),
at `--threads=1`. Without the patch they fail. Added 2027-01-01 for `fig:split-search-setup-vs-kernel`.

Per-node CSVs (`finder_microbench_nodes_*.csv`) and the S2 node histograms are committed gzipped. The readers accept either form.
The node dumper target is `//benchmarks/src/cc18_gbt_feature_study:dump_forest_nodes`.

## Run (m7i.metal-24xl, the sweep machine)

Box rules from `CLAUDE.md`: "ariel" box, idle check, git checkout at `origin/main`, build on the box, apt timers masked,
SMT off, turbo on. The output dir defaults to the tracked
`benchmarks/results/runtime/dynamic_histogram_breakeven/finder_microbench_m7i_spaa_rf_profile/`.

```bash
bash benchmarks/src/microbenchmarks/dynamic_threshold/run_finder_microbench.sh all
```

`s0` is an e2e spot check of tau 100, 400 and 10000 at HEAD against the September sweeps. `s0chrono` runs three 48-thread
coarse chrono runs on HIGGS (Exact, Random 64, Random 256, SPAA RF profile) and a 1-thread Dynamic-64 tau 100 run with
`benchmarks/src/profiling/parallel_chrono.py`. Results and findings: `RESULTS.md` in the output dir.

## Checks done on the Mac (2026-12-16, timings do not count)

- Synthetic, CSV (banknote) and subsample modes. Routing self-check passes. Flag guards reject inapplicable flags.
- EvaluateProjection level and FindBestConditionOblique level parity agree within 10 % on the synthetic bank.
- `predict_e2e.py` fed the DESIGN 2.1 in-situ fits reproduces DESIGN 2.2: parity 179 and 620 rows, Model 0
  delta T within 0.03 s of the table.
- The paper figure (`make_threshold_microbench_figure.py`, DESIGN 6.5) is not written yet: it waits for final numbers.
