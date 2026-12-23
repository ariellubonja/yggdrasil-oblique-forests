# Dynamic-threshold microbenchmark: results (2026-12-16)

Box: `ariel-ydf-2` (i-0d9b6dbc9812da990), m7i.metal-24xl (Xeon 8488C), 48 cores, SMT off, turbo on, the September sweep
machine type. Code: `origin/main` c060dfc3 plus the uncommitted `benchmarks/src/microbenchmarks/dynamic_threshold/`,
`benchmarks/src/cc18_gbt_feature_study/BUILD` and the `benchmarks/src/{utils/utils.py,profiling/parallel_chrono.py}` flag fixes.
Built on the box with the sweep's `bazel_build` flags (icx checked). SPAA RF profile (P = ceil(sqrt(F)), density 1.5, BINARY).
13:10 to 18:20 UTC, about $25 on demand. Design: `ariel_notes/results/2026-12-16_dynamic_histogram_microbench_design/DESIGN.md`.

Per-node CSVs and `nodes/` are gzipped (`predict_e2e.py` reads both forms).
Level names (renamed 2026-12-19): EvaluateProjection = finder call per projection, FindBestConditionOblique = whole oblique
split search per node. CSVs here predate the rename and say `A` / `B` in their `level` column.
The EvaluateProjection level is the primary measurement (user decision, 2026-12-19, rationale in the dynamic_threshold README).

## S0: HEAD vs the September sweeps (HIGGS, 240 trees, 48 threads, training block s)

| tau | 64 bins HEAD / Sept | 256 bins HEAD / Sept |
|---|---|---|
| 100 | 296.5 / 297.5 (-0.4 %) | 322.7 / 317.1 (+1.8 %) |
| 400 | 292.0 / 292.3 (-0.1 %) | 302.3 / 298.0 (+1.4 %) |
| 10000 | 306.5 / 306.2 (+0.1 %) | 306.9 / 303.9 (+1.0 %) |

256 bins is 1-2 % slower at HEAD at every tau, above DESIGN's 1 % flag (R9). The shape is close: tau 100 minus tau 400 is 20.4 s
(Sept 19.1). Single runs. Validation below uses the September curves.

## S1: break-even node size (EvaluateProjection level, real ApplyProjection before each call, alternate arm order)

| dataset (P) | 64 bins T=1 | 64 bins T=48 | 256 bins T=1 | 256 bins T=48 |
|---|---|---|---|---|
| HIGGS (6) | 222 | 237 | 736 | 799 |
| SUSY (5) | 248 | 225 | 783 | 775 |
| Epsilon (45) | 208 | 232 | 731 | 738 |
| YouTube-8M (34) | 208 | 233 | 679 | 771 |

Bootstrap 95 % intervals are within +-2 % (`validation_summary.csv`). FindBestConditionOblique level (whole driver) at T=48: HIGGS 228 / 785,
SUSY 223 / 723. HIGGS controls at T=48: blocked arm order 232 / 769, bank from a 256-bin tau-1000 tree 243 / 798, subsample
nodes 243 / 846, synthetic 2M x 32 234 / 752, `exact_std_sort` 58 / 168, scalar binner: no crossing up to 262k rows.
One outlier: blocked order, 256 bins, T=1 gives 1058 (T=48 gives 769). Not investigated.

## S3: prediction vs e2e (Model 1 = finder costs x node histograms + tree-shape term, T=48)

| | C1 location (argmin in e2e 1 % plateau and band) | C2 tau256/tau64 in [1.5, 4] | C3 flanks within 1.5x, RMS <= 1 pp |
|---|---|---|---|
| 64 bins | 4/4 | 4/4 (2.7-4.0) | 2/4 |
| 256 bins | 4/4 | | 4/4 |

Predicted argmin 200-300 (64) and 800-900 (256) vs e2e 300-500 and 800-1200. RMS of the relative-time curve 0.24-0.57 pp.
C3 misses: HIGGS and SUSY 64 bins underpredict the tau = 100 loss by about half (1.0 vs 1.8 %, 0.9 vs 1.7 %): DESIGN 2.4's
unexplained left flank (H2 finder switching, H4 e2e noise, both untested). At T=1, C1 and C2 pass 4/4, C3 is 0/4 (64) and 4/4 (256).
The first S3 pass (`logs/validation_summary_v1_affine_g.csv`) used an affine fit of the non-finder node cost g(n) over all sizes.
Its intercept was nonsense (-20 us on HIGGS), so g(n) is now interpolated and fit per size class.

## Bridge check B2 (48-thread in-situ coarse chrono, HIGGS, 48 trees): fails

In situ (`ariel_notes/.../bridge_b2/fit_48t_insitu.py`): exact 68 ns + 16.3 ns/row, hist64 1116 + 10.5, hist256 3538 + 10.9,
parity 182 / 641. Microbench over the same size range: exact -354 + 15.8, hist64 1206 + 9.2, hist256 4387 + 9.3, parity 238 / 737.
The microbench measures histograms as 12-14 % cheaper per row and 8-24 % costlier per call. Cause untested (the in-situ depth
aggregates fit with up to 24 % error). The microbench, not the chrono fit, is the one that predicts the e2e optimum.

## Incidents

- First `all` launch: bash array-prefix bug in `build()`. Fixed, relaunched 2 min later.
- s2: box python has no numpy (summarize_nodes.py). Fixed with `PY`. The box sat idle for an hour and the CPU alarm stopped it
  at 17:21 UTC. Restarted, s2 resumed with the saved models.
- s0chrono: `parallel_chrono.py` passed `--shrinkage` and `--histogram_num_bins` where the harness refuses them. Fixed, rerun.
- `perf stat` unavailable (perf_event_paranoid = 4), so no frequency sidecar (R10 untested).

## Scalar-binner arm (2026-12-18)

Boxes ariel-spaa-ew-2/3/4 (m7i.metal-24xl), worktree at origin/main 6f35ce98 plus the uncommitted microbench files,
`--config=disable_std_upper_bound_vectorization`, SPAA RF profile. Datasets downloaded with the repo scripts, byte sizes equal
to the September files. Script: `benchmarks/src/microbenchmarks/dynamic_threshold/run_scalar_breakeven.sh`.

- e2e: `../dynamic_threshold_sweep_natural_{higgs,susy,epsilon,youtube8m}_scalar_64.csv`, 38 tau from 100 to 1M, 240 trees.
  Train time falls monotonically to the all-Exact end on every dataset (argmin 300k-1M, flat within 1 % from 200k up).
  Scalar has no useful threshold: Exact everywhere is best.
- Microbench (`s1_*_scalar`, 48 threads, bank to 4M rows): no crossover on any dataset. YouTube-8M's ratio reaches 1.02 at ~4M.
- Prediction (`scalar_prediction/`, g(n) from the vectorized FindBestConditionOblique level): argmin = all-Exact on 4/4 (C1). Shape overestimated at
  small tau (loss at tau 100: 23-35 % predicted vs 18-30 % measured), RMS 2.8-3.4 pp (C3 fails).
- Vectorized anchors (tau 100/400/10000, same box) vs the September host: HIGGS box +7.5 %, YouTube-8M +2.5 %, SUSY +1 %,
  Epsilon +1.5 %. Figures compare curves against their own minimum, so the offset cancels.
- Warning seen at HEAD in every run, vectorized too, never in September: training.cc:6490 "effective split of examples does
  not match the expected split". Cause untested.
- Cost: about 19 box-hours, ~$92. About 3 h of that is idle tails before the CPU alarm stopped the boxes.

## Scalar binner at full node size (2026-12-19)

ariel-spaa-ew-2, origin/main 779d30dd (no decision_tree change since 6f35ce98), scalar build, EvaluateProjection level, 48 threads,
bank = every tree node with >= 1,048,576 rows (HIGGS 21 nodes incl. the 11M root, SUSY 10 incl. the 5M root). `s1_*_scalar_fullsize/`.

- Break-even found: HIGGS 2,037,910 rows, SUSY 1,696,863 rows. Roots: scalar / Exact = 0.834 (HIGGS), 0.776 (SUSY).
- The same nodes measured differently than in the 2026-12-18 run (full bank, 12.5k mostly small nodes): Exact 3-28 % slower,
  scalar 0-15 % faster, e.g. HIGGS 3,742,104 rows: ratio 1.25 -> 0.99. Only the bank composition differs.
  Hypothesis, untested: with only big nodes, all 48 threads compete for memory bandwidth at once, which slows the sort more
  than the scalar binning. Test: rerun both banks at 1 thread (no contention) and compare the common nodes.
- Real training starts all 48 trees at their roots together, closer to the full-size bank. The scalar e2e argmin at
  tau 300k (HIGGS, Epsilon, YouTube-8M) is consistent with a break-even of ~1-2M rows (hypothesis, untested).

## Why the predicted speedup is below the measured one (2026-12-22)

Predicted speedup over Exact at the break-even 1.12-1.23 vs measured 1.19-1.34 (finder saving 52-82 % of the measured one).
Cause: the vectorized bank stops at `--max_node_rows` = 65,536 (largest bin mean ~60k rows), and `predict_e2e.Curve` holds the
per-row cost flat above it. Nodes above the bank are 36-40 % of row-visits (Epsilon 20 %) and 53-61 % of the predicted saving
(Epsilon 34-42 %). Exact is not flat there. HIGGS, ns per row: 15.8 at 60k (used for every larger node), 18.8 at 250k and 20.3 at
1M (scalar run's Exact arm, bank to 4M), 31.2 at the 11M root (big-node bank). Same VQSort code in both builds: the two Exact
arms agree within 0.96-1.02 at 1k-50k rows. `check_big_node_extrapolation.py` -> `big_node_extrapolation_check.csv`:

| predicted / measured saving | flat above 60k | Exact from the 4M bank | + big-node bank from 1M |
|---|---|---|---|
| HIGGS 64 / 256 bins | 59 / 52 % | 79 / 72 % | 97 / 89 % |
| SUSY | 66 / 62 % | 81 / 79 % | 89 / 90 % |
| YouTube-8M | 74 / 68 % | 91 / 85 % | not run |
| Epsilon | 82 / 75 % | 86 / 78 % | not run |

- Not measured: the vectorized histogram above 60k rows (kept flat at ~9.2 ns/row). The scalar histogram is flat from 60k to 4M
  rows (26.1 -> 26.5 ns/row, HIGGS). Test: rerun the vectorized arms with `--max_node_rows` at the root size.
- Ruled out below 60k rows: savings outside the finder call. FindBestConditionOblique-level (exact - hist64) is 0.98-1.05 of
  P x the EvaluateProjection-level difference (HIGGS, SUSY, 1k-50k rows).
- Tree shape moves little: nodes per tree change <= 3 %, row-visits <= 1.3 % over tau 100-10000 (64 bins). No all-Exact dump.
- Remainder (3-22 %): untested. The two Exact banks disagree on the same nodes (section above), which is the 4M vs big column gap.
- The break-even itself is unaffected: it sits at 225-799 rows, inside the bank.

## Vectorized bank up to the root (2026-12-22/23)

ariel-ydf-2 (m7i.metal-24xl, 48 threads), commit ab26fd59d, `run_fullrange_bank.sh`, EvaluateProjection level. `s1_*_fullrange` = nodes from
8 rows to the root, `s1_*_fullsize` = nodes >= 1,048,576 rows only. Analysis: `analyze_fullrange_bank.py` -> `fullrange_bank_*.csv`.
Predictions and break-evens recomputed with separate code: savings within 1 pp, break-evens within 6 rows.

| | break-even 64 / 256 bins | predicted / measured saving, old bank | full-range bank | + big-node bank from 1M |
|---|---|---|---|---|
| HIGGS | 239 / 757 | 59 / 52 % | 88 / 84 % | 103 / 98 % |
| SUSY | 227 / 736 | 66 / 62 % | 86 / 87 % | 95 / 98 % |
| Epsilon | 234 / 735 | 82 / 75 % | 87 / 80 % | no such nodes |
| YouTube-8M | 221 / 747 | 74 / 68 % | 98 / 88 % | 110 / 101 % |

- This replaces the "Not measured" item above. The vectorized histogram is nearly flat: HIGGS 64 bins 9.6 ns/row at 60k, 10.5 at 1M, 13.7 at the
  11M root. Exact goes 16.7, 22.7, 28.8.
- Training at the break-even is 0.03-0.44 % slower than at the measured best tau (8 dataset x binner pairs, sweep interpolated in log tau).
- Contention (same nodes, big-node bank / full-range bank). HIGGS at 1 thread: Exact 1.02 [0.97, 1.07], histograms 1.01 and 0.99, so no difference.
  At 48 threads: Exact 1.22 [1.18, 1.25], histograms 1.05-1.06. SUSY and YouTube-8M at 48 threads: Exact 1.22 and 1.29, histograms 1.04-1.12. The
  difference needs many busy cores and hits the sort hardest. That it is memory bandwidth, not another shared resource, is untested.
- Training starts all trees at their roots together, so the true cost of big nodes should lie nearer the big-node bank (hypothesis, untested).
- Box speed changes between starts. The first run (`fullrange_bank_run1_20261222_slow_all_core/`, not used) was 9-18 % slower than 2026-12-16 at
  48 threads. After a restart the synthetic control was still 8-11 % slow at 48 threads and normal at 1 (`speed_gate_20261223T022016Z`). The next
  gate passed (within 1.3 %, `speed_gate_20261223T023731Z`) and the run followed. Cause unknown.
- Residual drift: real nodes at 1k-50k rows are 2 % faster to 7 % slower than on 2026-12-16. Using the old costs below 60k rows lowers the
  full-range column by 1-3 pp (`pct_old_below`).
