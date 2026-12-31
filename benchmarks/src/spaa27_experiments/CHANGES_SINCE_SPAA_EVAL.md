# Changes since the SPAA eval that touch performance or accuracy (running log)

Baseline: the SPAA eval binaries. Suite rows are stamped `3752acb9`, `576cc1dd` (box-local commit, = `b1f14a7f` + the
`bd85e57e` cherry-pick), `6885c576` and `d4afd245` (2026-09-18, the newest). Every core commit after `d4afd245` on `main`
(`yggdrasil_decision_forests/`, `examples/`) is listed below, plus unmerged branches with measured effects.
Replication recipe: `REPLICABILITY.md` §11.

**Add a row** when a change lands or is measured: date, commit/branch, effect, evidence (run dir or check). Effect tags:
**MODEL** = trained models differ. **DEFAULT** = model unchanged but a default changed, so verbatim SPAA `cmd`s train
something else. **PERF** = speed only, models byte-identical. **NONE** = checked, no effect on SPAA arms.

Last audited: 2026-12-12, `main` @ `e242fa9d`.

## 1. On `main`, changes SPAA results

| Date | Commit | Tag | What changed | Evidence |
|---|---|---|---|---|
| 2026-10-31 | `5e42cd20` | MODEL | `std::fma` in oblique condition evaluation (partition after a split, serving), but not in the training kernel `ProjectionEvaluator::Evaluate`. On icx the two disagree at the threshold ("effective split of examples does not match"). | Smoke on 188 runs: 24 models with different trees (23 SPO-RF, 1 SPO-GBT), 3 more inference-only diffs, AUC up to ~1e-3. Reverting it reproduces SPAA trees 24/24 and all 98 head-check cells. Mac builds unaffected. `ariel_notes/results/2026-12-10_spaa_replication_smoke_m7i_spaa_binaries_576cc1dd_vs_main_e18251fe/` |
| 2026-10-24 | `aa4248da` | DEFAULT | Harness GBT projection exponent default 0.5 → 1 (P = F). | Commit diff |
| 2026-10-26 | `2535d432` | DEFAULT | Harness `--num_trees` default 240 → 240 RF / 30 GBT. | Commit diff |
| 2026-11-03 | `9dc54c93` | DEFAULT | Harness SPO defaults to YDF's: exponent 0.5 → 2, max projections 1000 → 6000, density 1.5 → 2. Also moves the AA candidate count when `--num_candidate_attributes 0`. | `REPLICABILITY.md` §11.2. Pin `--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5` |
| 2026-12-05 | `85a50988` (data prep) | MODEL | Categorical NaN → training-fold mode, not mean code. Regenerated folds differ for Diabetes130US and HR_Analytics (11 files each). | `REPLICABILITY.md` §11.3. Replicate on the hash-checked study folds |
| 2026-12-18 | `bf07d481` | PERF | Equal Width histogram lookup forced inline (`HistogramBinner::Index`, EW path only; Random lookup kept a call). EW arms train 1.10x to 1.69x faster than the 2026-12-10 `spo_rf_ew*` rows (252-cell rerun 2026-12-28, now in tab:train-time-by-depth). Random, Dynamic and Exact arms unchanged. | `benchmarks/results/verify/inline-equal-width-histogram-lookup/vs-main/`: 18 icx cells byte-identical, `model_identity_check.sh` PASS |
| 2026-12-31 | split histogram loop (`kHistogramBlockSize`, `training.cc`) | PERF | Histogram filling finds the bins of 512 examples, then updates them, in the classification and regression finders. Less training time for Vec. Random: 8 % (64 bins) and 15 % (256) in SPO-GBT, 4 and 6 % in SPO-RF at depth 6. Exact unchanged. SPO-RF, scaling and threshold-sweep rows predate it. | `speedup_map_by_dataset/gbt_vec_random_split_loop_2026-12-30/README.md` (timed as a patch). This commit: 18 of 18 icx histogram cells and `model_identity_check.sh` (8 arms) byte-identical |

## 2. On `main`, checked: no model change for SPAA arms

| Date | Commit | Tag | What changed | Evidence |
|---|---|---|---|---|
| 2026-09-24 | `55d7d64b` | NONE | Dynamic Exact/histogram switch for axis-aligned splits with DYNAMIC_* types. Oblique path unchanged. | SPAA AA arms are Exact/Random: 0 AA diffs in the 188-run smoke |
| 2026-10-07, 11-01 | `3fcad7bc`, `b4e3223f` | NONE | `include_axis_aligned_splits` and `--oblique_also_axis_aligned`. Off by default. | Commit diff (flag-gated) |
| 2026-11-03 to 11-29 | `e3279f20`, `0e34d94e`, `e427bfbd`, `48dafb42`, `4fc82eab` | NONE | Harness guards: dead flags and NaN cells abort, eval-suite checks, `--categorical_columns` (default empty, all NUMERICAL). | `REPLICABILITY.md` §11.5. Recorded `cmd`s still run |
| 2026-12-03, 12-04 | `ceb72b34`, reverted by `8c8d97dc` | NONE | `axis_aligned_features`, net zero. | Revert |
| 2026-12-10 | `e18251fe` | NONE | RF returns a failed tree's error before the benchmark `exit(0)`. | Status check only |
| 2026-12-10 | `d9977482`, `df4e4578` | NONE | SPO virtual workers (single-machine colrep sampling). Off by default. | Model identity PASS vs `025a72b3`, 8 arms. Off-path speed A/B within noise (Mac only, EC2 unmeasured): `ariel_notes/results/2026-12-10_virtual_workers_off_path_speed_ab_mac/` |
| 2026-11-13 to 11-29 | `a2b57654`, `3c7eba17`, `a1fccf64`, `b8da41d0`, `eee3c82d` | NONE | Comments only (0 non-comment lines in the core diff). | `git show` |
| 2026-09-24, 10-01, 10-22 | `eb4e9cd2`, `96b0be3a`, `a5c5b060` | NONE | Harness `--task regression`, QuickScorer inference example, macOS build fix plus a comment. | Classification path untouched |

Overall runtime, main vs SPAA binaries: median ratio 1.003 over 35 GBT rows ≥ 2 s. With `5e42cd20` reverted, train
times are within ~1 % on the 98 head-check cells (`REPLICABILITY.md` §11).

## 3. On `main`, distributed only (no effect on single-machine SPAA arms)

`383529b4`, `64c84b65`, `13750312`, `0e37d40d`, `c309d30f`, `4d059967`, `b62f6148`, `2d31db0b`, `1b19b9e3`, `34d64d3d`,
`5ae9026f`, `2f1fa5ba`, `6067d48c`, `fc60c458`, `de84ad27`, `76c81faa`, `cd61cc0f`, `c5ca90b9`, `7c0eebd3`, `ae5ed038`,
`dc1a8494`, `10509539`, `63d05422`, `1311deba`, `d791f59f`, `b54ecd48`, `0bbe207c`, `c26ee2e7`, `d26b55d9`, `0ebe391e`,
`f3540a8e` (DGBT, distributed SPO, dataset cache, GCS, gRPC, column replication). `5e42cd20` also touches distributed `oblique.cc`.

## 4. Not on `main` (branches and patches with measured effects)

| Date | Where | Tag | What changed | Evidence |
|---|---|---|---|---|
| 2026-12-14 | main `3db9a005` (commit `cd71c26a`) | MODEL at 2+ threads | SPO-GBT oblique jobs = min(threads, P), was min(threads, ceil(P/10)). Job count recomputed so no job gets <= 0 projections. | Identity PASS 8 arms (none hits ceil(P/10) < threads). EPSILON 300 trees, 48 threads: 64.0 -> 24.1 s (`ariel_notes/results/2026-12-12_epsilon_spo_gbt_strong_scaling_port_vs_gate1/`). |
| 2026-12-11 | `45d4763e`, merged to main 2026-12-14 (`635971fc`, branch deleted) | PERF | Port of upstream `90dcc73f`: parallel GBT prediction update. | Model identity PASS, 8 arms. SUSY AA-GBT 300 trees, 48 threads: Exact 263.9 → 186.1 s, Hist 64 215.9 → 134.9 s, test metrics identical. `ariel_notes/results/2026-12-11_gbt_parallel_update_predictions_port_susy_aa_gbt_timing/` |
| 2026-12-11 | worktree `gbt-fast-hist` (on `45d4763e`, uncommitted) | MODEL at 2+ threads | Pre-binned row-wise histograms, subtraction, byte bins, leaf-row prediction update, branchless and parallel partition, parallel leaf sums (step 10 changes bytes), 4096-row blocks. | 1 thread byte-identical to base. SUSY 300 trees: 1 thread 313.1 → 68.4 s (XGBoost 70.8 s), 48 threads 58.0 → 9.76 s (XGBoost 4.18 s). Harness SPAA arms, 48 threads: AA-GBT Exact 188.6 → 134.6 s, Hist 64 134.1 → 96.8 s, accuracy equal to 6 digits. Fable-high verifier PASS-with-refinements. The 8-arm identity check cannot see the 2+ thread change. `ariel_notes/results/2026-12-11_ydf_aa_gbt_vs_xgboost_1thread_per_function_gap_susy/` |
| 2026-12-11 | patch `bin_loop_variants_measurement_only.patch` (not committed) | PERF | Equal Width binner: inlined exact, and a 16-lane AVX-512 two-pass variant with a one-counter update. | Trunk 1M×512 depth 10, vs Vec Random 64: stock EW 1.46×, inlined 0.996×, 16-lane 0.949×. Byte-identical models. `ariel_notes/results/2026-12-11_ew_vs_vec_binning_cycle_breakdown/` |

## 4b. Reruns that absorbed the changes above

| Date | What | Evidence |
|---|---|---|
| 2026-12-17 | SPO-GBT rerun on c060dfc3 + revert 5e42cd20 (parallel prediction update + oblique jobs = min(T, P)): 55 tab:train-time-gbt-depth6 cells, all 918 suite GBT rows, AA-GBT large rep 0 + rep 2, merged into the SPAA CSVs. Narrow datasets 1.7-5.8x faster at 48 threads, wide F >= 4096 unchanged (kept). 1 thread: 23/23 byte-identical trees. | `benchmarks/results/runtime/speedup_map_by_dataset/gbt_rerun_2026-12-16/README.md` |

## 5. Open questions

- 2026-12-11: two same-seed, same-thread base runs of AA-GBT Exact (SUSY, 48 threads) differed by one last-bit byte in the
  tree nodes, which contradicts CLAUDE.md's GBT determinism note. Which field is untested. Found in the
  `gbt-parallel-update-predictions` identity runs.

## 6. Before the SPAA eval: May-2025 upstream → the fork (added 2026-12-14)

The starting point is upstream YDF `2d1454cc` (2025-05-28), rebuilt as branch `roofline/may2025` (+ benchmark harness,
noinline `Evaluate`). The fork sits on upstream `b506e72f` (2026-05-12). Branches `roofline/may2025-hwy` and
`roofline/may2025-hwy-ourprs` rebuild the intermediate states (README in `benchmarks/results/roofline/epsilon_spaa_versions/`).
Speed numbers: Epsilon 400k×2000, SPO-RF 48 trees / SPO-GBT 30 trees, 48 threads, m7i, uninstrumented Advisor survey pass.

| Date | Commit / PR | Where | Tag | What changed | Evidence |
|---|---|---|---|---|---|
| 2025-07-11 | PR #199 (`79db9614`) | upstream | MODEL + PERF | Floyd/Binomial projection sampling replaces O(F) per-feature draws (RNG draws change). | May-2025 RF Exact: sampling 38 % of training CPU, 4 % after the PRs (roofline `summary.csv`) |
| 2026-02-04 | `72106329` | upstream | NONE (RF Exact) | Tree growing by an explicit stack instead of `NodeTrain` recursion. Arms 1-3 keep the recursion. | Fork (stack) with the entropy table off == arm 3 (recursive) byte-for-byte, trunk 20k×256, 1 and 8 trees. Recursion breaks Advisor's call-stack totals (roofline README) |
| 2026-03-17 | `7a12471d` | upstream | PERF (model effect untested) | Highway VQSort with flat example buffers in the Exact finder. | RF Exact 42.3 → 30.2 s, GBT 39.3 → 11.0 s (arm 1 → 2). No effect on histogram arms (Random 256: 106.4 vs 106.7 s) |
| 2026-05-07 | PR #354 (`0a54b57c`) | upstream | PERF | VQSort in `GenHistogramBins`. | Removes the `std::sort` dots from the Random-256 roofline |
| 2026-05-30 | `f7de8700` | fork only | MODEL (last bits) + PERF | count·log(count) lookup table for unweighted binary entropy in the Exact finder. Split scores move in the last bits and flip exact ties. | Root score 0.0397435 vs 0.0397436, first divergence at a 14-row node. Table off → byte-identical to arm 3 (roofline README) |
| 2026-10-21 | PR #356 (`258e9b2b`) | upstream (fork earlier) | PERF | Faster histogram threshold selection. | Random 256 with PRs #199/#354/#356/#403/#409: 106.7 → 38.5 s |
| 2026-10-30 | PR #403 (`88a9607e`) | upstream (fork earlier) | PERF | `ProjectionEvaluator` cached across nodes instead of an O(F) rebuild per node. | Part of the 106.7 → 38.5 s and 30.2 → 12.9 s (RF Exact) steps |
| open | PR #409 | fork (single-thread manager only) | MODEL + PERF | Lazy prefix Fisher-Yates for candidate attributes on a scratch RNG. The fork's multi-threaded manager keeps the eager O(F) shuffle (TODO in `training.cc`). | Multi-threaded GBT: fork ≠ arm 3 from the root. 1 thread: byte-identical |
| open (approved 2026-11) | PR #245 | fork (own version) | MODEL (new path) | Histogram split search for oblique splits. Before it, upstream oblique splits always ran Exact and ignored `numerical_split.type`. | Core commits backported to `roofline/*` for the Random-256 arms. May-2025 harness silently ignored `Random` before `c158ba21` |
| 2026 | fork | fork only | PERF | Vectorized histogram binning (AVX2 64 / AVX-512 256, PR #583 open) and Dynamic histograms. | Random 256: scalar 32.6 s, Vec 22.7 s, Vec Dynamic 10.5 s (fork, RF) |
