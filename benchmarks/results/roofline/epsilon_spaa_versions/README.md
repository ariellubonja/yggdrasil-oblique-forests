# SPAA rooflines: 4 code versions, SPO-RF and SPO-GBT, Epsilon (2026-12-11)

Intel Advisor 2025.2 `--collect=roofline`, no cache simulation (L1 CARM), m7i.metal-24xl (8488C, 48 cores, SMT off,
turbo on). RF on ariel-ydf-3, GBT on ariel-ydf-2. Epsilon 400k x 2000 (`epsilon_normalized_train.csv`), 48 threads,
seed 1, SPAA projection params (exponent 0.5, max 1000, density 1.5, BINARY). RF: 48 trees, full depth. GBT: 30 trees,
depth 6, no validation / early stopping (300 trees cut to 30 to keep Advisor runs short).

| arm | code | split |
|---|---|---|
| 1 may2025 | `roofline/may2025` 56060140 = upstream 2d1454cc + harness port + noinline Evaluate | Exact (std::sort) |
| 2 may2025_hwy | `roofline/may2025-hwy` beba5e6a = 1 + upstream 7a12471d (Highway VQSort), highway 1.3.0 in WORKSPACE | Exact |
| 3 ourprs | `roofline/may2025-hwy-ourprs` d9e5b9b8 = 2 + PRs #199, #354, #409, #356, #403 (4298b298..18a1465f, 703eb11f) | Exact |
| 4 fork | `main` 197f664a | RF: Dynamic Random Histogram 64 / thr 250. GBT: Random 64 (paper "Ours") |

Extra fork arms: RF Exact, RF Vec. Random 64, GBT Exact (`roofline_fork_extra_arms_L1_mixed.png`).

Scripts: `benchmarks/src/profiling/roofline/{build_spaa_versions.sh,run_spaa_versions.sh,roofline_analysis.py}`.
`summary.csv` = training CPU, category shares, ApplyProjection kernel GOP/s and intensity.

Uninstrumented training block (s, Advisor survey pass): RF 42.3 / 30.2 / 12.9 / 10.2 (fork Exact 11.9, Vec Random 13.3).
GBT 39.3 / 11.0 / 11.0 / 7.8 (fork Exact 10.0).

**Analysis change (2026-12-11):** the training block is now every worker-thread and stack-less top-level frame, plus
main-thread frames under `*Learner::TrainWithStatusImpl`, minus data loading (by name and source file). Advisor detaches
many training frames from their thread root (RF May-2025: ~590 s of 2002 s), which the older ThreadLoop-only rule
dropped. Earlier figures in `../{higgs,epsilon,trunk*}` used the old rule.

**Arm 3 vs fork Exact: two fork-only changes, both traced (2026-12-11, ydf-3, trunk 20k x 256, same data spec):**
1. RF: fork commit `f7de8700` computes unweighted binary entropy from a count*log(count) lookup table. Split scores
   shift in the last bits (root 0.0397435 vs 0.0397436), which flips exact score ties at small nodes (first divergence:
   a 14-row node, both candidates s = 0.27372). Fork with the table forced off (`acc->count_log_count = nullptr` in
   `splitter_accumulator.h`) is byte-identical to arm 3: 1 tree / 1 thread and 8 trees / 48 threads.
2. GBT (multi-threaded only): the fork's `FindBestConditionConcurrentManager` keeps the eager O(F) candidate shuffle
   (TODO at `training.cc` "Align with upstream PR 409"), arm 3 has PR #409's lazy Fisher-Yates on a scratch RNG. Different
   RNG draws, different trees from the root. At 1 thread (single-thread manager) fork GBT == arm 3 byte-for-byte.
GBT has no binary-entropy table (regression accumulator), so (1) does not affect it.

## 256-bin histograms, SPO-RF (2026-12-11, ydf-3)

The May-2025-based binaries have no histogram path for oblique splits (`EvaluateProjection` always calls the Cart
finder), so they cannot run Random 256. Their harness now fails on that combination (branches `roofline/*`, c158ba21).
Arms, all fork `197f664a`: `fork_scalar_rand256` (built `--config=disable_std_upper_bound_vectorization`, the paper's
"Random Hist. scalar"), `fork_rand256` (AVX-512 binner, chosen at runtime by cpuid + 256 bins), `fork_dyn256`
(threshold 1000). Figure `roofline_rf_epsilon_rand256_L1_mixed.png`, rows `rf_epsilon_rand256` in `summary.csv`.
Uninstrumented training block (s): scalar 32.6, Vec Random 22.7, Vec Dynamic 10.5 (Exact ourprs 12.9, fork Exact 11.9).

## Random 256 on all versions (2026-12-11, ydf-3)

Arms 1-3 rebuilt with PR #245's core backported (69bfcee7 + ceb229e5: oblique classification routes to the histogram
finder when the split type is not EXACT). Branches `roofline/may2025` b4223dab, `-hwy` 046026e5, `-hwy-ourprs` 9b3d8726.
Smoke test: on each binary Random 256 trains different trees than Exact. Figure
`roofline_rf_epsilon_rand256_versions_L1_mixed.png`, rows `rf_epsilon_rand256_versions` in `summary.csv`.
Uninstrumented training block (s): May-2025 106.4, + Highway 106.7, + our PRs 38.5, fork Vec Random 22.7, Vec Dynamic 10.5.
