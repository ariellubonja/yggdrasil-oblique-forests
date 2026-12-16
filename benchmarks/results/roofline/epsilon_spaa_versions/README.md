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

## Call stacks (`STACKS=1`, 2026-12-13, ariel-ydf-2)

All 11 RF runs (Exact and Random 256, every version) rerun with `--collect=roofline --stacks` and
`--report=roofline --with-stack`, in `stacks/`. The report then carries Advisor's call tree with inclusive (total)
metrics per node. `collapse_advisor_roofline_html.py` pre-collapses the kernel functions so Advisor's own viewer draws
each as one dot (regenerate the `*.collapsed.html` copies with it). `--stacks` slows the FLOP pass ~3-4x: the May-based
Random-256 runs took 2 h 06 min and 2 h 11 min.

Collapsed totals are usable for the fork only. The May-2025-based binaries grow trees by recursion (`NodeTrain` calls
itself, training.cc:4684/4694 on `roofline/may2025`), so each kernel is split over one call-tree node per depth (5 to 11
nodes), and Advisor's stack walk detaches most of their time. Their per-node ratios are meaningless (e.g. 1.6 s against
1.36 TB). The fork has upstream's iterative grower (72106329, "Use stack instead of recursion for local training").
For arms 1-3 use the flat per-kernel sums of the non-stack runs. `filter_advisor_roofline_html.py` drops loops under a
self-time share (`--min-pct`) from any report.

## Stack-grower backport and the paper figure (2026-12-14, ariel-ydf-2)

`stacks_stackgrower/`: arms 1-3 rebuilt on `roofline/*-stackgrower` (72106329 backported) and rerun with `--stacks`.
Models are byte-identical to the recursive builds (`identity/`), and May-2025 training is 42.4 s vs 42.3 s. The
collapsed per-function totals are now sound. `stacks/adv_rf_fork_rand64.*` adds fork Vec. Random 64.

`roofline_rf_epsilon_versions_advisor_functions.pdf` (Fig. `fig:roofline-versions` in the SPAA paper since 2026-12-14)
is Advisor's own render, one dot per kernel function, built by `advisor_html_to_pdf_panels.sh` with
`PANEL_ARGS="--collapse --min-pct 1 --labels --legend --colour-ths 5,20"`, x 0.02-20, y 1-8000. Dots are weighted by
CPU (self) time share, not Advisor's default elapsed share (whole seconds, too coarse). Colours: green <=5 %,
yellow <=20 %, red above. The loop-level `roofline_rf_epsilon_versions_advisor.pdf` is the earlier paper figure.

## Time accounting fixes, GBT, frame pointers, depth runs (2026-12-14 to 2026-12-16)

**Legend and dot times come from the top-down CSV**, not the HTML tree, which holds only ~60-65 % of the CPU time
(fork Vec. Dynamic 64: 300 vs 465 CPU-s, the latter ~98 % of 48 cores). `advisor_html_panel.py` matches nodes by name.
Accounting bugs found and fixed, all measured:
1. Shared thread-start frames are inclusive of the CSV-loading threads: dropping loading nodes now subtracts their
   inclusive time from every ancestor (`advisor_training_only.py`). Panels 4-5 of the full-depth figure were ~35 CPU-s off.
2. Stack-detached frames (Advisor lost the stack, frame hangs off the root) are given to where the same function runs
   with an intact stack, in proportion: kernel callers, non-kernel callers, or data loading (then dropped from training).
3. A root frame is a thread start only if its subtree reaches `TrainWithStatusImpl` or a `ThreadLoop`. Without frame
   pointers, start frames and detached libc leaves are both `func@0x...` (4-5 CPU-s of CSV parsing leaked into SPO-GBT).
4. A missing top-down report is an error, never a silent fallback to HTML times.
A Fable-high verifier recomputed every depth-20 legend number independently: all match within 0.5 s after fixes 2-3.
`--target-pct 90` adds functions, largest first, until the dots show 90 % of training. Legends state the detached share.
Dot positions stay Advisor's own, from the intact part of each kernel.

**Frame pointers** (`framepointer_test/`, `FRAMEPTR=1` in `build_spaa_versions.sh`): May-2025 RF full depth, share of
training under a kernel 72.8 % -> 80.1 %, RNG under SampleProjection 46 % -> 71 %. Training 41.8 vs 42.4 s.

**GBT** (`gbt_latest_stacks/`, fork `3db9a005` with parallel UpdatePredictions and the lifted P/10 job cap, no frame
pointers): 30 trees, depth 6, P = sqrt(F), axis-aligned (`aagbt`) and SPO, Exact and Vec. Random 64. Training block:
SPO 3.2 / 2.6 s, axis-aligned 49.9 / 31.0 s. Figure `roofline_gbt_epsilon_latest_advisor_functions.pdf` shows 94-99.5 %.

**RF depth 16 / 20 / 24** (`rf_depth_framepointer/`, all 5 arms, frame-pointer builds, same commits as the full-depth
figure): FLOP pass paused for its first 1150 s (`TC_RESUME_S`), which skips most of the instrumented single-threaded
CSV load (~200 rows/s instrumented, ~620 paused). Verified per cell that collection resumes before training starts.
15 cells on ariel-ydf-2 and ariel-ydf-3, ~3.3 h, ~$35. The depth-20 figure is `fig:roofline-versions` in the SPAA
paper since 2026-12-16 (Overleaf 13e3d83). Its Exact baseline (panel 3, + our PRs) is not the paper's fork Exact,
which was 8 % faster at full depth: the roofline's 1.10x Vec. Random gain vs the paper's 1.02x is a hypothesis-level gap.

## SPO-GBT versions roofline, P = F (2026-12-16, ariel-ydf-3)

`gbt_versions_pf_framepointer/`: SPO-GBT on Epsilon, 30 trees, depth 6, 48 threads, **P = F** (exponent 1, max 1000,
as in the paper; `run_spaa_versions.sh` now sets it for `gbt`), frame-pointer builds, call stacks. Arms: May-2025
(`a76bb316`), + Highway (`41250e0a`), + our PRs **with** parallel UpdatePredictions and the lifted job cap
(`roofline/may2025-hwy-ourprs-stackgrower-gbtfixes` = `f8f9b13cb`, cherry-picks of `45d4763e5` and `cd71c26ad`;
5-tree models byte-identical to `3b0289e3`, `identity/`), fork Exact and Vec. Random 64 (`3db9a005`). The May harness
hard-codes validation 0 and early stopping NONE. Training (survey): 111.6 / 29.7 / 29.0 / 29.5 / 22.3 s.
Figure `roofline_spo_gbt_epsilon_versions_advisor_functions.pdf` (4 panels, fork Exact omitted) is
`fig:roofline-versions-gbt` in the SPAA paper (Overleaf aee1b53), 98-99.7 % of training shown per panel.
`gbt_latest_stacks/` used P = sqrt(F): its SPO-GBT panels are superseded (the axis-aligned ones stand).
