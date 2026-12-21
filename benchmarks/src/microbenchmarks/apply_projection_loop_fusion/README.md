# ApplyProjection loop fusion inside a node (SPO-RF microbenchmark)

Does computing several of a node's projections in one pass over its rows (a shared column value loaded once per row)
cut CPU ApplyProjection time enough to clear the 15 % e2e bar? Scope (user decision, 2026-12-18): SPO-RF at the SPAA
settings only, P = ceil(sqrt F) (exponent 0.5, max 1000, density 1.5, BINARY): P = 6 on HIGGS, 23 on Trunk512, 34 on
YouTube-8M, 45 on Epsilon. No GBT. The projection flags stay in the binary and are honoured. No stage changes them. Design, hypotheses, decision rule and the verifier's rulings:
`ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_design/DESIGN.md` (and `VERIFIER_REPORT_design.md`).

No core-library file is touched, so no model identity check applies.

## Files

| file | what |
|---|---|
| `fused_kernels.{h,cc}` | Local kernels: S-copy, S-sorted, C-4row, C-spec, F-anchor, F-batch(B), F-orderedbatch(B), T-tile(R). Built with a precise fp model (`-fp-model=precise` on Linux) so each value is summed in the association the probe found. Two reference functions, written independently |
| `loop_fusion_microbench.cc` | Modes `probe`, `selftest`, `count`, `bank`, `time`, `counter`, `calibrate`, `node_hist` (below) |
| `run_loop_fusion_microbench.sh` | Stages `m` (Mac), `build`, `preflight`, `s0`, `exitcheck`, `s1`, `s2a`, `s2b`, `s2r`, `s3`, `all`, `quick` |
| `flag_guard_tests.sh` | 27 negative cases: every inapplicable flag, bad value or stray argument exits 2 |
| `launch_on_box.sh` | Sleep-safe launcher, run on the box: one stage in a detached tmux session, `RUN_STATUS.txt` with the exit code, then `sudo shutdown -h now` only if the instance's shutdown behavior is `stop`. `--no_shutdown` for debugging |
| `launcher_stub_tests.sh` | 11 Mac stub cases of the launcher (fake IMDS, aws, sudo, tmux). Run by stage `m` |
| `lf_common.py` | Shared helpers (pure python, the box has no numpy) |
| `summarize_reuse.py` | V5: count-mode reuse vs the pre-analysis, tolerance 0.02 |
| `summarize_time.py` | Per-bin cost and paired ratio vs S-copy, intervals, S-copy drift (first vs last block) |
| `pick_arms.py` | Better F-batch and T-tile for Level B, from Level A at T = 1 (never T = 48) |
| `bridge_check.py` | Bridge gate: cold benchmark S-lib AP per octave bin vs in-situ nodewise chrono (raw in-situ share gates). Self-warm and root_all ratio columns as diagnostics |
| `predict_e2e_saving.py` | Closure (also `--closure_only` in s2a), f and f_B, node-size gate, S_a with intervals (per-pass resampling in small bins), decision with distinct blocked labels |
| `counters_to_arms.py` | `perf stat -I` intervals mapped onto counter-mode phases, counters per multiply-add |

## Binary modes

- `probe` (runs first in every mode that touches kernels): calls the library `ProjectionEvaluator::Evaluate` (S-lib) on
  values over 6 decades with +0 and -0, nnz = 1 to 12, BINARY weights, and picks the one association of
  {FWD, BLK4_REVREM} x {keep 0 + x, drop it} that matches bit for bit. None or several: exit 2. `--expect_assoc` stops on a
  different one. Mac clang: `fwd_keep0`. Recorded for the box's icx build (binary `025a72b3`): BLK4_REVREM.
- `selftest`: every local kernel under all 4 associations against the reference chain, full and tiny output arena
  (fallback path), the two references against each other, and the job-split arithmetic of `training.cc` (reference only).
- `count`: reuse counts with the real `SampleProjection` (ratios of means), constant projections on a bank (`--bank`).
- `bank`: bootstrap bag (sorted with `hwy::VQSort`), one full-depth tree on the materialized bag (Dynamic Random Histogram,
  256 bins, threshold 1000), all rows routed (V4 routing self-check), bag positions translated to original row ids,
  sqrt(2) size bins from 1 row, up to 64 nodes and 2^18 row ids per bin (cap constant per bin, from its upper edge,
  reservoir slot range-checked). `.meta` lists tree nodes seen and kept per bin. `--dataset_cache` writes the parsed CSV once.
- `time`: Level A (AP only), Level B (AP + the real `EvaluateProjection`, as training) or `bridge` (S-lib with a tick pair
  around each `Evaluate`, also with `--entry=self_warm` or `--node_subset=root_all`). The node CSV keeps every pass's time. Arm-blocked: every replica runs the same arm at once, barrier between arm blocks, idle replicas
  keep cycling untimed, an S-copy block first and last in each pass. V1 (every local arm's outputs `memcmp` against S-lib)
  before and after the timed passes, V2 (whole serialized condition and best projection vs S-copy) in the check passes and
  after every timed node. Any mismatch exits 2.
- `counter`: arm blocks of `--counter_block_s` on nodes near `--counter_targets`, phase marks for `perf stat -I`.
- `calibrate`: measured roofs (sequential read, write, non-temporal write, random 64 B line gather) at `--threads`.
- `node_hist`: node-size histogram of a saved forest (replaces the untracked `dump_forest_nodes` target).

## Box checkout

`origin/main` plus these uncommitted files (none of them is a core-library file):
- `benchmarks/src/microbenchmarks/apply_projection_loop_fusion/` (this directory, all files).
- Nothing else. The run script does not use `parallel_chrono.py`, `utils.py`, `dynamic_threshold/` or
  `cc18_gbt_feature_study/BUILD` (it parses the harness logs itself and has its own `node_hist` mode).
  It sources the tracked `benchmarks/src/utils/bench_common.sh`.

HIGGS is the 11M-row `benchmarks/data/HIGGS_with_header.csv` in every stage. Trunk512 is generated in-process by both
the harness (`--input_mode trunk`) and the benchmark (`--dataset=trunk`, a copy of `MakeTrunkDataset`). The two value
hashes agree on the Mac (`d066562a3e9d12e4`, 20000 x 300), and stage `s1` checks them on the box.

## Run (m7i.metal-24xl, after the user's go)

Box rules from `CLAUDE.md`: "ariel" box, idle and owner check, git checkout, build on the box, apt timers masked, SMT
off, turbo on, results mirrored, box stopped (never terminated). A fresh box needs, beyond `benchmarks/setup_fresh_box.sh`:
`perf` (`linux-tools-$(uname -r)` and `linux-tools-common`), `numactl`, the apt timers masked
(`sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer`) and passwordless sudo. Both `quick` and `all` run
`preflight` before the build, so a missing piece stops the run in minutes, not after the 40 min build. Above 1 h: Opus efficiency reviews (pre-launch, 20 min,
1 h, 3 h). Backoff checks at +2, 5, 10, 20, 40 min, then hourly. Run the stages back to back so the idle alarm does not
stop the box.

The laptop may sleep, so start the run with the launcher on the box. It survives the ssh session, writes everything
under the run's results and work dirs on the box disk (never `/tmp`), and when the stage ends (any exit code, a failed
preflight or build included) writes `RUN_STATUS.txt` (stage, exit code, times, log) and shuts the box down. Before the
shutdown it reads the instance id from IMDSv2 and checks `aws ec2 describe-instance-attribute --attribute
instanceInitiatedShutdownBehavior` is `stop`. If it is not, or the check fails, it does not shut down and says so in
`RUN_STATUS.txt`. Set the attribute to `stop` once from the Mac before the run if needed.

```bash
bash benchmarks/src/microbenchmarks/apply_projection_loop_fusion/launch_on_box.sh quick   # first look
bash benchmarks/src/microbenchmarks/apply_projection_loop_fusion/launch_on_box.sh all     # full plan
# debugging: add --no_shutdown. Watch: tmux attach -t lf_quick
```

Mirror to the Mac afterwards (manual, after starting the stopped box or before it shuts down):

```bash
rsync -av ubuntu@<box>:yggdrasil-oblique-forests/benchmarks/results/runtime/apply_projection_loop_fusion/ \
  benchmarks/results/runtime/apply_projection_loop_fusion/
rsync -av --exclude '*.dscache' --exclude '*.bank' \
  ubuntu@<box>:yggdrasil-oblique-forests/ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_work_m7i/ \
  ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_work_m7i/
```

Preflight (first in both stages) stops in minutes if SMT is on, turbo off, an apt timer unmasked, passwordless sudo or
numactl missing, `perf list` fails or prints under 10 lines, any perf event exits non-zero or prints no count, a dataset
CSV is missing or empty, or `$WORK` has under 25 GB free.

| stage | holds |
|---|---|
| `quick` (first look) | preflight, build, S0 (uninstrumented + IMC, coarse chrono, nodewise chrono tree 0) for HIGGS and YouTube-8M, their banks, count mode, 8-tree node histograms, S2a (bridge cold + self_warm + root_all, closure), then Level B at T = 48, arm-blocked, arms S-lib, S-lib-seq, S-copy, S-sorted, F-anchor, F-batch(P), T-tile(auto), once in rotated and once in reversed arm order (gate chosen on the first, S_a read on the second), and the analysis. No counters, no T = 1, no Level A. If the bridge fails, the diagnostics run, the Level B cells and s3 still run, every output is marked "BRIDGE FAILED" (decisions BRIDGE_FAILED_NO_DECISION), and the stage exits 4 at the end. A closure-only failure is marked "CLOSURE FAILED" instead and decisions with S_a >= 0.15 read BLOCKED_BY_CLOSURE (exit 4 at the end too). An input error in the bridge or closure check (rc >= 2) stops both stages. Results: `benchmarks/results/runtime/apply_projection_loop_fusion/first_look_m7i_spo_rf_sqrtF_higgs_youtube8m_levelB_t48/` |
| `all` | preflight, build, S0 and S1 for 4 datasets (S1 stops on a trunk hash mismatch), exit check (D.7), S2a bridge + closure (stops with diagnostics on a failed bridge or closure), S2b (Level A T = 1 on 1/8 of the bank picks the better F-batch and T-tile, Level B T = 48, Level B T = 1 on 1/8, Level A T = 48 "AP saturated", root_all cell (the depth-1 tree root on every replica), self_warm control on YouTube-8M, counter blocks in two event groups twice, calibrate), S2r (Level B T = 48 in reversed arm order), S3 analysis. Results: `benchmarks/results/runtime/apply_projection_loop_fusion/microbench_m7i_spo_rf_sqrtF_four_datasets/` |

Every timing cell's full output is kept as `$OUT/<stage>/<tag>.log`. Banks, raw dataset caches, the nodewise chrono
CSVs (sha256 and bridge tables stay in the results) and temporary models go to `ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_work_m7i/`
(gitignored). Bank sha256s land in the tracked results.

### Estimated box time and on-demand cost (m7i.metal-24xl, 4.84 USD/h). Estimates, untested on this box

| | quick | all |
|---|---|---|
| build (benchmark + 3 harness configs, icx) and preflight | 45 min | 45 min |
| S0 (3 harness runs of 48 trees per dataset) | 20 min | 35 min |
| S1 (banks, caches, counts, 8-tree models, datasets in parallel) | 25 min | 30 min |
| S2a (bridge + closure) | 8 min | 15 min |
| timed cells (quick: Level B T = 48 twice. all: S2b) | 10 min | 60 min |
| S2r | - | 15 min |
| S3 + mirror | 10 min | 15 min |
| sum | 2.0 h, 9.5 USD | 3.6 h, 17.4 USD |
| with 30 % slack | 2.6 h, 12.6 USD | 4.7 h, 22.7 USD |

Basis: 48-tree sqrt(F) trainings take about 60 s (HIGGS, from 295 s for 240 trees, journal 2026-12-01) and 80 s
(YouTube-8M, roofline README 2026-12-18) on 48 threads. A Level B pass of a bank costs about (bank row ids) x P x 20 ns
per thread (HIGGS 1-thread coarse chrono, AP plus finder per row-projection), and a T = 48 arm block is bounded by the
replica holding the root (about 1.3 s HIGGS, 3 s YouTube-8M). The stock YDF CSV reader read HIGGS (319M cells) in 68 s
per pass on the Mac (stage M `higgs_full/bank.log`), so YouTube-8M's 4.5G cells take about 16 min once (statistics
limited to 200k rows, so one full pass), then the raw cache is read in seconds. Each chrono config recompiles the
library. All of it is under the 200 USD gate. The lead session's rough figure for the first look (about 2 h, about
10 USD) matches the sum before slack (2.0 h, 9.5 USD).

## Checks done on the Mac (stage `m`, 2026-12-18, timings do not count)

Rerun after the implementation review (2026-12-18). Inputs: synthetic Gaussian datasets (2000000 x 28 for the
reservoir, 200000 x 28, 30000 x 1152, 20000 x 2000), CC18 madelon fold 0 train (2340 x 500),
trunk 20000 x 300, probe data. Log: `ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_design/stage_m_mac_checks/`.

- Probe: `fwd_keep0`. Under BLK4_REVREM, nnz = 3, 6, 7, 10, 11 differ from S-lib, as recorded for icx.
- Self-test: 122 of 122 PASS (14 kernels x 4 associations x 2 arenas, 4 reference cross-checks, 6 job splits incl. P = 512 -> 47 jobs).
- V5 count mode vs pre-analysis: 28 of 28 PASS (F = 28, 512, 1152, 2000 at sqrt(F)).
- V1: 2.50e9 projected values compared bitwise with S-lib, 0 mismatches. V2: 292,333 condition comparisons vs S-copy,
  0 mismatches (9,049 histogram-node arm rows, 29,729 float-tie reruns, 95 fallback rows).
- V4 routing self-check on all 6 banks. The 2M-row bank's bins above 4096 rows overflow their cap (e.g. bin 24: 250
  seen, 45 kept) and the range check never fires. Trunk value hash equals the harness's.
- Real data at full size: HIGGS 11M bank rebuilt with the fixed reservoir under `MallocPreScribble=1 MallocScribble=1`
  (exit 0, 1632 nodes). Earlier, with the old reservoir (1660 nodes, routing check passed), Level B with
  S-lib, S-lib-seq, S-copy, S-sorted, F-anchor, F-batch(P), T-tile(auto) at 8 threads: V1 2.20e9 values and V2 24,900
  comparisons, 0 mismatches (2,240 histogram-node arm rows, 1,035 reruns).
- Flag guards: 27 of 27 rejected with exit 2. 17 timing cells (incl. bridge cold, self_warm and root_all) pass V1 and V2.
- Every bank keeps its tree root outside the reservoir (`root_kept=1` in all 6 `.meta`), and root_all runs the depth-1
  node. HIGGS 11M bank rebuilt: 1633 nodes, bin 46 holds the root (11,000,000 rows) and node 3, root_all reads n = 11,000,000.
- Launcher stub tests: 11 of 11 (shutdown only with behavior `stop`, any stage exit code incl. failed preflight/build,
  not on `terminate`, aws or IMDS failure, `--no_shutdown` honoured, bad args exit 2).
- Preflight stub scenarios of the re-verification (A to H, Linux paths and commands stubbed): A, B, C, H pass. D (no
  perf), E (perf wrapper without linux-tools), F (perf access limited), G1 to G4 exit 3 with the summary. A missing
  dataset CSV exits 3. Bridge reference case B5 gives the self-warm ratio 2.6.
- Bridge, prediction, pick and counter scripts ran end to end on test data (numbers meaningless). The verifier's property
  tests, rerun on the fixed scripts, give the raw-share gate verdicts of its own reference implementation.
- Dry run of `quick` on full HIGGS (6 threads, fake perf, no build or preflight, 16 min): S0, S1 (V5 0 FAIL, fixed
  reservoir), S2a with three bridge passes and closure, bridge FAIL on the Mac as before, diagnostics ran, both Level B
  cells passed V1 and V2, s3 marked every output "BRIDGE FAILED", exit 4 as designed. Mac timings do not count.

Not checkable on the Mac: the BLK4_REVREM association of the box's S-lib (the probe decides it on the box), timings,
perf events, NUMA and THP.
