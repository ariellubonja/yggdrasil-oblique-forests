# SPO-GBT strong scaling at P = F, uncapped vs upstream oblique job cap (2026-12-18)

Replaces `../spo_gbt_strong_scaling_threads_spaa_settings_m8i_metal/` (2026-12-14), which ran exponent 0.5 by mistake
(SPO-GBT always runs P = F, CLAUDE.md 2026-12-18).

- **Arm:** `spo_gbt_rand_vec_fullproj` (exponent 1, max INT_MAX, density 1.5, BINARY, 64-bin random histogram, depth 6,
  min_examples 5, 300 trees, no early stopping, seed 1), via `run_speedup_map.py`. P = F: HIGGS 28, SUSY 18, YouTube-8M 1152 (uncapped).
- **Uncapped:** binary at `6f35ce98` (jobs = min(T, P), parallel UpdatePredictions).
- **Upstream cap:** `6f35ce98` with `cd71c26a` reverted (jobs = min(T, ceil(P/10)): HIGGS 3, SUSY 2), diff in
  `upstream_job_cap_ariel_ydf_4/upstream_cap_revert.diff`. T = 1, 2 run the same jobs as uncapped, so they were not rerun.
  The sweep ran T = 4..32 and continued only while each step was >= 5 % faster (user, 2026-12-18). Both stopped at 32.
- **Machines:** m8i.metal-96xl, SMT off (192 cores, 6 NUMA nodes), turbo on, apt timers masked, one cell at a time, pinned with
  numactl to the first ceil(T/32) nodes (cpu + mem). ariel-ydf-1 (i-0f90f7764082bf21a): uncapped HIGGS, SUSY, YouTube-8M T = 1, 2.
  ariel-ydf-4 (i-07de26fdf094924be): capped run, YouTube-8M T = 4..192, and calibration cells. Moves between boxes came from the
  efficiency reviews. Cross-box calibration (uncapped HIGGS): T = 192 590 s (ydf-1 rerun) vs 595 s (ydf-4), T = 32 575 vs 558 s.
- **YouTube-8M T <= 48 ran 30 trees,** shown x10 below. Check at T = 48: 30 trees x10 = 1816 s vs 300 trees 1899 s (-4.4 %).
- **Scripts:** `benchmarks/src/spaa27_experiments/run_gbt_strong_scaling_{fullproj,fullproj_upstream_cap,followup}.sh`,
  cells `cells_gbt_strong_scaling_fullproj_*.json`. `summary.csv` has every row.
- **Incidents:** ariel-ydf-1's idle alarm stopped the box during HIGGS T = 1 (1 busy core of 192 reads 0.0 % CPU, so a lower
  threshold cannot help). Its stop action was paused with the user's OK for the 1-thread cells, then restored. HIGGS T = 192's first
  run overlapped an idle bazel server (583 s, rerun 590 s). Capped HIGGS T = 4 overlapped a `find` (1651 s, rerun 1654 s).

## train_s (s)

| T | HIGGS | HIGGS capped | SUSY | SUSY capped | YouTube-8M |
|---|---|---|---|---|---|
| 1 | 3984 | = | 1118 | = | 51992 (x10) |
| 2 | 2210 | = | 635 | = | 26414 (x10) |
| 4 | 1318 | 1651 | 410 | 609 | 13978 (x10) |
| 8 | 935 | 1631 | 304 | 596 | 7636 (x10) |
| 16 | 666 | 1608 | 251 | 589 | 4287 (x10) |
| 32 | 575 | 1614 | 205 | 584 | 2650 (x10) |
| 48 | 542 | | 197 | | 1899 (1816 x10) |
| 64 | 549 | | 200 | | 1593 |
| 96 | 535 | | 195 | | 1187 |
| 128 | 626 | | 241 | | 1917 |
| 192 | 590 | | 203 | | 1072 |

Speedup vs T = 1 at best T: HIGGS 7.4x (T = 96), SUSY 5.7x (T = 96), YouTube-8M 48.5x (T = 192). The upstream cap stops HIGGS at
2.5x and SUSY at 1.9x. All three datasets are slower at T = 128 (4 nodes, 3 + 1 across sockets) than at 96. For YouTube-8M the
2026-12-12 Fable study traced this to first-touch placement. HIGGS/SUSY: hypothesis, untested.
