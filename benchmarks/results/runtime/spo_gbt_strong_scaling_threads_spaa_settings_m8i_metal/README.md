# SPO-GBT strong scaling over threads, SPAA settings, cap removed + parallel predictions, m8i.metal-96xl

Box: ariel-ydf-1 (i-0f90f7764082bf21a), m8i.metal-96xl, SMT off (192 cores), turbo on. Code origin/main 3db9a005
(45d4763e parallel UpdatePredictions + cd71c26a oblique jobs = min(T, P)), built on the box in worktree ~/ydf_gbtcap.
300 trees, depth 6, min_examples 5, seed 1, SPAA settings (exponent 0.5, max 1000, density 1.5, BINARY, Dynamic Random
Histogram 64, threshold 250), validation 0, no early stopping. numactl-pinned to the first ceil(T/32) nodes. One run per cell.
Script sweep.sh. Raw box/sweep.csv, box/*.log/.err, box/params_*.txt. All 33 cells exit 0.
Run 2026-12-14 19:18 to 00:04 UTC. About $87 on-demand (4.3 h box time).
Incident: the CloudWatch idle alarm (CPU <= 1 % for 12 x 5 min over 192 vCPUs, readings rounded to ~1 %) stopped the box
at 21:42 UTC, 2 min after HIGGS T=1 finished. No cell lost. Remaining cells ran with order ..., 8, 2, 4, 1.
Efficiency reviews: pre-launch, 20 min, 1 h, 3 h. None qualified (parallel boxes ~2 h sooner for ~$35 more, skipped: setup,
off-limits boxes, one curve per machine).

## train_s (speedup over T=1)

| threads | 1 | 2 | 4 | 8 | 16 | 32 | 48 | 64 | 96 | 128 | 192 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SUSY (P=5) | 453 | 298 | 230 | 179 | 173 | 172 | 168 | 167 | 167 | 169 | 170 |
| speedup | 1.00 | 1.52 | 1.97 | 2.54 | 2.62 | 2.63 | 2.70 | 2.71 | 2.72 | 2.68 | 2.66 |
| HIGGS (P=6) | 1245 | 759 | 593 | 445 | 434 | 423 | 415 | 418 | 425 | 454 | 447 |
| speedup | 1.00 | 1.64 | 2.10 | 2.80 | 2.87 | 2.95 | 3.00 | 2.98 | 2.93 | 2.74 | 2.78 |
| YouTube-8M (P=34) | 1734 | 937 | 564 | 384 | 299 | 261 | 214 | 216 | 220 | 243 | 248 |
| speedup | 1.00 | 1.85 | 3.07 | 4.51 | 5.81 | 6.65 | 8.12 | 8.03 | 7.90 | 7.14 | 7.00 |

## Findings (measured)
- Plateau sets in near T = P: SUSY and HIGGS flat from T = 8, YouTube-8M from T = 48. CPU use at the plateau is 3.0-3.7
  cores (user_s / wall_s) for SUSY and HIGGS.
- Reference before both changes: SUSY 48 threads 353.7 s on ydf-2 (m7i, port b42ee0e2, ariel_notes/results/2026-12-12_spo_gbt_runtime_breakdown_susy_epsilon/).
  Now 167.9 s (different machine).
- Speedup drops slightly past 96 threads (second socket): HIGGS 3.00 -> 2.78, YouTube-8M 8.12 -> 7.00.

## Open (untested)
- What limits SUSY/HIGGS to ~3x: hypothesis, the serial per-node work outside the 5-6 oblique jobs (partition, leaf
  values, label stats). Test: coarse-chrono breakdown at T=1 vs T=48.

**INVALID (2026-12-18):** exponent 0.5 instead of P = F. Superseded by `../spo_gbt_strong_scaling_threads_p_equals_f_uncapped_vs_upstream_job_cap_m8i_metal/`.
