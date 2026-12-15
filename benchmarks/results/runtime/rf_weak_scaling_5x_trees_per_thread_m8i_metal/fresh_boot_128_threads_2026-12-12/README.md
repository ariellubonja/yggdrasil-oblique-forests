# NUMA placement check for the weak-scaling 128-thread cells, m8i.metal-96xl

Box: ariel-ydf-1 (i-0f90f7764082bf21a), m8i.metal-96xl, fresh boot, SMT turned off (192), turbo on, apt timers masked.
Binary ~/spo_vs_gbt/bin_top/default (origin/main e242fa9d, built 2026-12-11). Same SPAA args as the weak sweep
(`2026-12-11_rf_weak_scaling_5x_trees_per_thread_higgs_susy_youtube8m_m8i_metal_pinned/weak.sh`).
Scripts: numa_probe.sh (3 arms, numastat -p every 15 s), rerun.sh. Run 22:03 to 22:55 UTC 2026-12-12. All exit 0. About $20.
Raw: box/numa_probe.csv, box/rerun.csv, box/*.numa (per-node RSS samples), box/*.log/.err.

## HIGGS, 128 threads, 640 trees

| arm | cpu nodes | memory | train_s fresh | train_s in 2026-12-11 sweep |
|---|---|---|---|---|
| 96/32 | 0,1,2,3 | membind | 391.3 | 470.6 |
| 64/64 | 0,1,3,4 | membind | 403.2 | 377.1 (socket test) |
| 96/32 | 0,1,2,3 | interleave | 455.7 | - |

Per-node RSS stays balanced across the bound nodes in both membind arms (numastat, box/*.numa).
So the 96/32 vs 64/64 gap seen on 2026-12-11 does not reproduce. Interleave is 16 % slower than membind.

## Reruns of sweep cells

| cell | fresh | sweep | fresh / sweep |
|---|---|---|---|
| HIGGS T=96 | 273.2 | 277.9 | 0.98 |
| YT8M T=128 | 488.3 | 552.3 | 0.88 |
| YT8M T=192 | 459.4 | 443.9 | 1.03 |

The sweep's T=128 cells ran 12 to 17 % slower than on a fresh boot. Other cells reproduce within 3 %.
Why the sweep's T=128 cells were slow: hypothesis, untested (box state left by the preceding large runs).
YT8M T=128 stays slower than T=192 on a fresh boot (488 vs 459 s): unexplained, untested.
