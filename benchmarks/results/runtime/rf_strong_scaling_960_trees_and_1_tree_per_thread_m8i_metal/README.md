# SPO-RF strong scaling: 960 trees at 48-192 threads, and 1 tree per thread at 1-8 threads, m8i.metal-96xl

Box: ariel-ydf-1 (i-0f90f7764082bf21a), m8i.metal-96xl, SMT off (192), turbo on. Binary bin_top (origin/main e242fa9d, the
weak sweep's, RF unchanged through 3db9a005). SPAA settings, full depth, min_examples 1, Dynamic Random Histogram 64,
threshold 250, seed 1, stock glibc. Script rf_strong.sh. Raw box/rf_strong.csv, logs, per-node MemUsed (*.nodemem_gb).
Run 2026-12-15 00:17 to 02:47 UTC, all 24 cells exit 0, no low-memory kill. About $53 on-demand.
Part A: CPUs bound to the first ceil(T/32) nodes, memory unbound (960 HIGGS trees ~1 TB exceed 2 nodes; spill measured
in nodemem). T=192 is the weak sweep's 960-tree cell (2026-12-11, same binary/args, CPU+memory on all 6 nodes).
Part B: trees = threads, CPUs and memory on node 0. Memory compacted before every cell.
Efficiency reviews: pre-launch, 20 min, 1 h. None qualified.

## Part A: 960 trees, train_s (speedup over 48 threads, ideal in header)

| threads (ideal) | 48 (1) | 64 (1.33) | 96 (2) | 128 (2.67) | 192 (4) |
|---|---|---|---|---|---|
| HIGGS | 965.1 | 753.6 (1.28) | 553.2 (1.74) | 546.8 (1.76) | 537.9 (1.79) |
| SUSY | 274.7 | 213.4 (1.29) | 152.9 (1.80) | 147.6 (1.86) | 155.2 (1.77) |
| YouTube-8M | 1357.1 | 1070.6 (1.27) | 748.8 (1.81) | 667.2 (2.03) | 443.9 (3.06) |

## Part B: trees = threads, train_s (efficiency T1 / T)

| threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| HIGGS | 38.7 | 39.6 (0.98) | 41.3 (0.94) | 43.9 (0.88) |
| SUSY | 12.5 | 12.6 (0.99) | 12.9 (0.96) | 13.2 (0.95) |
| YouTube-8M | 54.2 | 53.6 (1.01) | 56.0 (0.97) | 57.1 (0.95) |

## Findings
- Within one socket (48 to 96 threads) all three scale at 87-91 % of ideal (measured).
- Past 96 threads HIGGS and SUSY stop scaling, YouTube-8M keeps going (3.06x of 4x at 192). Consistent with the measured
  glibc arena mprotect serialization on HIGGS/SUSY (2026-12-14_higgs_susy_rf_192_thread_idle_cpu_page_fault_contention_m8i_metal):
  with trim off, HIGGS T=192 960 trees took 329 s instead of 532 s. Not rerun here (stock glibc kept).
- YouTube-8M T=128 is the placement-sensitive cell (2026-12-12 inversion study).
