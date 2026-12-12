# RF weak scaling, trees = 5 x threads, m8i.metal-96xl, NUMA-pinned

Box: ariel-ydf-1 (i-0f90f7764082bf21a), retyped to m8i.metal-96xl (2 sockets x 96 cores, 6 NUMA nodes x 32 cores).
Name tag stayed ariel-ydf-1. SMT off (nproc 192), turbo on. Binary built on the box at origin/main e242fa9d.
SPAA settings: exponent 0.5, max 1000, density 1.5, Dynamic Random Histogram 64 bins, threshold 250, seed 1.
Pinning: `numactl --cpunodebind=N --membind=N`, N = first ceil(T/32) nodes. Scripts: weak.sh, socket_test.sh.
Run 2026-12-11 16:50 to 19:27 UTC. All 35 runs exit 0. Box stopped 19:51 UTC. Cost about $70 on-demand.
Raw: box/weak/weak.csv, box/weak/socket_test.csv, box/weak/*.log/.err, box/weak/numa_distances.txt.

## train_s (efficiency = T1 / T)

| T | trees | nodes | HIGGS | SUSY | YT8M |
|---|---|---|---|---|---|
| 1 | 5 | 0 | 197.1 | 61.4 | 275.5 |
| 2 | 10 | 0 | 201.1 | 62.2 | 272.5 |
| 4 | 20 | 0 | 204.9 | 62.8 | 283.5 |
| 8 | 40 | 0 | 213.7 | 64.7 | 286.8 |
| 16 | 80 | 0 | 223.3 | 67.6 | 303.5 |
| 32 | 160 | 0 | 245.8 | 72.4 | 356.3 |
| 48 | 240 | 0,1 | 249.3 | 71.8 | 347.3 |
| 64 | 320 | 0,1 | 261.2 | 75.0 | 356.5 |
| 96 | 480 | 0-2 | 277.9 (0.71) | 81.3 (0.76) | 367.4 (0.75) |
| 128 | 640 | 0-3 | 470.6 (0.42) | 115.0 (0.53) | 552.3 (0.50) |
| 192 | 960 | 0-5 | 537.9 (0.37) | 155.2 (0.40) | 443.9 (0.62) |

Peak RSS at T=192: HIGGS 1.02 TB, SUSY 394 GB, YT8M 146 GB.

## Socket test (HIGGS)

| T | nodes | split per socket | train_s |
|---|---|---|---|
| 64 | 0,1 | 64 / 0 | 261.2 |
| 64 | 0,3 | 32 / 32 | 314.2 |
| 128 | 0,1,2,3 | 96 / 32 | 470.6 |
| 128 | 0,1,3,4 | 64 / 64 | 377.1 |

Measured: spanning both sockets costs 20 % at T=64. At T=128 the balanced 64/64 split is 20 % faster than 96/32.
So the T=128 jump in the main sweep is mostly the lopsided placement, not socket crossing alone.
Why the lopsided split is worse: hypothesis, untested (memory placement under --membind, where the dataset pages land).
Test: record per-node memory with `numastat -p` during a 96/32 and a 64/64 run.
YT8M T=128 (552 s) is slower than T=192 (444 s), consistent with the same placement effect.
