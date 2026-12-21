# SPO-RF roofline on YouTube-8M, unlimited depth: DFS vs BFS vs DW1 (2026-12-18, ariel-ydf-2 + ariel-ydf-3)

YouTube-8M video-level train CSV (3,888,919 rows x 1152, label `class`), 48 trees, `--tree_depth=-1`, 48 threads,
P = ceil(sqrt F), Vec. Dynamic Random Histogram 256-bin AVX-512, threshold 1000. Fork `origin/main` 6f35ce98, frame-pointer
builds (`FRAMEPTR=1`), Advisor roofline with call stacks (`STACKS=1`), one cell at a time per box.

| Arm | Build | Survey training (s) | FLOP-pass training (s) |
|---|---|---|---|
| `fork_dyn256` (DFS reference) | default | 80.0 | 893 |
| `fork_dyn256_bfs` | `--config=bfs_only` | 83.4 | 920 |
| `fork_dyn256_dw1` | `--config=dw1_colwalk_control` (the original "dw1") | 88.1 | 651 |
| `fork_dyn256_dw1sr` | `--config=depthwise_1_pass`, `DW1_HOT_MIN_ROWS=0 DW1_HOT_MIN_SHARE=0` (= old `dw1_shared_rows`) | 246.3 | 1464 |

Survey CSV load was 441 s (cold page cache after box start), not part of training.

Figure `roofline_rf_youtube8m_depthmax_bfs_dw1_advisor_functions.pdf`: XMIN=-2 (DW1 kernel at AI ~0.1 needs it), YMAX=log10(7900),
`PANEL_ARGS="--collapse --min-pct 1 --target-pct 90 --labels --legend --colour-ths 5,20 --kernel-xy loops"`.
`--kernel-xy loops`: every kernel dot is placed from Advisor's flat loop metrics (`functions.csv`: ops / time, ops / bytes over the
kernel function's own loops), in all four panels. Reason (measured): in the DW1 builds the call-tree totals (HTML and top-down)
keep only 0.0-0.7 % of `ApplyProjectionsDepthwise1Pass`'s loop ops and 17-18 % of the histogram finder's, so tree dots fall off
the chart or move identical code. Callee ops are not in a function's own loops. Legend times still come from the top-down report.

## What it shows for DW1 (measured, Advisor loop report `*.functions.csv`, kernel function's own loops)

| Kernel | CPU-s | Multiply-adds (G) | Memory bytes (GB) | CPU ns per multiply-add |
|---|---|---|---|---|
| Stock `Evaluate`, DFS, all levels | 1,765 | 221.9 | 3,828 | 7.96 |
| Stock `Evaluate`, BFS, all levels | 1,876 | 222.1 | 3,832 | 8.44 |
| Stock `Evaluate`, root level only (DW1 builds, depth floor 2) | 8.8 | 11.1 | 191 | 0.79 |
| Stock `Evaluate`, BFS, levels below the root (all minus root) | 1,867 | 211.0 | 3,641 | 8.85 |
| DW1 colwalk control (`:443` gather loop 2,002 s) | 2,029 | 210.1 | 3,606 | 9.66 |
| DW1 shared rows (`:385` bag scan 8,128 s, `:401` slab scatter 967 s) | 9,120 | 210.1 | 102,444 | 43.4 |

Multiply-adds = FLOP / 2. Every arm does the same useful work at ~17 B per multiply-add. The colwalk control moves 13 % fewer
bytes per CPU-s than BFS stock (1,777 vs 2,043 MB). Shared rows adds a bag scan (2 loads + a branch per touched column x bag row,
skipped when the row's node does not use the column): 26.7x the bytes and 36x the integer ops of BFS stock (9,250 vs 258 G).
System rate vs the DRAM roof (241 GB/s): stock 92-99 GB/s, colwalk 77 GB/s, shared-rows scan 549 GB/s.
