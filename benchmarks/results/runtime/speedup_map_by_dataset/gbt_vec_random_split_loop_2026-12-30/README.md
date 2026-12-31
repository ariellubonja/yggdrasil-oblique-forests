# SPO-GBT Vec. Random with the split loop, 2026-12-30/31

42 cells of tab:train-time-gbt-depth6 (21 datasets, 64 / 256 bins, 300 trees, depth 6, 48 threads, P = F, seed 1), one timing each, on the
same box as the Equal Width cell of that dataset. Also feed tab:train-time-natural, fig:overall and fig:speedup-heatmap (Overleaf 94ee52c).
Code: binary of `../gbt_equal_width_2026-12-30/` (`0b540b48b` + its three patches). The split loop finds the bins of 512 samples, then updates.
Trees byte-identical to the old loop on trunk 150k x 4096, Shifts and Epsilon (60 trees, both bin counts). 42 of 42 OK.
Calibration cell -1.1 % .. +0.7 % vs recorded. `superseded_speedup_map_rows.csv` = the old-loop rows.

| Geomean time ratio, 21 datasets each | 64 bins | 256 bins |
|---|---|---|
| new / old recorded Vec. Random | 0.920 | 0.851 |
| vectorized Equal Width / Vec. Random, both split loop | 0.907 (faster in 21) | 0.910 (faster in 21) |

Limits: Exact and scalar rows are unchanged. For the 10 trunks with F >= 4096 they, and the old Vec. Random rows, are from October on older code, so
part of new / old there may not be the loop. On trunk 15k x 1.6M (256 bins) the same-day gain over the first 60 trees is 26 %, recorded full-run gain 37 %.

SPO-RF was not rerun (user decision): `rf_depth6_split_vs_paper_loop/`, 19 datasets, same-day pairs at depth 6, gains 4 % (64 bins) and 6 % (256).
