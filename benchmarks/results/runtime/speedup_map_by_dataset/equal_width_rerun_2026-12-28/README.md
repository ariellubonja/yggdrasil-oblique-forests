# SPO-RF Equal Width rerun with the inlined lookup, 2026-12-28

Replaces the 252 Equal Width cells of tab:train-time-by-depth (21 datasets, 6 depths, 64 / 256 bins, 240 trees, 48 threads, seed 1).
The 2026-12-10 rows were slowed by the fork's own `HistogramBinner::Index` call, fixed in `bf07d481`.

- Code: origin/main `0b540b48b` + revert of `5e42cd20`, icx 2025.2.1, built on each box (`setup_box.sh`). Flags equal to the old rows (checked by
  `merge_equal_width_rerun_2026_12_28.py`, only the binary path differs).
- Boxes: m7i.metal-24xl, SMT off, turbo on, one cell at a time. Trunks on `ariel-spaa-ew-{2,4,6,7,8,9,10}`, ClimSim and Shifts on `ew-3`, the rest
  on `ariel-ydf-3`. `calibration/`: one recorded Exact cell per box, -5.9 % .. +0.9 % vs recorded.
- 252 of 252 OK. About 16 box-hours, about $80 on demand.

| Geomean over 126 cells | 64 bins | 256 bins |
|---|---|---|
| speedup, new vs old Equal Width | 1.31x (1.18 to 1.67) | 1.26x (1.10 to 1.69) |
| Equal Width time / Vec. Random | 1.04 (0.95 to 1.18, EW faster in 18) | 1.01 (0.91 to 1.22, EW faster in 45) |
| Equal Width time / Vec. Dynamic | 1.13 (0.95 to 1.38, EW faster in 1) | 1.33 (1.00 to 2.08, EW faster in 2) |

Limits: single timing per cell. The other columns are the September runs, and today's boxes ran up to 6 % faster on the calibration cell, so
differences of a few percent between Equal Width and Vec. Random are not resolved. `retime_outlier_ew10.csv`: trunk 1.5M x 4096, 256 bins, full
depth took 487 s on ew-10 vs 517 s on ew-8. The table keeps 517 s, the planned run.

`superseded_speedup_map_rows.csv` = the replaced rows. Raw logs: `ariel_notes/results/2026-12-28_spaa_spo_rf_equal_width_rerun_inlined_lookup_train_time_by_depth/`.
