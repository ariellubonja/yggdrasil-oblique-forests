# Vectorized SPO-GBT Equal Width for tab:train-time-gbt-depth6, 2026-12-30

42 cells (21 datasets, 64 / 256 bins, 300 trees, depth 6, 48 threads, P = F, seed 1), one timing each, m7i.metal-24xl, SMT off.
Code: `commit.txt` + the three patches, built on each box (`setup_box.sh`). Trees byte-identical to plain Equal Width on trunk 150k x 4096, Shifts and
Epsilon (60 trees, both bin counts). Highway kernel used in 42 of 42 logs. Calibration cell within 1.5 % of the recorded time on every box.

Time / Vec. Random recorded in the table (old loop): geomean 0.834 (64 bins, 0.65 to 0.96), 0.774 (256 bins, 0.55 to 0.91), below 1 in 42 of 42.
Unequal: this build has the split loop, those Vec. Random rows do not. `loop_smoke_60trees/`: the loop alone cuts GBT Vec. Random by 9 % (64) and
13 % (256) on 4 datasets, 26 % on trunk 15k x 1.6M at 256 bins. Vec. Random rows of the 10 wide trunks are from October, older code.
