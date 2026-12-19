#!/usr/bin/env python3
"""Median end-to-end train_s per arm and ratio to vec (default:R). Usage: analyze_timing.py x86/timing.csv"""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); d["cell"] = d.dataset + "_d" + d.max_depth.astype(str)
m = d.pivot_table(index="arm", columns="cell", values="train_s", aggfunc="median")
sp = d.pivot_table(index="arm", columns="cell", values="train_s", aggfunc=lambda x: (x.max() - x.min()) / x.median())
order = [a for a in ["default:R", "inl_v2:R", "ew_v2:EW", "inl_v2:EW", "ew_v3:EW", "inl_v3:EW", "2p_v2:R", "2p_v2:EW", "2p_v3:EW", "simd2p_v2:EW",
         "lean_v2:R", "lean_v2:EW", "lean_v3:EW", "lean2p_v2:R", "lean2p_v2:EW", "lean2p_v3:EW", "simdlean2p_v2:EW", "lean2_v2:R", "splith_v2:R"] if a in m.index]
pd.set_option("display.width", 250)
print("median train_s (240 trees, 48 threads, 64 bins)\n", m.loc[order].round(3).to_string())
print("\nratio to default:R (vec, paper binary); < 1 is faster\n", (m.loc[order] / m.loc["default:R"]).round(3).to_string())
print("\nspread (max-min)/median\n", sp.loc[order].round(3).to_string())
