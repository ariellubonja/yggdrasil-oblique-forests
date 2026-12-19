#!/usr/bin/env python3
"""ProjEval vs thread count, vec Random vs blk512 EW, with DRAM traffic from uncore IMC CAS counts.
Usage: analyze_projeval_thread_sweep.py x86/sweep > x86/sweep_summary.csv
ns = scope thread-seconds / sample-projections (trees = threads). GB/s = traffic in the last train_s seconds of the run / train_s."""
import sys, os, glob, re, statistics as st
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2026-12-11_ew_timing_verification"))
from parse_chrono import parse
SP48 = 9936000000  # sample-projections of 48 trees, trunk512 d10 (bin_stats.txt, same for R and EW)
K = ["NodeTrain", "ProjEval", "MinMaxNumerical", "AssignSamplesToHistogram", "EntropyTableSetup", "SplitExamplesInPlace"]
rows = {}
for p in sorted(glob.glob(os.path.join(sys.argv[1], "t*", "r*", "*.log"))):
    m = re.search(r"/t(\d+)/r(\d+)/.*_(f_\w+)_(R|EW)\.log$", p)
    thr, rep, arm = int(m[1]), int(m[2]), m[3] + ":" + m[4]
    train, calls, per = parse(p)
    sp = SP48 * thr / 48
    v = {k: sum(per[d].get(k, 0) for d in per) * 1e9 / sp for k in K}
    v["train_s"] = float(train)
    rd, wr = {}, {}
    for line in open(p[:-4] + ".imc"):
        f = line.strip().split(",")
        if len(f) < 4 or line.startswith("#"): continue
        try: t, val = float(f[0]), float(f[1])
        except ValueError: continue
        (rd if "read" in f[3] else wr).setdefault(t, 0.0)
        if "read" in f[3]: rd[t] += val
        else: wr[t] += val
    # DRAM traffic over the training window = last train_s seconds of the run (partial intervals pro-rated).
    T = max(rd); t0 = T - v["train_s"]; prev = 0.0; rsum = wsum = 0.0
    for t in sorted(rd):
        frac = max(0.0, min(t, T) - max(prev, t0)) / (t - prev) if t > prev else 0.0
        rsum += rd[t] * frac; wsum += wr.get(t, 0.0) * frac; prev = t
    v["rd_GBps"] = rsum / 1024 / v["train_s"]; v["wr_GBps"] = wsum / 1024 / v["train_s"]
    v["rd_B_per_sample"] = rsum * 2**20 / sp; v["run_s"] = T
    rows.setdefault((thr, arm), []).append(v)
cols = K + ["train_s", "run_s", "rd_GBps", "wr_GBps", "rd_B_per_sample"]
print("threads,arm,reps," + ",".join(cols))
for (thr, arm), vs in sorted(rows.items()):
    print(f"{thr},{arm},{len(vs)}," + ",".join(f"{st.median(v[c] for v in vs):.3f}" for c in cols))
