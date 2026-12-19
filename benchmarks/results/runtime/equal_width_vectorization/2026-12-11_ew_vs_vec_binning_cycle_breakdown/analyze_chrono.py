#!/usr/bin/env python3
"""Per-sample cycle budget of the histogram Assign loop from fine-EP chrono logs + perf stat + BIN_STATS counts.
Usage: analyze_chrono.py x86/chrono_logs x86/bin_stats.txt > chrono_cycles.csv
cycles = scope thread-seconds * (perf cycles / perf task-clock), per sample-projection (BIN_STATS samples, 48 trees)."""
import re, sys, os, glob, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2026-12-11_ew_timing_verification"))
from parse_chrono import parse
logdir, statsf = sys.argv[1], sys.argv[2]
samples = {}  # (cell, family) -> sample-projections for 48 trees
for line in open(statsf):
    m = re.match(r"(\S+) d(\S+) stats_(v\d):(\w+) BIN_STATS samples (\d+) same_bin_as_prev (\d+) neg (\d+) calls (\d+)", line)
    if m: samples[(f"{m[1]}_d{m[2]}", "R" if m[4] == "R" else m[3])] = int(m[5])
K = ["NodeTrain", "ProjEval", "HistoPath", "HistogramSetup", "AssignSamplesToHistogram", "SortFeatures", "SortScanSplits",
     "EntropyTableSetup", "SplitExamplesInPlace"]
print("cell,threads,arm,train_s,GHz,ipc,br_miss_per_sample,L1miss_per_sample,sample_proj," + ",".join(k + "_s" for k in K) +
      ",assign_ns,assign_cyc,lookup_pass_cyc,update_pass_cyc,nodetrain_cyc")
for p in sorted(glob.glob(os.path.join(logdir, "*.log"))):
    n = os.path.basename(p)[:-4]
    m = re.match(r"(\w+_d-?\d+)_b\d+_t(\d+)_(.*)_(R|EW)$", n)
    cell, thr, binname, typ = m[1], int(m[2]), m[3], m[4]
    fam = "R" if typ == "R" else ("v3" if "v3" in binname else "v2")  # stock EW == v2 models
    train, calls, per = parse(p)
    tot = {k: sum(per[d].get(k, 0) for d in per) for k in K}
    pf = open(p[:-4] + ".perf").read().replace(",", "")
    g = lambda ev: float(re.search(r"([\d.]+)\s+(?:msec )?" + ev, pf).group(1))
    cyc, ins, tc = g("cycles"), g("instructions"), g("task-clock")
    ghz = cyc / (tc * 1e6)
    trees = int(re.search(r"num_trees=(\d+)", pf).group(1))
    sp = samples.get((cell, fam), 0) * trees / 48
    per_s = lambda s: (s * 1e9 / sp) if sp else float("nan")
    a = tot["AssignSamplesToHistogram"]
    print(f"{cell},{thr},{binname}:{typ},{train},{ghz:.3f},{ins/cyc:.2f},{g('branch-misses')/sp if sp else 0:.3f},"
          f"{g('L1-dcache-load-misses')/sp if sp else 0:.3f},{int(sp)}," + ",".join(f"{tot[k]:.3f}" for k in K) +
          f",{per_s(a):.2f},{per_s(a)*ghz:.1f},{per_s(tot['SortFeatures'])*ghz:.1f},{per_s(tot['SortScanSplits'])*ghz:.1f},{per_s(tot['NodeTrain'])*ghz:.1f}")
