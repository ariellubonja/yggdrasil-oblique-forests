#!/usr/bin/env python3
"""Per-sample cycle budget of the histogram Assign loop from fine-EP chrono logs + perf stat + BIN_STATS counts.
Usage: analyze_chrono_v2.py x86/chrono_logs ../2026-12-11_ew_vs_vec_binning_cycle_breakdown/x86/bin_stats.txt > chrono_cycles.csv
cycles = scope thread-seconds * (perf cycles / perf task-clock), per sample-projection (BIN_STATS samples, 48 trees).
Scopes: SortInitBuckets = timing-only null pass, SortFeatures = lookup pass, SortScanSplits = update pass."""
import re, sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2026-12-11_ew_timing_verification"))
from parse_chrono import parse
logdir, statsf = sys.argv[1], sys.argv[2]
samples = {}  # (cell, family) -> sample-projections for 48 trees
for line in open(statsf):
    m = re.match(r"(\S+) d(\S+) stats_(v\d):(\w+) BIN_STATS samples (\d+) same_bin_as_prev (\d+) neg (\d+) calls (\d+)", line)
    if m: samples[(f"{m[1]}_d{m[2]}", "R" if m[4] == "R" else m[3])] = int(m[5])
K = ["NodeTrain", "ProjEval", "HistoPath", "HistogramSetup", "MinMaxNumerical", "AssignSamplesToHistogram", "SortInitBuckets",
     "SortFeatures", "SortScanSplits", "EntropyTableSetup", "SplitExamplesInPlace"]
print("cell,threads,arm,train_s,GHz,ipc,sample_proj," + ",".join(k + "_s" for k in K) +
      ",assign_cyc,null_pass_cyc,lookup_pass_cyc,update_pass_cyc,minmax_cyc,nodetrain_cyc")
for p in sorted(glob.glob(os.path.join(logdir, "*.log"))):
    n = os.path.basename(p)[:-4]
    m = re.match(r"(\w+_d-?\d+)_b\d+_t(\d+)_(.*)_(R|EW)$", n)
    cell, thr, binname, typ = m[1], int(m[2]), m[3], m[4]
    fam = "R" if typ == "R" else "v2"  # every EW arm here is in the stock EW (v2) model family
    train, calls, per = parse(p)
    tot = {k: sum(per[d].get(k, 0) for d in per) for k in K}
    pf = open(p[:-4] + ".perf").read().replace(",", "")
    g = lambda ev: float(re.search(r"([\d.]+)\s+(?:msec )?" + ev, pf).group(1))
    cyc, ins, tc = g("cycles"), g("instructions"), g("task-clock")
    ghz = cyc / (tc * 1e6)
    trees = int(re.search(r"num_trees=(\d+)", pf).group(1))
    sp = samples.get((cell, fam), 0) * trees / 48
    c = lambda k: tot[k] * 1e9 / sp * ghz if sp else float("nan")
    print(f"{cell},{thr},{binname}:{typ},{train},{ghz:.3f},{ins/cyc:.2f},{int(sp)}," + ",".join(f"{tot[k]:.3f}" for k in K) +
          f",{c('AssignSamplesToHistogram'):.2f},{c('SortInitBuckets'):.2f},{c('SortFeatures'):.2f},{c('SortScanSplits'):.2f},"
          f"{c('MinMaxNumerical'):.2f},{c('NodeTrain'):.1f}")
