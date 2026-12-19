#!/usr/bin/env python3
"""One line per fine-EP chrono log: nodes, row-visits, scope sums (thread-seconds). Usage: summarize_chrono.py logs..."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_chrono import parse
K = ["NodeTrain", "ProjEval", "HistoPath", "HistogramSetup", "AssignSamplesToHistogram", "HistogramSuffixSum",
     "SelectBestThresholdHistogram", "EntropyTableSetup", "SplitExamplesInPlace", "SetLeafValue"]
print("log,train_s,nodes,row_visits_split_nodes,hist_calls," + ",".join(K) + ",assign_share_of_NodeTrain,assign_ns_per_row_proj_root")
for p in sys.argv[1:]:
    train, calls, per = parse(p)
    tot = {k: sum(per[d].get(k, 0) for d in per) for k in K}
    nodes = int(sum(per[d]["nodes"] for d in per))
    # rows at depths that were actually split (NodeTrain > 0 work)
    rows = int(sum(per[d]["samples"] for d in per if per[d].get("HistoPath", 0) > 0))
    root = per.get(1, {})
    nproj = calls.get("AssignSamplesToHist", 0)
    # root: samples at depth 1 summed over trees; projections per node = P (unknown here) -> report raw s per root-row
    root_ns = 1e9 * root.get("AssignSamplesToHistogram", 0) / root["samples"] if root.get("samples") else float("nan")
    print(f"{os.path.basename(p)},{train},{nodes},{rows},{nproj}," + ",".join(f"{tot[k]:.4f}" for k in K) +
          f",{tot['AssignSamplesToHistogram']/tot['NodeTrain']:.3f},{root_ns:.2f}")
