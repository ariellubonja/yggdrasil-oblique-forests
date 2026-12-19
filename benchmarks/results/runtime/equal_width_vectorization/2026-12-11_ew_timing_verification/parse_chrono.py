#!/usr/bin/env python3
"""Sum fine-EP chrono scopes per depth from train_oblique_forest logs. Usage: parse_chrono.py log [log...]"""
import re, sys, collections
KEEP = ["ProjEval", "EvaluateProj", "HistoPath", "HistogramSetup", "MinMaxNumerical", "AssignSamplesToHistogram",
        "HistogramSuffixSum", "SelectBestThresholdHistogram", "EntropyTableSetup", "CartPath", "NodeTrain",
        "SplitExamplesInPlace", "TreeTrain", "SampleProjection", "FindObliqueSetup"]
def parse(path):
    per = collections.defaultdict(lambda: collections.defaultdict(float))
    train = None; calls = {}
    for line in open(path, errors="replace"):
        m = re.search(r"Training block took: ([\d.eE+-]+) s", line)
        if m: train = float(m.group(1))
        if "CHRONO_CALLS" in line:
            t = line.split("CHRONO_CALLS", 1)[1].split()
            calls = dict(zip(t[0::2], map(int, t[1::2])))
        m = re.search(r"tree (\d+) depth (\d+) nodes (\d+) samples (\d+) (.*)", line)
        if not m: continue
        d = int(m.group(2)); per[d]["nodes"] += int(m.group(3)); per[d]["samples"] += int(m.group(4))
        for k, v in re.findall(r"k?([A-Za-z]+) ([\d.eE+-]+)s", m.group(5)):
            per[d][k] += float(v)
    return train, calls, per
if __name__ == "__main__":
    for p in sys.argv[1:]:
        train, calls, per = parse(p)
        keys = [k for k in KEEP if any(k in per[d] for d in per)]
        print(f"== {p}\n train_s={train} calls={ {k: calls[k] for k in ('EvaluateProj','HistoPath','AssignSamplesToHist') if k in calls} }")
        print(" depth nodes samples " + " ".join(keys))
        tot = collections.defaultdict(float)
        for d in sorted(per):
            if per[d]["nodes"] == 0: continue
            print(f" {d:3d} {int(per[d]['nodes']):7d} {int(per[d]['samples']):10d} " + " ".join(f"{per[d].get(k,0):.4f}" for k in keys))
            for k in ["nodes", "samples"] + keys: tot[k] += per[d].get(k, 0)
        print(f" ALL {int(tot['nodes']):7d} {int(tot['samples']):10d} " + " ".join(f"{tot[k]:.4f}" for k in keys))
