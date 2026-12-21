#!/usr/bin/env python3
"""Compact a dump_forest_nodes CSV (--leaves) into node_hist and subtree_stats tables.
Node ids are DFS preorder per tree, so a subtree is a contiguous id range.
Usage: summarize_nodes.py <dump_forest_nodes --leaves CSV> <node_hist.csv> <subtree_stats.csv>.
Design: ariel_notes/results/2026-12-16_dynamic_histogram_microbench_design/DESIGN.md 2.3, 6.4."""
import csv, sys, collections, math
import numpy as np
src, hist_dst, sub_dst = sys.argv[1], sys.argv[2], sys.argv[3]
CLASS_EDGES = [0, 100, 200, 400, 1000, 10000, 1 << 62]  # descendant classes
trees = collections.defaultdict(lambda: ([], [], []))  # n, parent, leaf
with open(src) as f:
    for r in csv.DictReader(f):
        t = trees[int(r["tree"])]
        assert int(r["node_id"]) == len(t[0])
        t[0].append(int(r["num_examples"])); t[1].append(int(r["parent_id"]))
        t[2].append(r["cond_type"] == "leaf")
cnt = collections.Counter()
band = collections.defaultdict(lambda: np.zeros(2 + 2 * (len(CLASS_EDGES) - 1)))
CUTS = [100, 200, 400, 1000, 2500, 10000, 20000]  # entry = n < cut, parent >= cut
entry = collections.defaultdict(lambda: np.zeros(2 + 2 * (len(CLASS_EDGES) - 1)))
for tid, (n, parent, leaf) in trees.items():
    n = np.array(n, dtype=np.int64); m = len(n)
    for size, lf in zip(n.tolist(), leaf):
        cnt[(tid, int(lf), size)] += 1
    sub = [1] * m
    for i in range(m - 1, 0, -1):
        sub[parent[i]] += sub[i]
    end = np.arange(m) + np.array(sub)
    cls = np.searchsorted(CLASS_EDGES, n, side="right") - 1
    b = np.floor(2 * np.log2(np.maximum(n, 1))).astype(int)  # band index
    cols = []
    for c in range(len(CLASS_EDGES) - 1):
        for v in (np.ones(m), n.astype(float)):
            pre = np.concatenate([[0.0], np.cumsum(np.where(cls == c, v, 0.0))])
            cols.append(pre[end] - pre[np.arange(m)])
    cols = np.stack(cols, 1)
    par_n = n[np.maximum(np.array(parent), 0)]
    par_n[0] = 0
    for cut in CUTS:
        sel = (n < cut) & (par_n >= cut)
        row = entry[cut]
        row[0] += sel.sum(); row[1] += n[sel].sum(); row[2:] += cols[sel].sum(0)
    for bi in np.unique(b):
        sel = b == bi
        row = band[int(bi)]
        row[0] += sel.sum(); row[1] += n[sel].sum(); row[2:] += cols[sel].sum(0)
with open(hist_dst, "w") as f:
    f.write("tree,is_leaf,num_examples,count\n")
    for (t, lf, size), c in sorted(cnt.items()):
        f.write(f"{t},{lf},{size},{c}\n")
with open(sub_dst, "w") as f:
    names = []
    for c in range(len(CLASS_EDGES) - 1):
        lo = CLASS_EDGES[c]; hi = CLASS_EDGES[c + 1]
        tag = f"{lo}_{hi if hi < 1 << 62 else 'inf'}"
        names += [f"sub_nodes_{tag}", f"sub_rows_{tag}"]
    f.write("band_lo,band_hi,roots,root_rows," + ",".join(names) + "\n")
    for bi in sorted(band):
        row = band[bi]
        f.write(f"{2 ** (bi / 2):.1f},{2 ** ((bi + 1) / 2):.1f}," + ",".join(f"{x:.0f}" for x in row) + "\n")
    # Entry roots: band_lo = -1 marks them, band_hi = the cut.
    for cut in CUTS:
        f.write(f"-1,{cut}," + ",".join(f"{x:.0f}" for x in entry[cut]) + "\n")
