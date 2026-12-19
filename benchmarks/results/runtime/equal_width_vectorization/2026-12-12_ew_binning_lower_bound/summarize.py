#!/usr/bin/env python3
"""EW binning lower bound: tables from x86/micro/*.csv, x86/micro/ports_*.txt, chrono_cycles.csv, x86/timing.csv.
Usage: summarize.py > results_summary.txt"""
import csv, re, os, glob, collections, statistics as st
D = os.path.dirname(os.path.abspath(__file__))
def rows(p): return list(csv.DictReader(open(os.path.join(D, p)))) if os.path.exists(os.path.join(D, p)) else []

# ---- microbenchmark -------------------------------------------------------------
for thr in (1, 48):
    r = rows(f"x86/micro/micro_t{thr}.csv")
    if not r: continue
    for sticky in sorted({x["sticky"] for x in r}, reverse=True):
        sub = [x for x in r if x["sticky"] == sticky]
        ns = sorted({int(x["n"]) for x in sub})
        same = sub[0]["same_bin"]
        print(f"\n== microbench, {thr} thread(s), same-bin-as-previous rate {same}: cycles per sample (median of threads)")
        print(f"{'kernel':24s} " + " ".join(f"{'n=' + str(n):>10s}" for n in ns) + "   ins/sample")
        ks = []
        for x in sub:
            if x["kernel"] not in ks: ks.append(x["kernel"])
        for k in ks:
            v = {int(x["n"]): x for x in sub if x["kernel"] == k}
            print(f"{k:24s} " + " ".join(f"{float(v[n]['cyc_per_sample']):10.2f}" for n in ns) + f"   {float(v[ns[0]]['ins_per_sample']):8.2f}")

# ---- port counters --------------------------------------------------------------
ports = []
for p in sorted(glob.glob(os.path.join(D, "x86/micro/ports_*.txt"))):
    k = os.path.basename(p)[6:-4]
    out = open(p[:-4] + ".out").read()
    m = re.search(r"samples=(\d+)", out)
    if not m: continue
    s = float(m[1]); ev = {}
    for line in open(p):
        mm = re.match(r"\s*([\d,]+)\s+(\S+)", line)
        if mm: ev[re.sub(r"(:u|/u)$", "", mm[2]).replace("cpu/", "").replace("uops_dispatched.", "").replace("uops_issued.any", "uops_issued_any")] = float(mm[1].replace(",", ""))
    ports.append((k, s, ev))
if ports:
    cols = ["cycles", "instructions", "uops_issued_any", "port_0", "port_1", "port_5_11", "port_2_3_10", "port_4_9", "port_7_8", "port_6"]
    print("\n== port counters (perf stat, user mode, 1 thread, n = 4096, L1-resident, same-bin rate 0.40): events per sample")
    print(f"{'kernel':22s} " + " ".join(f"{c.replace('uops_issued_any','uops'):>11s}" for c in cols) + "   busiest port, uops per cycle")
    for k, s, ev in ports:
        pv = {c: ev.get(c, float('nan')) for c in cols}
        # one execution unit per port group: 0, 1, 5+11 (2), 2+3+10 (3 loads), 4+9 (2 store data), 7+8 (2 store addr), 6
        width = {"port_0": 1, "port_1": 1, "port_5_11": 2, "port_2_3_10": 3, "port_4_9": 2, "port_7_8": 2, "port_6": 1}
        util = {c: pv[c] / pv["cycles"] / w for c, w in width.items() if pv["cycles"] == pv["cycles"]}
        b = max(util, key=util.get) if util else "-"
        print(f"{k:22s} " + " ".join(f"{pv[c]/s:11.3f}" for c in cols) + f"   {b} {util.get(b, float('nan')):.2f} of capacity")

# ---- chrono (in situ) -------------------------------------------------------------
ch = rows("chrono_cycles.csv")
if ch:
    by = collections.defaultdict(dict)
    for x in ch: by[(x["cell"], x["threads"])][x["arm"]] = x
    f = lambda a, k: float(a[k])
    for (cell, thr), a in sorted(by.items()):
        print(f"\n== in situ, {cell}, {thr} thread(s): cycles per sample-projection (fine-EP chrono scopes x measured GHz)")
        print(f"{'arm':22s} {'Assign':>7s} {'null':>6s} {'lookup':>7s} {'update':>7s} {'MinMax':>7s} {'ProjEval':>8s} {'EntropyTab':>10s} {'NodeTrain':>9s} {'GHz':>6s}")
        cs = lambda x, k: float(x[k + "_s"]) * 1e9 / float(x["sample_proj"]) * float(x["GHz"])
        for arm in ["f_inl_v2:R", "f_inl_v2:EW", "f_null2p:EW", "f_simdlean2p_v2:EW", "f_blk0:EW", "f_blk0_null:EW", "f_blk512:EW",
                    "f_inl_v2_mm:R", "f_inl_v2_mm:EW", "f_blk512_mm:EW"]:
            if arm not in a: continue
            x = a[arm]
            print(f"{arm:22s} {f(x,'assign_cyc'):7.2f} {f(x,'null_pass_cyc'):6.2f} {f(x,'lookup_pass_cyc'):7.2f} {f(x,'update_pass_cyc'):7.2f} "
                  f"{f(x,'minmax_cyc'):7.2f} {cs(x,'ProjEval'):8.2f} {cs(x,'EntropyTableSetup'):10.2f} {f(x,'nodetrain_cyc'):9.1f} {f(x,'GHz'):6.3f}")

# ---- end to end -------------------------------------------------------------------
t = rows("x86/timing.csv")
if t:
    cells, arms = [], []
    med = collections.defaultdict(dict); spread = collections.defaultdict(dict); nrep = collections.defaultdict(dict)
    g = collections.defaultdict(list)
    for x in t:
        c = f"{x['dataset']}_d{x['max_depth']}"
        if c not in cells: cells.append(c)
        if x["arm"] not in arms: arms.append(x["arm"])
        if x["train_s"]: g[(c, x["arm"])].append(float(x["train_s"]))
    for (c, a), v in g.items():
        med[a][c] = st.median(v); spread[a][c] = (max(v) - min(v)) / st.median(v); nrep[a][c] = len(v)
    def tab(title, fn, fmt):
        print(f"\n{title}\n{'arm':20s} " + " ".join(f"{c:>13s}" for c in cells))
        for a in arms: print(f"{a:20s} " + " ".join((fmt % fn(a, c)).rjust(13) if c in med[a] else " " * 13 for c in cells))
    tab("== end to end: median train_s (240 trees, 48 threads, 64 bins)", lambda a, c: med[a][c], "%.3f")
    tab("== ratio to default:R (vec, paper binary). < 1 is faster", lambda a, c: med[a][c] / med["default:R"][c], "%.3f")
    tab("== ratio to inl_v2:EW (exact scalar EW, inlined). < 1 is faster", lambda a, c: med[a][c] / med["inl_v2:EW"][c], "%.3f")
    tab("== spread (max-min)/median", lambda a, c: spread[a][c], "%.3f")
    print("\n== end-to-end bounds by duplication (blk512 = blocked 16-lane exact EW, lean update)")
    print("   lookup_cost = dupL1 - blk512, update_cost = dupU1 - blk512 (one extra pass over the L1-resident block each)")
    print(f"{'cell':14s} {'vec':>7s} {'blk512':>7s} {'lookup':>7s} {'(dupL2-dupL1)':>13s} {'update':>7s} {'zero-lookup':>11s} {'zero-Assign':>11s}   as ratio to vec: blk512, zero-lookup, zero-Assign, nocorr")
    for c in cells:
        m = lambda a: med[a].get(c, float("nan"))
        b, v = m("blk512:EW"), m("default:R")
        lk, up = m("blk512_dupL1:EW") - b, m("blk512_dupU1:EW") - b
        l2 = m("blk512_dupL2:EW") - m("blk512_dupL1:EW")
        print(f"{c:14s} {v:7.3f} {b:7.3f} {lk:7.3f} {l2:13.3f} {up:7.3f} {b-lk:11.3f} {b-lk-up:11.3f}   "
              f"{b/v:.3f}, {(b-lk)/v:.3f}, {(b-lk-up)/v:.3f}, {m('blk512_nocorr:EW')/v:.3f}")

# ---- second phase: 16-lane MinMax ----------------------------------------------------
t = rows("x86/timing_mm.csv")
if t:
    cells, arms = [], []
    g = collections.defaultdict(list)
    for x in t:
        c = f"{x['dataset']}_d{x['max_depth']}"
        if c not in cells: cells.append(c)
        if x["arm"] not in arms: arms.append(x["arm"])
        if x["train_s"]: g[(c, x["arm"])].append(float(x["train_s"]))
    med = {k: st.median(v) for k, v in g.items()}
    print("\n== second phase (16-lane MinMax, same boot, run after the tables above): median train_s, ratio to default:R of this phase, spread")
    print(f"{'arm':20s} " + " ".join(f"{c:>24s}" for c in cells))
    for a in arms:
        print(f"{a:20s} " + " ".join(f"{med[(c,a)]:9.3f} {med[(c,a)]/med[(c,'default:R')]:6.3f} {(max(g[(c,a)])-min(g[(c,a)]))/med[(c,a)]:6.3f} ".rjust(24) for c in cells))
