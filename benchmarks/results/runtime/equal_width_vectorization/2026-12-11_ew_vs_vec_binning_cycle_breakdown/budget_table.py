#!/usr/bin/env python3
"""Per-sample cycle budget of the Assign loop per cell from chrono_cycles.csv. Usage: budget_table.py > budget_table.txt"""
import csv, collections
rows = list(csv.DictReader(open("chrono_cycles.csv")))
by = collections.defaultdict(dict)
for r in rows: by[(r["cell"], r["threads"])][r["arm"]] = r
f = lambda r, k: float(r[k])
for (cell, thr), a in sorted(by.items()):
    null = (f(a["f_null2p:R"], "lookup_pass_cyc") + f(a["f_null2p:EW"], "lookup_pass_cyc")) / 2
    print(f"\n== {cell}, {thr} thread(s): cycles per sample-projection (fine-EP chrono scopes x measured GHz)")
    print(f"pass-1 floor (value load + NaN check + index store, no lookup): {null:.1f}")
    print(f"{'lookup':12s} {'fused':>6s} {'2pass':>6s} {'pass1':>6s} {'=lookup':>7s} {'pass2':>6s} {'fused-2p':>8s} {'lean':>6s} {'lean2p':>6s} {'leanpass2':>9s} {'NodeTrain':>9s}")
    for name, inl, tp, lean, l2p in [("vec", "f_inl_v2:R", "f_2p_v2:R", "f_lean_v2:R", "f_lean2p_v2:R"),
                                     ("EW v2", "f_inl_v2:EW", "f_2p_v2:EW", "f_lean_v2:EW", "f_lean2p_v2:EW"),
                                     ("EW v3", "f_inl_v3:EW", "f_2p_v3:EW", "f_lean_v3:EW", "f_lean2p_v3:EW"),
                                     ("EW simd16", None, "f_simd2p_v2:EW", None, "f_simdlean2p_v2:EW")]:
        fa = f(a[inl], "assign_cyc") if inl else float("nan")
        t = a[tp]; p1, p2 = f(t, "lookup_pass_cyc"), f(t, "update_pass_cyc")
        print(f"{name:12s} {fa:6.1f} {f(t,'assign_cyc'):6.1f} {p1:6.1f} {p1-null:7.1f} {p2:6.1f} {fa-f(t,'assign_cyc'):8.1f} "
              f"{f(a[lean],'assign_cyc') if lean else float('nan'):6.1f} {f(a[l2p],'assign_cyc'):6.1f} {f(a[l2p],'update_pass_cyc'):9.1f} "
              f"{f(a[inl],'nodetrain_cyc') if inl else f(t,'nodetrain_cyc'):9.1f}")
    for k, lab in [("fine_ep_default:R", "vec, Index not inlined (paper binary)"), ("fine_ep_default:EW", "stock EW, not inlined"),
                   ("fine_ep_ew_v2:EW", "EW v2, not inlined"), ("f_splith_v2:R", "vec, struct update in 2 interleaved tables"),
                   ("f_lean2_v2:R", "vec, lean update in 2 interleaved tables")]:
        print(f"  {lab}: Assign {f(a[k],'assign_cyc'):.1f}, NodeTrain {f(a[k],'nodetrain_cyc'):.1f}")
    v = a["f_inl_v2:R"]
    print("  NodeTrain of fused vec by scope (cycles): " + ", ".join(
        f"{k[:-2]} {float(v[k])*1e9/float(v['sample_proj'])*float(v['GHz']):.1f}" for k in
        ["ProjEval_s", "HistogramSetup_s", "AssignSamplesToHistogram_s", "EntropyTableSetup_s", "SplitExamplesInPlace_s"]))
