#!/usr/bin/env python3
"""Closure, f_B, node-size gate (chosen on --select, read on --eval) and e2e saving S_a per arm (DESIGN 8.2-8.4).
Usage: see run_loop_fusion_microbench.sh s2a (--closure_only) and s3. Exit 2 on missing inputs.
"""
import argparse
import random
import sys
from collections import defaultdict

from lf_common import (node_hist_per_tree, parse_chrono_log, parse_train_block, read_csv,
                       sqrt2_bin, sqrt2_hi, sqrt2_lo)

REF = "s_lib"
CLOSURE_ARM = "s_lib_seq"


def die(msg):
    print(f"predict_e2e_saving: {msg}", file=sys.stderr)
    sys.exit(2)


def passes_of(r):
    """Per-pass node times (ns). Older CSVs without ns_passes fall back to {min, median, max}."""
    if r.get("ns_passes"):
        return [float(x) for x in r["ns_passes"].split("|")]
    return [float(r["ns_min"]), float(r["ns_median"]), float(r["ns_max"])]


def by_bin(rows, arm, field="ns_median"):
    """{bin: {node key: (time, per-pass times)}} for one arm."""
    out = defaultdict(dict)
    for r in rows:
        if r["arm"] == arm:
            out[sqrt2_bin(int(r["n"]))][(r["replica"], r["bank_idx"])] = (float(r[field]), passes_of(r))
    return out


def bin_delta(ref, arm, b, keys, pick=None):
    if pick is None:
        return sum(ref[b][k][0] - arm[b][k][0] for k in keys) / len(keys)
    return sum(pick(ref[b][k][1]) - pick(arm[b][k][1]) for k in keys) / len(keys)


def saving(nb, ref, arm, gate, t_train_ns, max_hi=None):
    s = 0.0
    for b, nodes in arm.items():
        if sqrt2_lo(b) < gate or b not in ref or (max_hi is not None and sqrt2_hi(b) > max_hi):
            continue
        keys = [k for k in nodes if k in ref[b]]
        if keys:
            s += nb.get(b, 0.0) * bin_delta(ref, arm, b, keys)
    return s / t_train_ns


def boot_ci(nb, ref, arm, gate, t_train_ns, reps=1000, seed=1):
    """Bootstrap over nodes in bins with >= 8 nodes. Smaller bins: each node's time resampled from its passes."""
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        s = 0.0
        for b, nodes in arm.items():
            if sqrt2_lo(b) < gate or b not in ref:
                continue
            keys = [k for k in nodes if k in ref[b]]
            if not keys:
                continue
            if len(keys) >= 8:
                d = bin_delta(ref, arm, b, [keys[rng.randrange(len(keys))] for _ in keys])
            else:
                d = bin_delta(ref, arm, b, keys, pick=lambda v: v[rng.randrange(len(v))])
            s += nb.get(b, 0.0) * d
        vals.append(s / t_train_ns)
    vals.sort()
    tot = saving(nb, ref, arm, gate, t_train_ns)
    small = sum(nb.get(b, 0.0) * bin_delta(ref, arm, b, [k for k in nodes if k in ref[b]])
                for b, nodes in arm.items() if b in ref and sqrt2_lo(b) >= gate
                and 0 < len([k for k in nodes if k in ref[b]]) < 8)
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1], ((small / t_train_ns) / tot if tot else float("nan"))


def paired_ratio(nb, ref, arm, gate=0.0):
    """Level B node-time ratio arm / s_lib over paired nodes, weighted by nodes per tree per bin."""
    num = den = 0.0
    for b, nodes in arm.items():
        if b not in ref or sqrt2_lo(b) < gate:
            continue
        keys = [k for k in nodes if k in ref[b]]
        if keys:
            num += nb.get(b, 0.0) * sum(nodes[k][0] for k in keys) / len(keys)
            den += nb.get(b, 0.0) * sum(ref[b][k][0] for k in keys) / len(keys)
    return num / den if den else float("nan")


def closure_check(nb, ev, insitu_node):
    clos = by_bin(ev, CLOSURE_ARM)
    if not clos:
        die(f"no {CLOSURE_ARM} rows in the closure input")
    pred = sum(nb.get(b, 0.0) * sum(v[0] for v in nodes.values()) / len(nodes) for b, nodes in clos.items()) / 1e9
    missing = sum(c for b, c in nb.items() if b not in clos)
    ok = pred > 0 and abs(pred / insitu_node - 1) <= 0.15
    print(f"closure: predicted ProjEval+EvaluateProj per tree {pred:.3f} s ({CLOSURE_ARM}, Level B) vs in situ "
          f"{insitu_node:.3f} s -> in situ / predicted {insitu_node / pred if pred else float('nan'):.3f}, "
          f"{'PASS' if ok else 'FAIL'} (+-15 %). Nodes per tree in bins without bank nodes: {missing:.0f}")
    return ok, (insitu_node / pred if pred else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", nargs="+", default=[])
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--node_hist", nargs="+", required=True)
    ap.add_argument("--coarse_log", required=True)
    ap.add_argument("--train_log", default="")
    ap.add_argument("--trees", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--rf_threshold", type=int, default=1000)
    ap.add_argument("--closure_only", action="store_true")
    ap.add_argument("--bridge_failed", action="store_true")
    ap.add_argument("--closure_failed", action="store_true", help="the S2a closure gate failed: no BUILD")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    nb, ntrees_hist = node_hist_per_tree(a.node_hist)
    ev = [r for r in read_csv(a.eval) if r["level"] == "B"]
    try:
        tot, chrono_trees, per_tree = parse_chrono_log(a.coarse_log, per_tree=True)
    except (ValueError, OSError) as e:
        die(str(e))
    for tok in ("ProjEval", "EvaluateProj", "TreeTrain"):
        if tok not in tot:
            die(f"token {tok} missing from {a.coarse_log}")
    ap_cpu, ep_cpu, tree_cpu = tot["ProjEval"], tot["EvaluateProj"], tot["TreeTrain"]
    insitu_node = (ap_cpu + ep_cpu) / chrono_trees
    closure_ok, closure = closure_check(nb, ev, insitu_node)
    if a.closure_failed:
        print("CLOSURE FAILED in S2a: decisions with S_a >= 0.15 read BLOCKED_BY_CLOSURE")
        closure_ok = False
    if a.closure_only:
        return 0 if closure_ok else 1
    if not a.select or not a.train_log or a.trees <= 0 or a.threads <= 0:
        die("--select, --train_log, --trees and --threads are required unless --closure_only")
    sel = [r for r in read_csv(a.select) if r["level"] == "B"]

    f_ap = ap_cpu / tree_cpu if tree_cpu else 0.0
    f_b = (ap_cpu + ep_cpu) / tree_cpu if tree_cpu else 0.0
    print(f"shares of TreeTrain CPU (coarse chrono): AP f = {f_ap:.3f}, AP + finder f_B = {f_b:.3f}")
    if f_b >= 0.15:
        print(f"kernel-level bar on levelB_ratio (arm / s_lib, Level B node time): <= {1 - 0.15 / f_b:.3f}")
    else:
        print("kernel-level bar unreachable: f_B < 0.15, no Level B speedup can give 15 % e2e")
    try:
        t_wall = parse_train_block(a.train_log) * a.threads / a.trees
    except (ValueError, OSError) as e:
        die(str(e))
    tt = [v.get("TreeTrain", 0.0) for v in per_tree.values()]
    mean_over_max = (sum(tt) / len(tt)) / max(tt) if tt and max(tt) > 0 else 1.0
    t_mean = t_wall * mean_over_max
    print(f"T_train per tree (CPU-s): wall x threads / trees = {t_wall:.3f} (slowest tree), "
          f"x mean/max TreeTrain {mean_over_max:.3f} = {t_mean:.3f} (mean tree); node_hist trees = {ntrees_hist}")
    if a.bridge_failed:
        print("BRIDGE FAILED: the numbers below are not a decision")

    ref_sel, ref_ev = by_bin(sel, REF), by_bin(ev, REF)
    if not ref_ev or not ref_sel:
        die(f"no {REF} rows in --select or --eval")
    arms_ev = sorted({r["arm"] for r in ev} - {REF, CLOSURE_ARM, "s_copy@first", "s_copy@last"})
    arms_sel = {r["arm"] for r in sel}
    for arm in arms_ev:
        if arm not in arms_sel:
            die(f"arm {arm} is in --eval but not in --select (no gate can be chosen)")
    gates = [0.0] + sorted({sqrt2_lo(b) for b in nb})
    lines = ["arm,gate_rows,S_a_gated,ci_lo,ci_hi,ci_contains_point,small_bin_share,S_a_ungated,S_a_rescaled,"
             "S_a_mean_tree_T,S_a_exact_nodes_only,S_a_no_reruns,levelB_ratio,decision"]
    for arm in arms_ev:
        a_sel, a_ev = by_bin(sel, arm), by_bin(ev, arm)
        t_ns = t_wall * 1e9
        gate = max(gates, key=lambda g: saving(nb, ref_sel, a_sel, g, t_ns))
        if saving(nb, ref_sel, a_sel, gate, t_ns) <= 0:
            gate = float("inf")  # the arm is never used: stock everywhere
        s = saving(nb, ref_ev, a_ev, gate, t_ns)
        lo, hi, small = boot_ci(nb, ref_ev, a_ev, gate, t_ns)
        contains = lo <= s <= hi
        s0 = saving(nb, ref_ev, a_ev, 0.0, t_ns)
        s_mean = saving(nb, ref_ev, a_ev, gate, t_mean * 1e9)
        s_exact = saving(nb, ref_ev, a_ev, 0.0, t_ns, max_hi=a.rf_threshold)
        rer = by_bin(ev, arm, "ns_rerun_median")
        nr = {b: {k: (v[0] - rer.get(b, {}).get(k, (0.0,))[0], v[1]) for k, v in nodes.items()}
              for b, nodes in a_ev.items()}
        s_nr = saving(nb, ref_ev, nr, gate, t_ns)
        ratio = paired_ratio(nb, ref_ev, a_ev)
        if a.bridge_failed:
            dec = "BRIDGE_FAILED_NO_DECISION"
        elif s >= 0.15 and lo >= 0.12 and closure_ok:
            dec = "BUILD (proposal to the user)"
        elif s >= 0.15 and not closure_ok:
            dec = "BLOCKED_BY_CLOSURE"
        elif s >= 0.15:
            dec = "BLOCKED_BY_INTERVAL"
        elif s >= 0.08:
            dec = "BELOW_BAR"
        else:
            dec = "FAILED"
        lines.append(f"{arm},{gate:.1f},{s:.4f},{lo:.4f},{hi:.4f},{contains},{small:.3f},{s0:.4f},"
                     f"{s * closure:.4f},{s_mean:.4f},{s_exact:.4f},{s_nr:.4f},{ratio:.4f},{dec}")
        if not contains:
            print(f"warning: {arm} point estimate {s:.4f} outside its interval [{lo:.4f}, {hi:.4f}]")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            if a.bridge_failed:
                f.write("# BRIDGE FAILED: not a decision\n")
            if a.closure_failed:
                f.write("# CLOSURE FAILED in S2a\n")
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
