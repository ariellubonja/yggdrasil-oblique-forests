#!/usr/bin/env python3
"""Bridge gate (DESIGN 8.1): benchmark S-lib AP vs in-situ nodewise chrono per octave bin. Gate = cold bridge pass.
Usage: bridge_check.py --insitu nodewise_ap.csv --bench cold.csv [--self_warm sw.csv] [--root_all ra.csv] [--out t.csv]
"""
import argparse
import sys
from collections import defaultdict

from lf_common import median, octave_bin, read_csv


def die(msg):
    print(f"bridge_check: input error: {msg}", file=sys.stderr)
    sys.exit(2)


def per_call_n2(rows):
    """Median per-call time over a pass's own nodes with n <= 2 (0 if none)."""
    v = median([float(r["ns_ap_median"]) / int(r["P"]) for r in rows if int(r["n"]) <= 2])
    return 0.0 if v != v else v


def load_bench(paths):
    try:
        rows = [r for r in read_csv(paths) if r["level"] == "bridge"]
    except (OSError, KeyError, ValueError) as e:
        die(f"{paths}: {e}")
    if not rows:
        die(f"no bridge rows in {paths}")
    return rows


def bench_rates(rows, per_call):
    """{octave bin: ns per MA} after subtracting per_call per call, clipped at the bin level."""
    acc = defaultdict(lambda: [0.0, 0.0, 0])  # raw ns, MA, calls
    for r in rows:
        v = acc[octave_bin(int(r["n"]))]
        v[0] += float(r["ns_ap_median"])
        v[1] += float(r["ma"])
        v[2] += int(r["P"])
    return {b: max(0.0, v[0] - per_call * v[2]) / v[1] for b, v in acc.items() if v[1] > 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--insitu", nargs="+", required=True)
    ap.add_argument("--bench", nargs="+", required=True)
    ap.add_argument("--self_warm", nargs="+", default=[])
    ap.add_argument("--root_all", nargs="+", default=[])
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    try:
        ins = [r for r in read_csv(a.insitu) if int(r["num_proj"]) > 0]
    except (OSError, KeyError, ValueError) as e:
        die(f"{a.insitu}: {e}")
    if not ins:
        die("empty in-situ input")
    ben = load_bench(a.bench)
    warm_rows = load_bench(a.self_warm) if a.self_warm else []
    root_rows = load_bench(a.root_all) if a.root_all else []
    floor_i = median([float(r["ap_ns"]) / int(r["num_proj"]) for r in ins if int(r["n_rows"]) <= 2])
    floor_i = 0.0 if floor_i != floor_i else floor_i
    n2_b, n2_w, n2_r = per_call_n2(ben), per_call_n2(warm_rows), per_call_n2(root_rows)
    bi = defaultdict(lambda: [0.0, 0.0, 0])  # raw ns, gathers, calls
    for r in ins:
        v = bi[octave_bin(int(r["n_rows"]))]
        v[0] += float(r["ap_ns"])
        v[1] += float(r["n_gathers"])
        v[2] += int(r["num_proj"])
    cold = bench_rates(ben, n2_b)
    warm = bench_rates(warm_rows, n2_w)  # each pass subtracts its own per-call time at n <= 2
    root = bench_rates(root_rows, n2_r)
    total_raw = sum(v[0] for v in bi.values())
    net = {b: max(0.0, v[0] - floor_i * v[2]) for b, v in bi.items()}  # clipped per bin
    total_net = sum(net.values())
    rows, covered, wsum, wrat, fails = [], 0.0, 0.0, 0.0, 0
    for b in sorted(bi):
        raw, g, calls = bi[b]
        share_raw = raw / total_raw if total_raw else 0.0
        share_net = net[b] / total_net if total_net else 0.0
        per_call = raw / calls if calls else 0.0
        floor_dom = floor_i > 0.2 * per_call
        ins_rate = net[b] / g if g else float("nan")
        def ratio(d):
            return d[b] / ins_rate if b in d and ins_rate and ins_rate == ins_rate else float("nan")
        r_cold, r_warm, r_root = ratio(cold), ratio(warm), ratio(root)
        gated = not floor_dom and share_raw >= 0.02  # gate on the raw in-situ AP share (D.2, lead ruling)
        ok = gated and r_cold == r_cold and abs(r_cold - 1) <= 0.20
        if gated:
            fails += not ok
            if r_cold == r_cold:
                covered += share_raw
                wsum += share_raw
                wrat += share_raw * r_cold
        verdict = "FLOOR_REPORTED" if floor_dom else ("PASS" if ok else ("FAIL" if gated else "SMALL"))
        rows.append(f"{2 ** b},{2 ** (b + 1)},{share_raw:.4f},{share_net:.4f},{per_call:.1f},{ins_rate:.4f},"
                    f"{cold.get(b, float('nan')):.4f},{r_cold:.4f},{r_warm:.4f},{r_root:.4f},{verdict}")
    wmean = wrat / wsum if wsum else float("nan")
    ok_all = fails == 0 and covered >= 0.85 and abs(wmean - 1) <= 0.10
    hdr = ("bin_lo,bin_hi,insitu_share_raw_GATES,insitu_share_floor_subtracted,insitu_ns_per_call,"
           "insitu_ns_per_gather,bench_cold_ns_per_ma,ratio_cold,ratio_self_warm,ratio_root_all,verdict")
    text = "\n".join([hdr] + rows)
    print(text)
    print(f"in-situ chrono floor {floor_i:.1f} ns/call (median per-call time at n <= 2). Benchmark per-call time at "
          f"n <= 2, subtracted per pass (not timer cost): cold {n2_b:.1f} ns, self_warm {n2_w:.1f} ns, root_all {n2_r:.1f} ns")
    print(f"gated bins failing: {fails}, gated coverage (raw share) {covered:.3f} (need >= 0.85), "
          f"weighted mean ratio over gated bins {wmean:.4f} (need 0.90-1.10)")
    print(f"BRIDGE {'PASS' if ok_all else 'FAIL'} (cold pass gates. self_warm and root_all columns are diagnostics)")
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    return 0 if ok_all else 1


if __name__ == "__main__":
    try:
        rc = main()
    except SystemExit:
        raise
    except Exception as e:  # a crash is an input error (rc 2), never a bridge FAIL (rc 1)
        die(repr(e))
    sys.exit(rc)
