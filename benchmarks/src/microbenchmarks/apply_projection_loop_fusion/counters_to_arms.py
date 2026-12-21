#!/usr/bin/env python3
"""Maps perf stat -a -I -x, intervals onto counter-mode phases (edges trimmed), counters per multiply-add.
Usage: counters_to_arms.py --phases counter_phases_*.csv --perf perf_*.csv [--out counters.csv]
"""
import argparse
import csv
from collections import defaultdict


def read_perf(path):
    ivals = defaultdict(dict)  # t_end -> event -> value (summed over PMU instances)
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.strip().split(",")
            if len(p) < 4:
                continue
            try:
                t, val = float(p[0]), float(p[1])
            except ValueError:
                continue  # <not counted> / <not supported>
            unit, ev = p[2], p[3]
            if "cas_count" in ev:
                ev = "dram_read_bytes" if "read" in ev else "dram_write_bytes"
                val = val * 2 ** 20 if unit == "MiB" else val * 64
            ivals[t][ev] = ivals[t].get(ev, 0.0) + val
    return ivals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", required=True)
    ap.add_argument("--perf", nargs="+", required=True)
    ap.add_argument("--interval_s", type=float, default=0.2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    phases = []
    for p in a.phases:
        phases += list(csv.DictReader(open(p)))
    rows = []
    for perf in a.perf:
        iv = read_perf(perf)
        for ph in phases:
            s, e = float(ph["start_s"]), float(ph["end_s"])
            inside = [t for t in iv if t - a.interval_s >= s and t <= e]
            if not inside:
                continue
            frac = len(inside) * a.interval_s / max(1e-9, e - s)
            ma = float(ph["ma_total"]) * frac
            tot = defaultdict(float)
            for t in inside:
                for ev, v in iv[t].items():
                    tot[ev] += v
            secs = len(inside) * a.interval_s
            for ev, v in sorted(tot.items()):
                rows.append((perf, ph["target"], ph["arm"], ev, v / ma if ma else float("nan"),
                             v / secs / 1e9 if "bytes" in ev else v / secs))
    hdr = "perf_file,target,arm,event,per_multiply_add,per_second_or_GBps"
    text = "\n".join([hdr] + [",".join(str(x) for x in r) for r in rows])
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
