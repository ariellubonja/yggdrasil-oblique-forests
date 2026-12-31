#!/usr/bin/env python3
"""Replace the 42 SPO-GBT Vec. Random rows of speedup_map.csv with the 2026-12-30 split-loop rerun.

Old rows go to gbt_vec_random_split_loop_2026-12-30/superseded_speedup_map_rows.csv. All-or-nothing: every cell exactly once, rc 0,
same flags as the recorded command. Rerunning finds nothing left to replace.
"""
import argparse
import csv
import glob
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_gbt_rerun_2026_12_16 import RES, read, write  # noqa: E402
from spaa_head_check import pin_spaa_flags  # noqa: E402

ARMS = ("spo_gbt_rand_vec_fullproj", "spo_gbt_rand256_vec_fullproj")
STAMP = "2026-12-30T20:36:00+00:00"  # launch of the rerun, spaa_head_check.py records no time per cell


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", required=True, help="dir with <box>/random_split/spaa_head_check.csv")
    ap.add_argument("--res", type=Path, default=RES)
    a = ap.parse_args()
    fields, old, hdr = read(a.res / "speedup_map.csv")
    mine = {(r["dataset"], r["arm"]): r for r in old if r["arm"] in ARMS and r["status"] == "OK"
            and r["max_depth"] == "6" and r["min_examples"] == "5"}
    if any(r["timestamp_utc"] == STAMP for r in mine.values()):
        print("already merged")
        return 0
    new = {}
    for p in sorted(glob.glob(f"{a.mirror}/*/random_split/spaa_head_check.csv")):
        for r in csv.DictReader(open(p)):
            m = re.match(r"(.*)_6_5_(spo_gbt_rand(?:256)?_vec_fullproj)$", r["key"])
            k = (m[1], m[2])
            if r["head_rc"] != "0" or not r["head_train_s"] or k in new:
                raise SystemExit(f"refused: failed or duplicate cell {k}")
            new[k] = r
    if set(new) != set(mine) or len(new) != 42:
        raise SystemExit(f"refused: {len(new)} cells, missing {sorted(set(mine) - set(new))[:5]}")
    out = a.res / "gbt_vec_random_split_loop_2026-12-30"
    out.mkdir(exist_ok=True)
    gone, rows = [], []
    for r in old:
        k = (r["dataset"], r["arm"])
        if mine.get(k) is not r:
            rows.append(r)
            continue
        n = new[k]
        if shlex.split(n["head_cmd"])[1:] != pin_spaa_flags(shlex.split(r["cmd"]))[1:]:
            raise SystemExit(f"flags differ: {k}")
        gone.append(r)
        rows.append({**{f: r[f] for f in fields}, "train_s": n["head_train_s"], "pre_train_s": "", "cmd": n["head_cmd"], "timestamp_utc": STAMP})
    write(out / "superseded_speedup_map_rows.csv", fields, gone, hdr)
    write(a.res / "speedup_map.csv", fields, rows, hdr)
    print(f"{len(gone)} rows replaced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
