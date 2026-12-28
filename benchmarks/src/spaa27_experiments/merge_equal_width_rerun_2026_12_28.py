#!/usr/bin/env python3
"""Merge the 2026-12-28 SPO-RF Equal Width rerun (inlined lookup, bf07d481) into speedup_map.csv.

Replaces the 252 rows of 2026-12-10 in place and keeps them in equal_width_rerun_2026-12-28/superseded_*.csv.
All-or-nothing: needs every cell exactly once, same flags. Rerunning finds nothing left to replace.
"""
import argparse
import glob
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_gbt_rerun_2026_12_16 import RES, read, write  # noqa: E402

ARMS = ("spo_rf_ew64", "spo_rf_ew256")


def key(r: dict) -> tuple:
    return r["dataset"], r["arm"], r["max_depth"], r["min_examples"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", required=True, help="dir with <box>/speedup_map_ew_<box>.csv")
    ap.add_argument("--res", type=Path, default=RES)
    a = ap.parse_args()
    out = a.res / "equal_width_rerun_2026-12-28"
    out.mkdir(exist_ok=True)
    fields, old, hdr = read(a.res / "speedup_map.csv")
    new = []
    for p in sorted(glob.glob(f"{a.mirror}/*/speedup_map_ew_*.csv")):
        f, rows, _ = read(Path(p))
        assert f == fields, p
        new += [{k: v for k, v in r.items() if k != "_raw"} for r in rows]
    bad = [key(r) for r in new if r["status"] != "OK"]
    nk = {key(r): r for r in new}
    ok = {key(r): r for r in old if r["arm"] in ARMS and r["status"] == "OK"}
    if bad or len(nk) != len(new) or set(nk) != set(ok):
        raise SystemExit(f"refused: {len(bad)} failed, {len(new) - len(nk)} duplicate, "
                         f"{len(set(ok) - set(nk))} missing, {len(set(nk) - set(ok))} unknown cells")
    stamps = {r["timestamp_utc"] for r in new}
    if any(r["timestamp_utc"] in stamps for r in ok.values()):
        print("already merged")
        return 0
    for k, r in nk.items():  # same command except the binary path
        if shlex.split(r["cmd"])[1:] != shlex.split(ok[k]["cmd"])[1:]:
            raise SystemExit(f"flags differ: {k}")
    gone = [r for r in old if r["arm"] in ARMS and r["status"] == "OK"]
    write(out / "superseded_speedup_map_rows.csv", fields, gone, hdr)
    write(out / "speedup_map_equal_width_rf.csv", fields, [nk[key(r)] for r in gone], hdr)
    write(a.res / "speedup_map.csv", fields,
          [nk[key(r)] if r["arm"] in ARMS and r["status"] == "OK" else r for r in old], hdr)
    print(f"{len(gone)} rows replaced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
