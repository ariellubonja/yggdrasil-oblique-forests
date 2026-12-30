#!/usr/bin/env python3
"""Append the 42 vectorized SPO-GBT Equal Width rows (2026-12-30) to speedup_map.csv as spo_gbt_ew{64,256}_highway_fullproj.

All-or-nothing: 21 datasets x 2 bin counts, every row OK. Rerunning changes nothing.
"""
import argparse
import csv
import glob
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_gbt_rerun_2026_12_16 import RES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mirror", required=True, help="dir with <box>/speedup_map_ew_<box>.csv")
ap.add_argument("--csv", type=Path, default=RES / "speedup_map.csv")
a = ap.parse_args()
raw = open(a.csv, newline="").read()
fields = next(csv.reader([raw.splitlines()[0]]))
if "spo_gbt_ew64_highway_fullproj" in raw:
    raise SystemExit("already merged")
want = {r["dataset"] for r in csv.DictReader(io.StringIO(raw)) if r["arm"] == "spo_gbt_rand_vec_fullproj"
        and r["status"] == "OK" and r["max_depth"] == "6"}
rows = [r for p in sorted(glob.glob(f"{a.mirror}/*/speedup_map_ew_*.csv")) for r in csv.DictReader(open(p))]
keys = {(r["dataset"], r["arm"]) for r in rows}
if len(rows) != 42 or keys != {(d, f"spo_gbt_ew{b}_fullproj") for d in want for b in (64, 256)} or \
        any(r["status"] != "OK" or list(r) != fields for r in rows):
    raise SystemExit(f"refused: {len(rows)} rows, {len(keys)} cells, {len(want)} datasets expected")
buf = io.StringIO()
w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
for r in rows:
    w.writerow(dict(r, arm=r["arm"].replace("_fullproj", "_highway_fullproj")))
assert raw.endswith("\n")
open(a.csv, "a", newline="").write(buf.getvalue())
print("42 rows appended")
