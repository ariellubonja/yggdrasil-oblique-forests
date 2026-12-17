#!/usr/bin/env python3
"""Merge the 2026-12-16 SPO-GBT rerun (parallel prediction update + oblique jobs = min(T, P)) into the SPAA CSVs.

Replaces, per (dataset, arm, depth) or (dataset, fold, rep, method), the September rows with the rerun rows and
moves the replaced rows to gbt_rerun_2026-12-16/superseded_*.csv (outside the speedup_map*.csv glob).
Run dir layout: see gbt_rerun_2026-12-16/README.md. Idempotent: rerunning finds nothing left to replace.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_suite import POST_RE, PRE_RE, SINGLE_PASS_MARKER, TEST_RE, TIME_RE  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "benchmarks/results/runtime/speedup_map_by_dataset"
OUT = RES / "gbt_rerun_2026-12-16"
ENGINE = "c060dfc3+revert5e42cd20"


def read(p: Path) -> tuple[list[str], list[dict]]:
    """Rows carry their raw line (_raw) so untouched rows are written back byte-for-byte (mixed CRLF/LF)."""
    with open(p, newline="") as f:
        lines = f.read().splitlines(keepends=True)
    fields = next(csv.reader([lines[0]]))
    rows = []
    for ln in lines[1:]:
        r = dict(zip(fields, next(csv.reader([ln]))))
        r["_raw"] = ln
        rows.append(r)
    return fields, rows, lines[0]


def line(fields: list[str], r: dict) -> str:
    if "_raw" in r:
        return r["_raw"]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow([r.get(k, "") for k in fields])
    return buf.getvalue()


def write(p: Path, fields: list[str], rows: list[dict], header: str) -> None:
    with open(p, "w", newline="") as f:
        f.write(header)
        f.writelines(line(fields, r) for r in rows)


def merge_speedup(run: Path) -> None:
    fields, old, hdr = read(RES / "speedup_map.csv")
    _, new, _ = read(run / "speedup_map_gbt_rerun.csv")
    new = [{k: v for k, v in r.items() if k != "_raw"} for r in new if r["status"] == "OK"]
    stamps = {r["timestamp_utc"] for r in new}
    if any(r["timestamp_utc"] in stamps for r in old):
        print("speedup_map: already merged")
        return
    k = lambda r: (r["dataset"], r["arm"], r["max_depth"], r["min_examples"])
    nk = {k(r): r for r in new}
    gone, out = [], []
    for r in old:
        if k(r) in nk and r.get("status") == "OK":
            gone.append(r)
            out.append(nk.pop(k(r)))
        else:
            out.append(r)
    assert not nk, f"no September row for {list(nk)}"
    write(OUT / "superseded_speedup_map_rows.csv", fields, gone, hdr)
    write(RES / "speedup_map.csv", fields, out, hdr)
    print(f"speedup_map: {len(gone)} rows replaced in place")


def parse_log(p: Path) -> dict:
    out = p.read_text()
    t, pre, post, test = TIME_RE.findall(out), PRE_RE.findall(out), POST_RE.findall(out), TEST_RE.findall(out)
    if not t or not test:
        raise SystemExit(f"unparseable log {p}")
    acc, auc, ll = test[-1]
    return {"train_s": round(float(t[-1]), 6), "pre_train_s": round(float(pre[-1]), 6) if pre else "",
            "train_post_s": round(float(post[-1]), 6) if post else "", "test_acc": round(float(acc), 6),
            "test_auc": round(float(auc), 6), "test_logloss": round(float(ll), 6),
            "status": "OK" if SINGLE_PASS_MARKER in out else "SLOWPATH"}


def merge_suite(run: Path, cells_name: str, out_name: str) -> None:
    cells = json.load(open(run / cells_name))
    _, chk, _ = read(run / out_name / "spaa_head_check.csv")
    by_key = {r["key"]: r for r in chk}
    for name in ("suite_results.csv", "large_results.csv"):
        fields, old, hdr = read(RES / name)
        mine = [c for c in cells if c["csv"].endswith(name)]
        gone, n = [], 0
        for c in mine:
            m = c["match"]
            key = "_".join(str(v) for v in m.values())
            ck = by_key[key]
            if ck["head_rc"] != "0":
                raise SystemExit(f"{key}: head rc {ck['head_rc']}")
            hits = [r for r in old if r.get("status", "OK") in ("OK", "SLOWPATH")
                    and all(str(r[k]) == str(v) for k, v in m.items())]
            if len(hits) != 1:
                raise SystemExit(f"{key}: {len(hits)} recorded rows")
            if hits[0].get("engine_version") == ENGINE:
                continue  # already merged
            r = hits[0]
            gone.append(dict(r))
            del r["_raw"]
            r.update(parse_log(run / out_name / "logs" / f"{key}.head.log"))
            r.update({"engine_version": ENGINE, "cmd": ck["head_cmd"],
                      "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
            n += 1
        if gone:
            write(OUT / f"superseded_{name}", fields, gone, hdr)
        write(RES / name, fields, old, hdr)
        print(f"{name}: {n} rows replaced")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="ydf1 run dir mirror (ariel_notes/results/...)/ydf1")
    a = ap.parse_args()
    run = Path(a.run_dir)
    os.makedirs(OUT, exist_ok=True)
    merge_speedup(run)
    merge_suite(run, "cells_suite_rerun.json", "suite_rerun_t48")
    if (run / "cells_large_aa_rep2.json").exists():  # AA-GBT timing repeat (rep 2), rerun 2026-12-17
        merge_suite(run, "cells_large_aa_rep2.json", "large_aa_rep2_t48")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
