#!/usr/bin/env python3
"""Swap the cylinder-bands rows of the float input CSVs for this run's rows (caliper became categorical: ordinal codes,
NaN -> train-fold mode, user decision 2026-12-05). Text lines from git HEAD: unaffected lines keep their bytes, removed
lines go to outdated/2026-12-05_cylinder_bands_caliper_numeric_rows/ verbatim with a manifest, new lines are copied verbatim.
The catfix run's own cylinder-bands rows (same data era) move to outdated/ without replacement.
  python3 benchmarks/results/kdd28/runs/2026-12-05_caliper_categorical_cylinder_bands_reruns/caliper_rows.py apply"""
import csv
import hashlib
import json
import pathlib
import subprocess
import sys

R = pathlib.Path("benchmarks/results/kdd28/runs")
NEW = R / "2026-12-05_caliper_categorical_cylinder_bands_reruns"
OUTDATED = pathlib.Path("benchmarks/results/kdd28/outdated/2026-12-05_cylinder_bands_caliper_numeric_rows")
DS = "cylinder-bands"
KEYS = ["dataset", "fold", "arm", "seed"]


def targets():
    """{rel path under runs/: replacement results.csv or None = move only}"""
    t = {}
    for p in ("kdd28_ydf", "kdd28_hao"):
        for s in range(1, 6):
            t[f"2026-11-20_cc18_seeds/{p}/seed{s}/cc18/results.csv"] = NEW / f"cc18/{p}/seed{s}/cc18/results.csv"
            t[f"2026-12-05_categorical_nan_mode_fix_reruns/cc18/{p}/seed{s}/cc18/results.csv"] = None
    t["2026-12-05_cathandling_categorical_nan_mode_5sets_cc18_hcdr_main_hao/run/cathandling_cc18/results.csv"] = \
        NEW / "cathandling/cathandling_cc18/results.csv"
    t["2026-12-05_spo_feature_scaling_none_vs_trainstd_cc18_tabarena_hao/run/cathandling_cc18/results.csv"] = \
        NEW / "scaling/cathandling_cc18/results.csv"
    return t


def rows(lines):
    cols = next(csv.reader([lines[0]]))
    return cols, [(dict(zip(cols, next(csv.reader([ln])))), ln) for ln in lines[1:]]


def key(r):
    return tuple(r.get(k, "") for k in KEYS)


def apply():
    OUTDATED.mkdir(parents=True, exist_ok=True)
    man_p = OUTDATED / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    for rel, src in targets().items():
        if rel in man:
            print(f"skip {rel}: already swapped")
            continue
        p = R / rel
        raw = subprocess.run(["git", "show", f"HEAD:{p}"], capture_output=True, check=True).stdout
        lines = raw.decode().splitlines(keepends=True)
        eol = "\r\n" if lines[0].endswith("\r\n") else "\n"
        cols, old = rows(lines)
        keep = [lines[0]] + [ln for r, ln in old if r["dataset"] != DS]
        gone = [lines[0]] + [ln for r, ln in old if r["dataset"] == DS]
        added = []
        if src is not None:
            ncols, new = rows(open(src, newline="").read().splitlines(keepends=True))
            if ncols != cols:
                sys.exit(f"ERROR {rel}: header differs from {src}")
            new = [(r, ln) for r, ln in new if r["dataset"] == DS and r["rc"] == "0"]
            a = {key(r) for r, _ in old if r["dataset"] == DS and r["rc"] in ("0", "0.0")}
            b = {key(r) for r, _ in new}
            if a != b or len(b) != len(new):
                sys.exit(f"ERROR {rel}: {len(a - b)} old cells without a rerun, {len(b - a)} extra, {len(new)} lines")
            added = [ln.rstrip("\r\n") + eol for _, ln in new]
        o = OUTDATED / rel
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_bytes("".join(gone).encode())
        man[rel] = {"original_sha256_git_head": hashlib.sha256(raw).hexdigest(), "removed_rows": len(gone) - 1,
                    "added_rows": len(added), "datasets": [DS], "source": str(src) if src else None}
        p.write_bytes("".join(keep + added).encode())
        print(f"{rel}: -{len(gone) - 1} +{len(added)}")
    man_p.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__" and sys.argv[1:] == ["apply"]:
    apply()
