#!/usr/bin/env python3
"""Swap the categorical-NaN mean-code rows of the pre-fix run CSVs for this run's rows (user decision 2026-12-05: overwrite
in place, replaced rows kept under outdated/2026-12-05_categorical_nan_mean_code_rows/ with the file's original sha256).
Affected: Diabetes130US, HR_Analytics (folds fixed 2026-11-29), hcdr_main, adult, credit-approval, cylinder-bands,
dresses-sales (fixed 2026-12-05). colrep_distacc rows of these sets are dropped only (no float shows them, not rerun).
swap(df, rel) is also called by runs/2026-11-06_hao_seeds/assemble_hao_vs_ydf_params.py, which rebuilds its CSVs.
  python3 catfix_rows.py apply   # from the repo root: rewrites the non-assembled targets, then run the assembler"""
import csv
import hashlib
import io
import json
import pathlib
import subprocess
import sys

import pandas as pd

R = pathlib.Path("benchmarks/results/kdd28/runs")
NEW = R / "2026-12-05_categorical_nan_mode_fix_reruns"
OUTDATED = pathlib.Path("benchmarks/results/kdd28/outdated/2026-12-05_categorical_nan_mean_code_rows")
SPAA = ["Diabetes130US", "HR_Analytics_Job_Change_of_Data_Scientists"]
WIDE = ["hcdr_main"]
CC18 = ["adult", "credit-approval", "cylinder-bands", "dresses-sales"]
KEYS = ["dataset", "fold", "arm", "seed"]
XNET = R / "2026-12-05_cross_network_categorical_nan_mode_4sets_seeds1to5/results.csv"  # Vertex (same image as 2026-11-01), deleted after the swap: its rows live in the 11-01 files
XNET_SRC = pathlib.Path("/private/tmp/claude-501/s/452284805055/scratchpad/xnet_vertex_results_backup.csv")  # one-off: the
# collected Vertex CSV (recollect: run_vertex_colrep.py, run_id catfix20261205, from gs://ariel_ydf_bucket/runs/colship-catfix_catfix20261205/)
XNET_SETS = ["task_7592_adult", "task_29_credit-approval", "task_14954_cylinder-bands", "task_125920_dresses-sales"]


def new(lane, prof, seed, table):
    x = pd.read_csv(NEW / lane / prof / f"seed{seed}" / table / "results.csv")
    return x[x.rc == 0].assign(source=f"catfix:{lane}/{prof}/seed{seed}/{table}")


def reused(lane):  # kdd28_hao seed 1 = these kdd28_ydf seed-1 cells (assemble_hao_vs_ydf_params.py rule)
    e = new(lane, "kdd28_ydf", 1, "distacc_exact300").assign(arm="single:SPO", split_axis="SPO")
    d = new(lane, "kdd28_ydf", 1, "distacc")
    return pd.concat([e, d[d.arm.isin(["single:AA", "4:AA"])]])


def targets():
    """{rel path under runs/: (datasets, replacement rows or None = drop, written by the assembler)}"""
    t = {}
    for lane, sets, y1, ya, y3, yc, hb in (
            ("spaa", SPAA, "2026-11-03_distacc/results.csv", "2026-11-04_distacc_aaspo/distacc_aaspo.csv",
             "2026-11-04_distacc_aaspo/distacc_exact300.csv", "2026-11-04_colrep_distacc/results.csv", ""),
            ("wide", WIDE, "2026-11-04_wide_eval/distacc/results.csv", "2026-11-04_wide_eval/distacc_aaspo/results.csv",
             "2026-11-04_wide_eval/distacc_exact300/results.csv", "2026-11-04_wide_eval/colrep_distacc/results.csv", "wide_eval/")):
        t[y1] = (sets, lambda l=lane: new(l, "kdd28_ydf", 1, "distacc"), False)
        t[ya] = (sets, lambda l=lane: new(l, "kdd28_ydf", 1, "distacc_aaspo"), False)
        t[y3] = (sets, lambda l=lane: new(l, "kdd28_ydf", 1, "distacc_exact300"), False)
        t[yc] = (sets, None, False)
        t[f"2026-11-06_hao_seeds/{hb}distacc/results.csv"] = (
            sets, lambda l=lane: pd.concat([new(l, "kdd28_hao", s, "distacc") for s in range(1, 6)] + [reused(l)]), True)
        t[f"2026-11-06_hao_seeds/{hb}distacc_aaspo/results.csv"] = (
            sets, lambda l=lane: pd.concat([new(l, "kdd28_hao", s, "distacc_aaspo") for s in range(1, 6)]), True)
    t["2026-11-06_hao_seeds/colrep_distacc/results.csv"] = (SPAA, None, True)
    for s in range(1, 6):
        t[f"2026-11-06_hao_seeds/wide_eval/colrep_distacc/wide/seed{s}/results.csv"] = (WIDE, None, False)
    for s in (2, 3, 4, 5):
        for tb in ("distacc", "distacc_aaspo"):
            t[f"2026-11-20_ydf_seeds/seed{s}/{tb}/results.csv"] = (SPAA, lambda s=s, tb=tb: new("spaa", "kdd28_ydf", s, tb), False)
    for p in ("kdd28_ydf", "kdd28_hao"):
        for s in range(1, 6):
            t[f"2026-11-20_cc18_seeds/{p}/seed{s}/cc18/results.csv"] = (CC18, lambda p=p, s=s: new("cc18", p, s, "cc18"), False)
    for f in sorted(R.glob("2026-11-01_cross_network/table3_fullfix*/g*/results.csv")):  # tab:cross-network (fold 0)
        d = pd.read_csv(f, usecols=["dataset", "seed"])
        if (hit := d[d.dataset.isin(XNET_SETS)]).empty:
            continue
        def xnet(ds=frozenset(hit.dataset), seeds=frozenset(hit.seed)):
            x = pd.read_csv(XNET_SRC)
            return x[(x.rc == 0) & x.dataset.isin(ds) & x.seed.isin(seeds)]
        t[str(f.relative_to(R))] = (XNET_SETS, xnet, False)
    return t


def swap(df, rel):
    """(df with the affected datasets' rows replaced, removed rows). New rows must cover the removed rc = 0 cells exactly."""
    sets, repl, _ = targets()[rel]
    out = df[df.dataset.isin(sets)]
    keep = df[~df.dataset.isin(sets)]
    if repl is None:
        return keep, out
    new_rows = repl()
    keys = [k for k in (KEYS if "arm" in df else ["dataset", "fold", "replication", "seed"]) if k in df]
    ok = out[out.rc == 0]
    a = set(map(tuple, ok[keys].astype(str).values))
    b = set(map(tuple, new_rows[keys].astype(str).values))
    if a != b:
        sys.exit(f"ERROR {rel}: {len(a - b)} old cells without a rerun, {len(b - a)} extra, e.g. {sorted(a ^ b)[:3]}")
    cols = list(df.columns) + [c for c in new_rows.columns if c not in df.columns]
    return pd.concat([keep, new_rows])[cols], out


def _new_lines(rel):
    """Raw text lines (header, rows) of the rerun rows that replace `rel`'s affected rows, rc = 0 only."""
    sets, repl, _ = targets()[rel]
    if repl is None:
        return None, []
    want = repl()  # the same rows swap() uses, to pick lines by key
    keys = [k for k in (KEYS if "arm" in want else ["dataset", "fold", "replication", "seed"]) if k in want]
    want_k = set(map(tuple, want[keys].astype(str).values))
    files = sorted({f.split("catfix:", 1)[1] for f in want.get("source", pd.Series(dtype=str)).dropna()}) or [None]
    paths = [NEW / f / "results.csv" for f in files] if files != [None] else [XNET_SRC]
    head, out = None, []
    for path in paths:
        with open(path, newline="") as f:
            lines = f.read().splitlines(keepends=True)
        head = head or lines[0]
        cols = next(csv.reader([lines[0]]))
        for ln in lines[1:]:
            r = dict(zip(cols, next(csv.reader([ln]))))
            if tuple(str(pd.Series([r[k]]).astype(want[k].dtype).astype(str)[0]) for k in keys) in want_k and r["rc"] == "0":
                out.append((cols, ln))
    return head, out


def apply():
    """Byte-preserving (2026-12-05, verifier finding): every unaffected line keeps its committed bytes, removed lines go to
    outdated/ verbatim, rerun lines are copied verbatim (projected onto the old header where the newer driver added a column)."""
    OUTDATED.mkdir(parents=True, exist_ok=True)
    man_p = OUTDATED / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    for rel, (sets, repl, assembled) in targets().items():
        p = R / rel
        if rel in man:  # swapped before: the manifest holds the original file's hash, never redo it
            print(f"skip {rel}: already swapped")
            continue
        raw = subprocess.run(["git", "show", f"HEAD:{p}"], capture_output=True, check=True).stdout  # committed bytes
        lines = raw.decode().splitlines(keepends=True)
        eol = "\r\n" if lines[0].endswith("\r\n") else "\n"
        cols = next(csv.reader([lines[0]]))
        di = cols.index("dataset")
        keep, gone = [lines[0]], [lines[0]]
        for ln in lines[1:]:
            (gone if next(csv.reader([ln]))[di] in sets else keep).append(ln)
        added = []
        if not assembled and repl is not None:
            _, new = _new_lines(rel)
            for ncols, ln in new:
                if ncols == cols:
                    added.append(ln.rstrip("\r\n") + eol)
                else:  # project onto the old header (the newer driver's extra stamp column is dropped)
                    r = dict(zip(ncols, next(csv.reader([ln]))))
                    if miss := [c for c in cols if c not in r]:
                        sys.exit(f"ERROR {rel}: rerun rows lack columns {miss}")
                    buf = io.StringIO()
                    csv.writer(buf, lineterminator=eol).writerow([r[c] for c in cols])
                    added.append(buf.getvalue())
            old_ok = sum(1 for ln in gone[1:] if dict(zip(cols, next(csv.reader([ln])))).get("rc") in ("0", "0.0"))
            if len(added) != old_ok:
                sys.exit(f"ERROR {rel}: {len(added)} rerun lines for {old_ok} rc = 0 old lines")
        o = OUTDATED / rel
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text("".join(gone))
        man[rel] = {"original_sha256_git_head": hashlib.sha256(raw).hexdigest(), "removed_rows": len(gone) - 1,
                    "added_rows": len(added), "datasets": sets,
                    "written_by": "assemble_hao_vs_ydf_params.py" if assembled else "catfix_rows.py (text lines)"}
        if not assembled:
            p.write_text("".join(keep + added))
        print(f"{rel}: -{len(gone) - 1} +{len(added)}{' (assembler writes it)' if assembled else ''}")
    man_p.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__" and sys.argv[1:] == ["apply"]:
    apply()
