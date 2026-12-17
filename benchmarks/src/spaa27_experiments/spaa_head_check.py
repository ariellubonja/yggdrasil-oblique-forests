#!/usr/bin/env python3
"""Re-run recorded SPAA rows on the SPAA binaries (base) and a newer build (head).

Per row: base = recorded cmd verbatim (binary swapped to --base-bin-dir), head = same argv
on --head-bin-dir plus the SPAA projection flags whose harness defaults changed after
6885c576 (see SPAA_PINS). Both save models; compare_models.sh decides identity. Writes one
CSV row per recorded row: recorded vs base vs head accuracy and train_s.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import time

TIME_RE = re.compile(r"Training block took:\s*([0-9.eE+-]+)")
TEST_RE = re.compile(
    r"test-accuracy:([0-9.eE+-]+)\s+test-auc:(-?[0-9.eE+-]+)\s+test-logloss:([0-9.eE+-]+)")
# Harness defaults at 6885c576 (the SPAA binaries) that origin/main changed (exponent 0.5 -> 2,
# max 1000 -> 6000, density 1.5 -> 2). Oblique arms only: head refuses them for Axis Aligned.
SPAA_PINS = {"--num_projections_exponent": "0.5", "--max_num_projections": "1000",
             "--projection_density_factor": "1.5"}


def pin_spaa_flags(argv: list[str]) -> list[str]:
    """Append the SPAA value of every pinned flag the argv leaves at default. Axis Aligned with the
    default --num_candidate_attributes 0 reads the exponent and cap too (candidate count)."""
    present = {a.split("=", 1)[0] for a in argv if a.startswith("--")}
    if "Oblique" in argv:
        pins = SPAA_PINS
    elif "--num_candidate_attributes" not in present or \
            argv[argv.index("--num_candidate_attributes") + 1] == "0":
        pins = {k: v for k, v in SPAA_PINS.items() if k != "--projection_density_factor"}
    else:
        pins = {}
    out = list(argv)
    for flag, val in pins.items():
        if flag not in present:
            out += [flag, val]
    return out


def run(argv: list[str], log: str, timeout: int) -> dict:
    t0 = time.time()
    with open(log, "w") as f:
        f.write(shlex.join(argv) + "\n")
        f.flush()
        p = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    txt = open(log).read()
    m, t = TEST_RE.search(txt), TIME_RE.search(txt)
    return {"rc": p.returncode, "wall_s": round(time.time() - t0, 2),
            "train_s": float(t.group(1)) if t else None,
            "acc": m.group(1) if m else None, "auc": m.group(2) if m else None,
            "logloss": m.group(3) if m else None}


def set_flag(argv: list[str], flag: str, n: int | None) -> list[str]:
    """Replace the recorded value of flag (either spelling) with n."""
    if n is None:
        return argv
    out, skip = [], False
    for x in argv:
        if skip:
            skip = False
            continue
        if x.startswith(flag + "="):
            continue
        if x == flag:
            skip = True
            continue
        out.append(x)
    return out + [f"{flag}={n}"]


def find_row(rows: list[dict], sel: dict) -> dict:
    hits = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in sel["match"].items())
            and r.get("status", "OK") == "OK"]
    if not hits:
        raise SystemExit(f"no recorded OK row for {sel}")
    return hits[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True, help="json list of {csv, match:{col:val}}")
    ap.add_argument("--base-bin-dir", required=True)
    ap.add_argument("--head-bin-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--compare", required=True, help="path to compare_models.sh")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--num-threads", type=int, default=None, help="override the recorded thread count")
    ap.add_argument("--num-trees", type=int, default=None, help="override the recorded tree count")
    ap.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW",
                    help="replace path prefix OLD with NEW in the recorded argv (e.g. study folds moved)")
    ap.add_argument("--skip-base", action="store_true", help="head only (timing replication)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "logs"), exist_ok=True)
    cells = json.load(open(a.cells))
    cache: dict[str, list[dict]] = {}
    out_csv = os.path.join(a.out_dir, "spaa_head_check.csv")
    fields = ["key", "binary", "rec_train_s", "base_train_s", "head_train_s", "rec_auc", "base_auc",
              "head_auc", "rec_acc", "base_acc", "head_acc", "rec_logloss", "base_logloss",
              "head_logloss", "model_identical", "metrics_equal_rec", "head_vs_rec_time",
              "base_rc", "head_rc", "head_cmd"]
    new = not os.path.exists(out_csv)
    fo = open(out_csv, "a", newline="")
    w = csv.DictWriter(fo, fieldnames=fields)
    if new:
        w.writeheader()
    for sel in cells:
        rows = cache.setdefault(sel["csv"], list(csv.DictReader(open(sel["csv"]))))
        rec = find_row(rows, sel)
        argv = set_flag(set_flag(shlex.split(rec["cmd"]), "--num_threads", a.num_threads),
                        "--num_trees", a.num_trees)
        for m in a.path_map:
            o, n = m.split("=", 1)
            argv = [x.replace(o, n, 1) if x.startswith(o) else x for x in argv]
        binary = os.path.basename(argv[0])
        key = "_".join(str(v) for v in sel["match"].values()).replace("/", "-")
        if a.num_threads is not None:
            key += f"_t{a.num_threads}"
        if a.num_trees is not None:
            key += f"_n{a.num_trees}"
        base_argv = [os.path.join(a.base_bin_dir, binary)] + argv[1:]
        head_argv = pin_spaa_flags([os.path.join(a.head_bin_dir, binary)] + argv[1:])
        res = {}
        for side, av in (("base", base_argv), ("head", head_argv)):
            if side == "base" and a.skip_base:
                res[side] = {"rc": None, "train_s": None, "auc": None, "acc": None, "logloss": None}
                continue
            mdir = os.path.join(a.out_dir, "models", side, key)
            subprocess.run(["rm", "-rf", mdir])
            res[side] = run(av + (["--model_out_dir", mdir] if not a.skip_base else []),
                            os.path.join(a.out_dir, "logs", f"{key}.{side}.log"), a.timeout)
        ident = ""
        if not a.skip_base and res["base"]["rc"] == 0 and res["head"]["rc"] == 0:
            c = subprocess.run([a.compare, os.path.join(a.out_dir, "models", "base", key),
                                os.path.join(a.out_dir, "models", "head", key)],
                               capture_output=True, text=True)
            open(os.path.join(a.out_dir, "logs", f"{key}.compare.txt"), "w").write(c.stdout + c.stderr)
            ident = "yes" if c.returncode == 0 else "NO"
        rec_m = [rec.get("test_auc", ""), rec.get("test_acc", ""), rec.get("test_logloss", "")]

        def eq(r):
            if r["auc"] is None or not rec_m[0]:
                return ""
            return "yes" if all(abs(float(x) - float(y)) < 5e-7 for x, y in
                                zip([r["auc"], r["acc"], r["logloss"]], rec_m)) else "NO"
        rt = float(rec["train_s"]) if rec.get("train_s") else None
        ht = res["head"]["train_s"]
        w.writerow({"key": key, "binary": binary, "rec_train_s": rt,
                    "base_train_s": res["base"]["train_s"], "head_train_s": ht,
                    "rec_auc": rec_m[0], "base_auc": res["base"]["auc"], "head_auc": res["head"]["auc"],
                    "rec_acc": rec_m[1], "base_acc": res["base"]["acc"], "head_acc": res["head"]["acc"],
                    "rec_logloss": rec_m[2], "base_logloss": res["base"]["logloss"],
                    "head_logloss": res["head"]["logloss"], "model_identical": ident,
                    "metrics_equal_rec": eq(res["head"]),
                    "head_vs_rec_time": round(ht / rt - 1, 4) if ht and rt else "",
                    "base_rc": res["base"]["rc"], "head_rc": res["head"]["rc"],
                    "head_cmd": shlex.join(head_argv)})
        fo.flush()
        print(f"{key}: ident={ident} rec_eq={eq(res['head'])} rec_t={rt} base_t={res['base']['train_s']} "
              f"head_t={ht}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
