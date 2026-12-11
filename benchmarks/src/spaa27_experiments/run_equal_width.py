#!/usr/bin/env python3
"""Equal Width histogram baseline arms for the SPAA tables, derived from recorded rows.

Each new cell copies a recorded Random Hist. row (same dataset, fold, depth, trees, seed, threads),
switches --numerical_split_type to 'Equal Width' on the `default` binary (equal-width binning is the
same closed-form index in every binary config) and pins the SPAA projection flags whose harness
defaults changed after 6885c576 (spaa_head_check.pin_spaa_flags). Rows go to --out in the source
CSV's schema, skip-existing on the key columns. Run under run_all.lock, one training at a time.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spaa_head_check import TEST_RE, TIME_RE, pin_spaa_flags  # noqa: E402

# new arm -> recorded template arm (suite `method` / speedup-map `arm`)
EW_ARMS = {
    "spo_rf_ew64": "spo_rf_rand_scalar",
    "spo_rf_ew256": "spo_rf_rand256_scalar",
    "spo_gbt_ew64_fullproj": "spo_gbt_rand_scalar_fullproj",
    "spo_gbt_ew256_fullproj": "spo_gbt_rand256_scalar_fullproj",
}


def ew_argv(template_cmd: str, bin_dir: str) -> list[str]:
    argv = shlex.split(template_cmd)
    i = argv.index("--numerical_split_type")
    if argv[i + 1] != "Random":
        raise SystemExit(f"template is not a Random Hist. row: {template_cmd}")
    argv[i + 1] = "Equal Width"
    argv[0] = os.path.join(bin_dir, "default")
    return pin_spaa_flags(argv)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, action="append",
                    help="recorded suite_results.csv or speedup_map*.csv (repeatable, same schema)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--arms", default=",".join(EW_ARMS))
    ap.add_argument("--datasets", default="", help="comma list, in run order (default: source order)")
    ap.add_argument("--depths", default="", help="speedup map only: comma list of max_depth")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--timeout", type=int, default=7 * 86400)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.log_dir, exist_ok=True)
    src = [r for p in a.source for r in csv.DictReader(open(p))]
    fields = list(src[0].keys())
    suite = "method" in fields
    arm_col = "method" if suite else "arm"
    key_cols = ["dataset", "fold", "rep", "method", "seed"] if suite else \
        ["dataset", "max_depth", "min_examples", "arm"]
    arms = [x for x in a.arms.split(",") if x]
    hold = os.path.join(os.path.expanduser("~"), "spo_vs_gbt", "HOLD_GBT")
    if any("gbt" in x for x in arms) and os.path.exists(hold):  # user: ask before GBT cells
        print(f"GBT arms held by {hold}; skipping {a.arms}", flush=True)
        return 0
    order = [d for d in a.datasets.split(",") if d] or list(dict.fromkeys(r["dataset"] for r in src))
    depths = [d for d in a.depths.split(",") if d]
    gitsha = "" if a.dry_run else open(os.path.join(a.bin_dir, "default.gitsha")).read().strip()
    done = set()
    if os.path.exists(a.out):
        done = {tuple(r[k] for k in key_cols) for r in csv.DictReader(open(a.out)) if r["status"] == "OK"}
    new = not os.path.exists(a.out)
    fo = open(os.devnull if a.dry_run else a.out, "a", newline="")
    w = csv.DictWriter(fo, fieldnames=fields)
    if new and not a.dry_run:
        w.writeheader()
    for ds in order:  # datasets outer (warm page cache), arms/depths inner
        for arm in arms:
            tpl = [r for r in src if r["dataset"] == ds and r[arm_col] == EW_ARMS[arm]
                   and r["status"] == "OK" and (suite or not depths or r["max_depth"] in depths)]
            seen = set()
            for t in tpl:
                row = dict(t)
                row[arm_col] = arm
                k = tuple(row[c] for c in key_cols)
                if k in done or k in seen:
                    continue
                seen.add(k)
                argv = ew_argv(t["cmd"], a.bin_dir)
                if a.dry_run:
                    print(shlex.join(argv))
                    continue
                log = os.path.join(a.log_dir, "_".join(k).replace("/", "-") + ".log")
                with open(log, "w") as f:
                    f.write(shlex.join(argv) + "\n")
                    f.flush()
                    try:
                        rc = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT,
                                            timeout=a.timeout).returncode
                    except subprocess.TimeoutExpired:
                        rc = "TIMEOUT"
                txt = open(log).read()
                tm, te = TIME_RE.search(txt), TEST_RE.search(txt)
                row.update({"train_s": tm.group(1) if tm else "", "cmd": shlex.join(argv),
                            "status": "OK" if rc == 0 and tm else f"FAIL:{rc}",
                            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})
                for c in ("pre_train_s", "train_post_s"):
                    if c in row:
                        row[c] = ""
                if suite:
                    row.update({"engine_version": gitsha, "binary": "default",
                                "test_acc": te.group(1) if te else "", "test_auc": te.group(2) if te else "",
                                "test_logloss": te.group(3) if te else ""})
                else:
                    row["binary"] = "default"
                w.writerow(row)
                fo.flush()
                print(f"{'/'.join(k)}: {row['status']} train_s={row['train_s']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
