#!/usr/bin/env python3
# r = 0 prior runs: the driver's distacc_stamped SPO cell argv at --workers (kdd28_hao.distacc_spo) + --dump_column_placement.
# Copy of runs/2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks run_prior_r0.py, --only now exact dataset names (not substrings).
# Same pre-flight (--print_params_only + profile check), eval-suite check and per-cell drift check as the driver.
import argparse
import concurrent.futures as cf
import csv
import os
import shutil
import subprocess
import sys
import threading
import time

p = argparse.ArgumentParser()
for f in ("code", "out", "bin_dir", "only", "git", "machine", "work_root"):
    p.add_argument("--" + f, required=True)
p.add_argument("--tab_folds", default="")
p.add_argument("--cc18_10fold", default="")
p.add_argument("--table", default="distacc_stamped", choices=("distacc_stamped", "cc18_dist", "reg_dist"))
p.add_argument("--jobs", type=int, default=6)
p.add_argument("--workers", type=int, required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--eval_suite", required=True)
a = p.parse_args()
sys.path.insert(0, os.path.join(a.code, "benchmarks/src/distributed_spo_gbt/accuracy_multi_thread"))
import run_kdd28_ydf_ec2 as drv  # noqa: E402

kdd28, evalsuite = drv.kdd28, drv.evalsuite
drv.PR = "kdd28_hao"
T = a.table
ns = argparse.Namespace(bin_dir=a.bin_dir, tables=T, tab_folds=a.tab_folds, cc18_10fold=a.cc18_10fold, workers=str(a.workers), dist_axes="SPO",
                        single_axes="", seed=a.seed, worker_threads=2, max_weight=64, out=a.out, single_threads=4)
cells = [c for c in drv.build_cells(ns) if c.key[0] in set(a.only.split(","))]
os.makedirs(os.path.join(a.out, T, "logs"), exist_ok=True)
os.makedirs(os.path.join(a.out, "owners"), exist_ok=True)
for c in cells:
    assert c.dist and c.profile == "kdd28_hao.distacc_spo" and c.expect == {"workers": a.workers, "column_replication": 0}, c.tag
    c.work = os.path.join(a.work_root, T, os.path.basename(c.work))
    c.argv[c.argv.index("--work_dir") + 1] = c.work
    c.dump = os.path.join(a.out, "owners", f"{c.key[0]}__f{c.key[1]}__w{a.workers}.tsv")
    c.argv += ["--dump_column_placement", c.dump]
print(f"{len(cells)} prior r = 0 cells", flush=True)
if len(cells) != 5 * len(set(a.only.split(","))):
    sys.exit(f"STOP {len(cells)} cells, expected 5 folds x {len(set(a.only.split(',')))} datasets")
pre_log = os.path.join(a.out, T, "logs", "preflight_kdd28_hao.distacc_spo.log")
kdd28.preflight(cells[0].argv, cells[0].profile, pre_log, expect=cells[0].expect)  # exit 2 on drift
rc = subprocess.call([sys.executable, kdd28.__file__, "check-effective", cells[0].profile, pre_log, f"workers={a.workers}",
                      "column_replication=0"])
if rc:
    sys.exit(f"STOP params.py check-effective rc={rc}")
ev = evalsuite.driver_preflight([(c.table, dict(zip(drv.KEYS[T], c.key)), c.argv, c.derived) for c in cells],
                                os.path.join(a.out, "eval_sha_cache.json"), a.eval_suite)
bin_sha = subprocess.run(["sha256sum", os.path.join(a.bin_dir, "train_distributed_gbt")], capture_output=True,
                         text=True).stdout[:12]
path = os.path.join(a.out, T, "results.csv")
cols = drv.ROWS[T].split(",")
done = set()
if os.path.exists(path):
    done = {(r["dataset"], r["fold"]) for r in csv.DictReader(open(path)) if r["rc"] == "0"}
else:
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(cols + kdd28.stamp_columns(cols) + evalsuite.COLUMNS)
lock, stopped = threading.Lock(), []


def run(c):
    if (c.key[0], str(c.key[1])) in done and os.path.exists(c.dump):
        return
    log = os.path.join(a.out, T, "logs", c.tag.replace(":", "_") + ".log")
    shutil.rmtree(c.work, ignore_errors=True)
    t0 = time.time()
    with open(log, "w") as lf:
        lf.write("# " + " ".join(c.argv) + "\n")
        lf.flush()
        rc = subprocess.run(c.argv, stdout=lf, stderr=subprocess.STDOUT).returncode
    wall = round(time.time() - t0, 2)
    shutil.rmtree(c.work, ignore_errors=True)
    m = drv.parse_log(log, True)
    try:
        drift = kdd28.check_cell(c.profile, log, expect=c.expect)
    except SystemExit:
        stopped.append(c.tag)
        return
    v = dict(zip(drv.KEYS[T], c.key)) | c.extra | m | {"rc": rc, "wall_s": wall, "git": a.git, "bin_sha": bin_sha,
                                                        "threads": c.threads, "machine": a.machine}
    row = [v.get(k, "") for k in cols] + kdd28.stamp_values(c.profile + drift, log)[:len(kdd28.STAMP)]
    row += evalsuite.stamp(ev[(T,) + tuple(str(k) for k in c.key)], m)
    with lock:
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"{time.strftime('%H:%M:%S')} prior {c.tag} rc={rc} auc={m.get('test_auc')} dump={os.path.exists(c.dump)} "
              f"{wall}s", flush=True)


with cf.ThreadPoolExecutor(a.jobs) as ex:
    list(ex.map(run, cells))
if stopped:
    sys.exit(f"STOP drift in {stopped}")
print("### PRIOR DONE", flush=True)
