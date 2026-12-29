#!/bin/bash
# RF timing (exclusive, one cell at a time), then packed accuracy cells. Usage: run_box.sh <box>
set -u; BOX=$1; N=2026-12-29_rf_libraries_vs_ydf_spo_aa_timing_48threads_and_auc_5seeds; R=$HOME/results/$N; cd $R; mkdir -p logs
P=$HOME/results/2026-12-28_gbdt_libraries_vs_ydf_spo_aa_timing_48threads; log() { echo "$(date -u +%FT%TZ) $*" >> logs/progress.log; }
sudo shutdown -c 2>/dev/null; sudo -n systemctl mask --now apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1
echo off | sudo -n tee /sys/devices/system/cpu/smt/control >/dev/null
GIT=0b540b48b+optimized_aa_and_harness.patch; BIN=$P/bin_opt/train_oblique_forest
md5sum $BIN | grep -qE "^(2881271e8ec901f33a2f96e662fa5da7|174547cb74dba9083a9f81c17b713ddc)" || { log "STOP binary md5"; exit 1; }
cat $HOME/results/2026-12-19_gbdt_lib*/resolved_folds.tsv $P/resolved_folds.tsv > logs/resolved_raw.tsv
python3 - $BOX <<'P' >> logs/progress.log || exit 1
import csv, hashlib, json, os, sys, concurrent.futures as cf
exp = {tuple(r[:3]): r[4] for r in csv.reader(open("expected_sha.tsv"), delimiter="\t")}; cand = {}
for r in csv.reader(open("logs/resolved_raw.tsv"), delimiter="\t"): cand.setdefault(tuple(r[:3]), []).append(r[3])
want = [(f"{d['member']}/{d['dataset']}", str(f), p) for d in csv.DictReader(open("datasets.csv")) if d["box"] == sys.argv[1] for f in json.loads(d["folds"]) for p in ("train", "test")]
def ok(k):
    for c in cand.get(k, []):
        if os.path.exists(c) and hashlib.sha256(open(c, "rb").read()).hexdigest() == exp[k]: return c
with cf.ThreadPoolExecutor(8) as ex: got = list(ex.map(ok, want))
miss = [k for k, g in zip(want, got) if not g]
csv.writer(open("resolved_folds.tsv", "w"), delimiter="\t", lineterminator="\n").writerows([*k, g] for k, g in zip(want, got) if g)
print("folds verified", len(want) - len(miss), "of", len(want), "missing", miss[:5]); sys.exit(bool(miss))
P
run() { python3 $R/code/benchmarks/src/spaa27_experiments/run_rf_vs_libraries.py --datasets datasets.csv --box $BOX --resolved resolved_folds.tsv \
  --bin $BIN --lib_python $HOME/gbdt_venv/bin/python --out $R --git $GIT "$@"; }
[ "${2:-}" = check ] && { log "check ok smt=$(cat /sys/devices/system/cpu/smt/control) nproc=$(nproc)"; exit 0; }
log "start smt=$(cat /sys/devices/system/cpu/smt/control) nproc=$(nproc) load=$(cut -d' ' -f1 /proc/loadavg)"
run --phase timing > logs/timing.out 2>&1; rc=$?; log "timing rc=$rc"; [ $rc = 0 ] || { sudo shutdown -h +90; exit 1; }
run --phase accuracy > logs/accuracy.out 2>&1; log "accuracy rc=$?"; log DONE; sudo shutdown -h +60 "rf run done"
