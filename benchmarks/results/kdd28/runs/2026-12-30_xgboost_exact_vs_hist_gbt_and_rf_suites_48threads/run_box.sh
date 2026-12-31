#!/bin/bash
# Usage: run_box.sh   (reads gbt_box.csv, rf_box.csv = this box's datasets). Timing alone on the box first, then the packed score cells.
set -u; N=2026-12-30_xgboost_exact_vs_hist_gbt_and_rf_suites_48threads; R=$HOME/results/$N; cd $R; mkdir -p logs
log() { echo "$(date -u +%FT%TZ) $*" >> logs/progress.log; }
sudo shutdown -c 2>/dev/null; sudo shutdown -h +${BACKSTOP:-1500} backstop 2>/dev/null
sudo -n systemctl mask --now apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1; echo off | sudo -n tee /sys/devices/system/cpu/smt/control >/dev/null
pgrep -f '[r]un_xgboost_exact.py' >/dev/null && { log "STOP already running"; exit 1; }
log "start smt=$(cat /sys/devices/system/cpu/smt/control) nproc=$(nproc) no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo) load=$(cut -d' ' -f1 /proc/loadavg)"
run() { $HOME/gbdt_venv/bin/python code/benchmarks/src/spaa27_experiments/run_xgboost_exact.py --resolved resolved_folds.tsv --out $R "$@"; }
for ph in timing accuracy; do for fam in gbt rf; do
  [ -s ${fam}_box.csv ] || continue
  run --phase $ph --family $fam --datasets ${fam}_box.csv > logs/${ph}_$fam.out 2>&1; log "$ph $fam rc=$?"
done; done
log DONE; sudo shutdown -c 2>/dev/null; sudo shutdown -h +45 "xgb exact done"
