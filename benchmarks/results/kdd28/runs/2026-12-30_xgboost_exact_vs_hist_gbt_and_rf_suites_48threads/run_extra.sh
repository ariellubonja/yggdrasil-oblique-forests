#!/bin/bash
# The 3 Large-scale sets Table 1 times but has no library scores for: GBT hist + exact, fold 0, 3 repeats, 48 threads, box alone.
cd $(dirname $0); mkdir -p extra logs; log() { echo "$(date -u +%FT%TZ) $*" >> logs/progress_extra.log; }
sudo shutdown -c 2>/dev/null; sudo shutdown -h +420 backstop 2>/dev/null
sudo -n systemctl mask --now apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1; echo off | sudo -n tee /sys/devices/system/cpu/smt/control >/dev/null
P=$HOME/results/2026-12-28_gbdt_libraries_vs_ydf_spo_aa_timing_48threads; : > resolved_extra.tsv
for d in mslr_web30k nbaiot bosch; do for p in train test; do
  c=$(awk -F'\t' -v k=kdd28_wide_tall_candidates/$d -v p=$p '$1==k&&$2==0&&$3==p{print $4}' $P/resolved_folds.tsv | head -1); e=$(awk -F'\t' -v k=kdd28_wide_tall_candidates/$d -v p=$p '$1==k&&$2==0&&$3==p{print $5}' $P/expected_sha.tsv | head -1)
  [ -n "$e" ] && [ "$(sha256sum $c | cut -d' ' -f1)" = "$e" ] && printf 'kdd28_wide_tall_candidates/%s\t0\t%s\t%s\n' $d $p $c >> resolved_extra.tsv; done; done
log "start smt=$(cat /sys/devices/system/cpu/smt/control) nproc=$(nproc) no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo) hashes $(wc -l < resolved_extra.tsv) of 6"
[ $(wc -l < resolved_extra.tsv) = 6 ] || { log "STOP hashes"; sudo shutdown -c; sudo shutdown -h +20; exit 1; }
for d in mslr_web30k nbaiot bosch; do $HOME/gbdt_venv/bin/python code/benchmarks/src/spaa27_experiments/run_xgboost_exact.py --resolved resolved_extra.tsv --out extra --phase timing --family gbt --datasets gbt_extra.csv --only $d >> logs/extra.out 2>&1; log "$d rc=$?"; done
log DONE; sudo shutdown -c 2>/dev/null; sudo shutdown -h +60 "extra done"
