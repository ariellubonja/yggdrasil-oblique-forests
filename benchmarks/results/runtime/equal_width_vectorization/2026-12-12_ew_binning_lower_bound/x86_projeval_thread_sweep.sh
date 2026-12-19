#!/usr/bin/env bash
# ariel-spaa-ew-2: why ProjEval grows under blk512 EW. Thread sweep (trees = threads, one tree per thread) + DRAM traffic
# (uncore IMC CAS counts, 1 s intervals, system-wide). Arms: vec Random (f_inl_v2:R) vs blk512 EW (f_blk512:EW), scalar MinMax.
set -uo pipefail
V=~/ew_lb; cd $V
source <(sed -n '/^V=/,/^PSTAT=/p' x86_run_tests_v3_minmax.sh)
IMC="uncore_imc/cas_count_read/,uncore_imc/cas_count_write/"
{
echo "SWEEP_START $(date -u +%FT%TZ) $(uptime)"; echo "IMC=$IMC"
for rep in 1 2 3; do for thr in 6 12 24 48; do
  D=$V/sweep/t$thr/r$rep; mkdir -p $D
  for arm in f_inl_v2:R f_blk512:EW; do n=trunk512_d10_b64_t${thr}_${arm/:/_}
    s=$(WRAP="sudo perf stat -a -I 1000 -x, -e $IMC -o $D/$n.imc" run $arm trunk512 10 64 $thr $thr $D/$n.log)
    echo "sweep thr=$thr rep=$rep $arm train_s=$s"; done; done; done
echo "SWEEP_ALL_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a $V/run_sweep.log
