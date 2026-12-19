#!/usr/bin/env bash
# ariel-spaa-ew-2: repeats of vec+MinMax vs blk512+MinMax (trunk512 d10, 64 bins, 48 threads), interleaved arms.
# Chrono at 48 and 240 trees (per-scope spread, same-run NodeTrain vs train_s), plain timing at 240 trees x 10.
set -uo pipefail
V=~/ew_lb; cd $V
source <(sed -n '/^V=/,/^PSTAT=/p' x86_run_tests_v3_minmax.sh)
{
echo "REP_START $(date -u +%FT%TZ) $(uptime)"
for trees in 48 240; do for rep in 1 2 3 4 5; do
  [ $trees = 240 ] && [ $rep -gt 3 ] && continue
  D=$V/rep_chrono/trees$trees/r$rep; mkdir -p $D
  for arm in f_inl_v2_mm:R f_blk512_mm:EW; do n=trunk512_d10_b64_t48_${arm/:/_}
    s=$(WRAP="sudo perf stat -e $PSTAT -o $D/$n.perf" run $arm trunk512 10 64 $trees 48 $D/$n.log)
    echo "chrono trees=$trees rep=$rep $arm train_s=$s"; done; done; done
C=$V/rep_timing.csv; [ -f $C ] || echo "dataset,max_depth,bins,arm,rep,train_s" > $C
mkdir -p $V/rep_timing_logs
for rep in $(seq 1 10); do for arm in default:R inl_v2_mm:R blk512_mm:EW; do
  s=$(run $arm trunk512 10 64 240 48 $V/rep_timing_logs/trunk512_${arm/:/_}_r$rep.log)
  echo "trunk512,10,64,$arm,$rep,$s" | tee -a $C; done; done
echo "REP_ALL_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a $V/run_rep.log
