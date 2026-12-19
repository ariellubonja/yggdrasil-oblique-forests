#!/usr/bin/env bash
# ariel-spaa-ew-2 (m7i.metal-24xl, 48 cores): EW vs Random binning tests. Outputs under ~/ew_verify (mirrored to
# ariel_notes/results/2026-12-11_ew_timing_verification/x86). Arms: rand_scalar (scalar bin), rand_vec, ew (stock),
# ew_v1/2/3 (measurement-only variants). Reps outer, arms inner (interleaved).
set -uo pipefail
V=~/ew_verify; BIN=$V/bin; REC=~/spo_vs_gbt/bin_head_revert_fma/default
GMSC=/home/ubuntu/yggdrasil-oblique-forests/benchmarks/data/tabarena_binary_csv/GiveMeSomeCredit/train.csv
PINS="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
dsargs() { case $1 in
  GMSC) echo "--input_mode csv --train_csv $GMSC --label_col label";;
  trunk32) echo "--input_mode trunk --rows=1000000 --cols=32";;
  trunk512) echo "--input_mode trunk --rows=1000000 --cols=512";; esac; }
armbin() { local p=${2:-}; case $1 in rand_scalar) echo "${p}scalar Random";; rand_vec) echo "${p}default Random";; ew) echo "${p}default EW";; ew_sb) echo "${p}scalar EW";;
  ew_v1|ew_v2|ew_v3) echo "${p}$1 EW";; esac; }
run() { # ds depth bins arm trees log prefix(bin name prefix) [wrapper...]
  local ds=$1 d=$2 bins=$3 arm=$4 trees=$5 log=$6 pre=$7; shift 7
  read b t <<<"$(armbin $arm "$pre")"; [ "$b" = default ] && b=$REC || b=$BIN/$b
  [ "$t" = EW ] && t="Equal Width"
  "$@" $b $(dsargs $ds) --num_trees=$trees --num_threads=48 --seed=1 --feature_split_type Oblique \
    --numerical_split_type "$t" --histogram_num_bins $bins --tree_depth=$d --min_examples=1 \
    --compute_oob_performances=false $PINS > $log 2>&1
  grep -o "Training block took: [0-9.e+-]*" $log | awk '{print $4}'; }
ARMS="rand_scalar rand_vec ew ew_v1 ew_v2 ew_v3"
timing() { # ds depth bins reps
  mkdir -p $V/timing_logs
  for rep in $(seq 1 $4); do for arm in $ARMS; do
    s=$(run $1 $2 $3 $arm 240 $V/timing_logs/$1_d$2_b$3_${arm}_r$rep.log "")
    echo "$1,$2,$3,$arm,$rep,$s" | tee -a $V/timing.csv
  done; done; }
chrono() { # ds depth bins
  mkdir -p $V/chrono_logs
  for arm in rand_scalar rand_vec ew ew_v2 ew_v3; do
    s=$(run $1 $2 $3 $arm 48 $V/chrono_logs/$1_d$2_b$3_$arm.log fine_ep_)
    echo "chrono $1 d$2 b$3 $arm train_s=$s"
  done; }
perfstat() { # ds depth bins
  mkdir -p $V/perf_logs
  for arm in rand_scalar rand_vec ew ew_v2 ew_v3; do
    s=$(run $1 $2 $3 $arm 240 $V/perf_logs/$1_d$2_b$3_$arm.log "" sudo perf stat -e cycles,instructions,branches,branch-misses -o $V/perf_logs/$1_d$2_b$3_$arm.perf)
    echo "perf $1 d$2 b$3 $arm train_s=$s"
  done; }
case ${1:-all} in
 phase1)  # quick, highest priority: GMSC inversion + chrono + perf
  [ -f $V/timing.csv ] || echo "dataset,max_depth,bins,arm,rep,train_s" > $V/timing.csv
  for d in 6 10 -1; do timing GMSC $d 64 7; done
  for d in 6 10; do chrono GMSC $d 64; done
  chrono trunk32 6 64; chrono trunk32 -1 64
  perfstat GMSC 6 64; perfstat trunk32 6 64
  timing trunk32 6 64 3; timing trunk32 10 64 3
  echo PHASE1_DONE $(date -u +%FT%TZ);;
 phase2)  # adds ew_sb = stock EW in the scalar binary (Index inlined there)
  ARMS="$ARMS ew_sb"
  for d in 6 10; do timing GMSC $d 64 5; done
  timing trunk32 6 64 2
  timing trunk32 -1 64 3
  timing trunk512 6 64 3; timing trunk512 10 64 2
  for d in 6 10 -1; do timing GMSC $d 256 7; done
  timing trunk32 6 256 3; timing trunk32 -1 256 2
  chrono trunk512 6 64; chrono GMSC 6 256; chrono trunk32 6 256
  echo PHASE2_DONE $(date -u +%FT%TZ);;
  phase3) chrono trunk32 -1 256; echo PHASE3_DONE $(date -u +%FT%TZ);;
esac
