#!/usr/bin/env bash
# ariel-spaa-ew-2 (m7i.metal-24xl, 48 cores, SMT off, turbo on): EW binning lower bound, in-situ runs.
# Second phase: 16-lane MinMax variants (BIN_SIMD_MINMAX). Outputs under ~/ew_lb (mirrored to ariel_notes/results/2026-12-12_ew_binning_lower_bound/x86).
# Arms are "<binary>:<R|EW>". Same flags and cells as the 2026-12-11 cycle breakdown (sqrt(F) projections, 64 bins).
set -uo pipefail
V=~/ew_lb; NB=$V/bin; PB=~/ew_cycles/bin; OB=~/ew_verify/bin; REC=~/spo_vs_gbt/bin_head_revert_fma/default
GMSC=/home/ubuntu/yggdrasil-oblique-forests/benchmarks/data/tabarena_binary_csv/GiveMeSomeCredit/train.csv
PINS="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
dsargs() { case $1 in
  GMSC) echo "--input_mode csv --train_csv $GMSC --label_col label";;
  trunk32) echo "--input_mode trunk --rows=1000000 --cols=32";;
  trunk512) echo "--input_mode trunk --rows=1000000 --cols=512";; esac; }
binpath() { case $1 in default) echo $REC;; fine_ep_*|ew_v*|scalar) echo $OB/$1;; blk*|f_blk*|inl_v2_mm|f_inl_v2_mm) echo $NB/$1;; *) echo $PB/$1;; esac; }
run() { # arm ds depth bins trees threads log [extra flags/wrapper via env WRAP, EXTRA]
  local arm=$1 ds=$2 d=$3 bins=$4 trees=$5 thr=$6 log=$7
  local b=$(binpath ${arm%%:*}) t=Random; [ "${arm##*:}" = EW ] && t="Equal Width"
  ${WRAP:-} $b $(dsargs $ds) --num_trees=$trees --num_threads=$thr --seed=1 --feature_split_type Oblique \
    --numerical_split_type "$t" --histogram_num_bins $bins --tree_depth=$d --min_examples=1 \
    --compute_oob_performances=false $PINS ${EXTRA:-} > $log 2>&1
  grep -o "Training block took: [0-9.e+-]*" $log | awk '{print $4}'; }
PSTAT="cycles,instructions,task-clock,branches,branch-misses,L1-dcache-loads,L1-dcache-load-misses"
FINE="f_inl_v2:R f_inl_v2:EW f_null2p:EW f_simdlean2p_v2:EW f_blk0:EW f_blk0_null:EW f_blk512:EW"
T_BASE="default:R inl_v2:EW inl_v3:EW lean_v2:EW simdlean2p_v2:EW blk512:EW blk512_nocorr:EW blk512_dupL1:EW blk512_dupU1:EW"
IDENT="default:EW inl_v2:EW simdlean2p_v2:EW blk512:EW blk0:EW blk512_t4:EW blk512_dupL1:EW blk512_dupL2:EW blk512_dupU1:EW blk512_nocorr:EW inl_v3:EW"
chrono() { # ds depth bins trees threads
  mkdir -p $V/chrono_logs
  for arm in $FINE; do n=$1_d$2_b$3_t$5_${arm/:/_}
    s=$(WRAP="sudo perf stat -e $PSTAT -o $V/chrono_logs/$n.perf" run $arm $1 $2 $3 $4 $5 $V/chrono_logs/$n.log)
    echo "chrono $n train_s=$s"; done; }
timing() { # ds depth bins reps ; arms from $ARMS
  mkdir -p $V/timing_logs; [ -f $V/timing_mm.csv ] || echo "dataset,max_depth,bins,arm,rep,train_s" > $V/timing_mm.csv
  for rep in $(seq 1 $4); do for arm in $ARMS; do
    s=$(run $arm $1 $2 $3 240 48 $V/timing_logs/$1_d$2_b$3_${arm/:/_}_r$rep.log)
    echo "$1,$2,$3,$arm,$rep,$s" | tee -a $V/timing_mm.csv; done; done; }
ident() { # ds depth : model md5 of every arm; default:EW is stock EW (the paper binary)
  mkdir -p $V/ident
  for arm in $IDENT; do n=$1_d$2_${arm/:/_}; rm -rf $V/ident/m_$n
    EXTRA="--model_out_dir $V/ident/m_$n" run $arm $1 $2 64 48 48 $V/ident/$n.log > /dev/null
    echo "$(find $V/ident/m_$n -type f -name 'nodes*' | sort | xargs cat | md5sum | cut -d' ' -f1)  $n"; rm -rf $V/ident/m_$n
  done | tee -a $V/model_nodes_md5_mm.txt; }
identgate() { # SIMD MinMax arms must equal the paper binary of the same split type on every cell
  local bad=0
  for cell in trunk32_d8 GMSC_d10 trunk512_d10; do
    for pair in "inl_v2_mm_R default_R" "inl_v2_mm_EW default_EW" "blk512_mm_EW default_EW"; do set -- $pair
      ref=$(grep " ${cell}_$2$" $V/model_nodes_md5_mm.txt | tail -1 | cut -d' ' -f1)
      m=$(grep " ${cell}_$1$" $V/model_nodes_md5_mm.txt | tail -1 | cut -d' ' -f1)
      [ -n "$ref" ] && [ "$m" = "$ref" ] || { echo "IDENT MISMATCH $cell $1 $m vs $2 $ref"; bad=1; }
    done; done
  [ $bad -eq 0 ] && echo IDENT_OK || echo IDENT_FAILED; return $bad; }
case ${1:-} in
 ident) IDENT="default:R default:EW inl_v2_mm:R inl_v2_mm:EW blk512_mm:EW"
        ident trunk32 8; ident GMSC 10; ident trunk512 10; identgate; echo IDENT_DONE;;
 chrono) FINE="f_inl_v2_mm:R f_inl_v2_mm:EW f_blk512_mm:EW"
         chrono trunk512 10 64 48 48; chrono trunk32 6 64 48 48; chrono trunk32 -1 64 48 48; chrono trunk32 6 64 2 1; echo CHRONO_DONE;;
 timing) ARMS="default:R inl_v2_mm:R blk512:EW blk512_mm:EW"
         timing trunk512 10 64 3; timing trunk32 6 64 3; timing GMSC 6 64 5; timing trunk32 -1 64 3; echo TIMING_DONE $(date -u +%FT%TZ);;
esac
