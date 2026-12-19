#!/usr/bin/env bash
# ariel-spaa-ew-2 (m7i.metal-24xl, 48 cores, SMT off, turbo on): where do the cycles of the histogram Assign loop go?
# Outputs under ~/ew_cycles (mirrored to ariel_notes/results/2026-12-11_ew_vs_vec_binning_cycle_breakdown/x86).
# Arms are "<binary>:<R|EW>". Same flags as the 2026-12-11 EW timing verification (sqrt(F) projections, 64 bins).
set -uo pipefail
V=~/ew_cycles; NB=$V/bin; OB=~/ew_verify/bin; REC=~/spo_vs_gbt/bin_head_revert_fma/default
GMSC=/home/ubuntu/yggdrasil-oblique-forests/benchmarks/data/tabarena_binary_csv/GiveMeSomeCredit/train.csv
PINS="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
dsargs() { case $1 in
  GMSC) echo "--input_mode csv --train_csv $GMSC --label_col label";;
  trunk32) echo "--input_mode trunk --rows=1000000 --cols=32";;
  trunk512) echo "--input_mode trunk --rows=1000000 --cols=512";; esac; }
binpath() { case $1 in default) echo $REC;; fine_ep_*|ew_v*|scalar) echo $OB/$1;; *) echo $NB/$1;; esac; }
run() { # arm ds depth bins trees threads log [extra flags/wrapper via env WRAP, EXTRA]
  local arm=$1 ds=$2 d=$3 bins=$4 trees=$5 thr=$6 log=$7
  local b=$(binpath ${arm%%:*}) t=Random; [ "${arm##*:}" = EW ] && t="Equal Width"
  ${WRAP:-} $b $(dsargs $ds) --num_trees=$trees --num_threads=$thr --seed=1 --feature_split_type Oblique \
    --numerical_split_type "$t" --histogram_num_bins $bins --tree_depth=$d --min_examples=1 \
    --compute_oob_performances=false $PINS ${EXTRA:-} > $log 2>&1
  grep -o "Training block took: [0-9.e+-]*" $log | awk '{print $4}'; }
PSTAT="cycles,instructions,task-clock,branches,branch-misses,L1-dcache-loads,L1-dcache-load-misses"
FINE="fine_ep_default:R fine_ep_default:EW fine_ep_ew_v2:EW fine_ep_ew_v3:EW f_inl_v2:R f_inl_v2:EW f_inl_v3:EW f_2p_v2:R f_2p_v2:EW f_2p_v3:EW
 f_lean_v2:R f_lean_v2:EW f_lean_v3:EW f_lean2p_v2:R f_lean2p_v2:EW f_lean2p_v3:EW f_lean2_v2:R f_lean2_v2:EW f_splith_v2:R f_splith_v2:EW"
PLAIN="default:R ew_v2:EW ew_v3:EW inl_v2:R inl_v2:EW inl_v3:EW 2p_v2:R 2p_v2:EW 2p_v3:EW lean_v2:R lean_v2:EW lean_v3:EW
 lean2p_v2:R lean2p_v2:EW lean2p_v3:EW lean2_v2:R splith_v2:R simd2p_v2:EW simdlean2p_v2:EW"
FINE2="f_null2p:R f_null2p:EW f_simd2p_v2:EW f_simdlean2p_v2:EW"
chrono() { # ds depth bins trees threads
  mkdir -p $V/chrono_logs
  for arm in $FINE; do n=$1_d$2_b$3_t$5_${arm/:/_}
    s=$(WRAP="sudo perf stat -e $PSTAT -o $V/chrono_logs/$n.perf" run $arm $1 $2 $3 $4 $5 $V/chrono_logs/$n.log)
    echo "chrono $n train_s=$s"; done; }
timing() { # ds depth bins reps
  mkdir -p $V/timing_logs; [ -f $V/timing.csv ] || echo "dataset,max_depth,bins,arm,rep,train_s" > $V/timing.csv
  for rep in $(seq 1 $4); do for arm in $PLAIN; do
    s=$(run $arm $1 $2 $3 240 48 $V/timing_logs/$1_d$2_b$3_${arm/:/_}_r$rep.log)
    echo "$1,$2,$3,$arm,$rep,$s" | tee -a $V/timing.csv; done; done; }
ident() { # ds depth : model identity of every variant vs its reference arm
  mkdir -p $V/ident
  for arm in $PLAIN; do n=$1_d$2_${arm/:/_}; rm -rf $V/ident/m_$n
    EXTRA="--model_out_dir $V/ident/m_$n" run $arm $1 $2 64 48 48 $V/ident/$n.log > /dev/null
    echo "$(find $V/ident/m_$n -type f -name 'nodes*' | sort | xargs cat | md5sum | cut -d' ' -f1)  $n"; rm -rf $V/ident/m_$n
  done | tee -a $V/model_nodes_md5.txt; }
perfrec() { # ds depth bins trees event ; samples per symbol + annotated histogram finder (and Index if out of line)
  mkdir -p $V/perf; local ev=${5:-cycles}
  for arm in ${PERF_ARMS:-default:R default:EW ew_v2:EW ew_v3:EW inl_v2:R inl_v2:EW inl_v3:EW 2p_v2:R 2p_v2:EW 2p_v3:EW lean_v2:R lean_v2:EW lean_v3:EW simd2p_v2:EW}; do
    n=$1_d$2_b$3_${arm/:/_}.$ev; d=$V/perf/$n.data
    s=$(WRAP="sudo perf record -q -F 1999 -e $ev:pp -o $d" run $arm $1 $2 $3 $4 48 $V/perf/$n.log)
    sudo perf report -i $d --stdio --sort symbol 2>/dev/null | grep -v '^$' | head -45 > $V/perf/$n.report.txt
    # all symbols hottest first; keep the first 3 (histogram finder, ProjectionEvaluator, Index if out of line)
    sudo perf annotate -i $d --stdio --no-source 2>/dev/null | awk '/^ Percent \|/{c++} c<=3' | grep -v '^ *0.00 :.*nop' | cut -c1-150 > $V/perf/$n.annot.txt
    sudo rm -f $d; echo "perf $n train_s=$s $(wc -l < $V/perf/$n.annot.txt) annot lines"; done; }
mclear() { # single thread, 4 trees: machine clears, cache misses, top-down slots per arm
  mkdir -p $V/mclear
  for arm in default:R inl_v2:R inl_v2:EW inl_v3:EW 2p_v2:R 2p_v2:EW 2p_v3:EW lean_v2:R lean_v2:EW lean_v3:EW lean2_v2:R splith_v2:R simd2p_v2:EW simdlean2p_v2:EW; do
    n=trunk32_d6_b64_t1_${arm/:/_}
    WRAP="sudo perf stat -e cycles,instructions,branches,branch-misses,machine_clears.memory_ordering,machine_clears.count,mem_load_retired.l1_miss,mem_load_retired.l2_miss,mem_load_retired.l3_miss,ld_blocks.store_forward -o $V/mclear/$n.perf" run $arm trunk32 6 64 4 1 $V/mclear/$n.log >/dev/null
    WRAP="sudo perf stat -M TopdownL1 -o $V/mclear/$n.topdown" run $arm trunk32 6 64 4 1 $V/mclear/$n.log2 >/dev/null
    echo "mclear $n $(grep -c . $V/mclear/$n.perf) $(grep -c . $V/mclear/$n.topdown)"; done; }
stats() { for a in stats_v2:R stats_v2:EW stats_v3:EW; do for c in "trunk32 6" "trunk512 10" "trunk32 -1" "GMSC 6"; do set -- $c
    run $a $1 $2 64 48 48 $V/stats_$1_d$2_${a/:/_}.log >/dev/null; echo "$1 d$2 $a $(grep BIN_STATS $V/stats_$1_d$2_${a/:/_}.log)"; done; done | tee $V/bin_stats.txt; }
case ${1:-} in
 ident) PLAIN="$PLAIN lean2_v2:EW splith_v2:EW"; ident trunk32 8; ident GMSC 10; echo IDENT_DONE;;
 chrono) chrono trunk32 6 64 48 48; chrono trunk512 10 64 48 48; chrono trunk32 -1 64 48 48; chrono trunk32 6 64 2 1; echo CHRONO_DONE;;
 perf) rm -rf $V/perf; perfrec trunk32 6 64 240; PERF_ARMS="default:R inl_v2:R inl_v2:EW inl_v3:EW lean_v2:R" perfrec trunk512 10 64 48
   PERF_ARMS="default:R inl_v2:R inl_v3:EW" perfrec trunk32 6 64 240 branch-misses; echo PERF_DONE;;
 ident2) PLAIN="simd2p_v2:EW simdlean2p_v2:EW"; ident trunk32 8; ident GMSC 10; echo IDENT2_DONE;;
 chrono2) FINE=$FINE2; chrono trunk32 6 64 48 48; chrono trunk512 10 64 48 48; chrono trunk32 -1 64 48 48; chrono trunk32 6 64 2 1; echo CHRONO2_DONE;;
 mclear) mclear; echo MCLEAR_DONE;;
 stats) stats; echo STATS_DONE;;
 timing) timing trunk32 6 64 5; timing trunk512 10 64 3; timing trunk32 -1 64 3; timing GMSC 6 64 5; echo TIMING_DONE $(date -u +%FT%TZ);;
esac
