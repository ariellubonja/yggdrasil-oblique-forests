#!/usr/bin/env bash
# ariel-spaa-ew-2: why is the fused lean-update loop slow end to end at 48 threads (plain builds) when it is fast on 1 thread?
# Whole-process counters at 48 threads, trunk32 d6 b64, 240 trees: cycles, task-clock, HITM/forwarded L3 hits, memory-ordering clears.
set -uo pipefail
V=~/ew_cycles; NB=$V/bin; mkdir -p $V/lean48
PINS="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
for rep in 1 2; do
for arm in inl_v2:R lean_v2:R f_lean_v2:R lean_v2:EW lean_v3:EW inl_v3:EW lean2p_v2:R simdlean2p_v2:EW; do
  b=$NB/${arm%%:*}; t=Random; [ "${arm##*:}" = EW ] && t="Equal Width"; n=trunk32_d6_b64_t48_${arm/:/_}_r$rep
  sudo perf stat -e cycles,instructions,task-clock,machine_clears.memory_ordering,mem_load_l3_hit_retired.xsnp_fwd,mem_load_l3_hit_retired.xsnp_miss,mem_load_retired.l2_miss,mem_load_retired.l3_miss,ld_blocks.address_alias,context-switches \
    -o $V/lean48/$n.perf $b --input_mode trunk --rows=1000000 --cols=32 --num_trees=240 --num_threads=48 --seed=1 --feature_split_type Oblique --histogram_num_bins 64 \
    --tree_depth=6 --min_examples=1 --compute_oob_performances=false $PINS --numerical_split_type "$t" > $V/lean48/$n.log 2>&1
  echo "lean48 $n train_s=$(grep -o 'Training block took: [0-9.e+-]*' $V/lean48/$n.log | awk '{print $4}')"
done; done
echo LEAN48_DONE
