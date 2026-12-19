#!/usr/bin/env bash
# ariel-spaa-ew-2: follow-up counters for the fused-loop penalty (single thread, trunk32 d6 b64, 4 trees, 6 runs per arm (ASLR varies table addresses)).
# 4K-alias load blocks, store-forward blocks, memory-ordering clears, and top-down level 2 (core vs memory bound).
set -uo pipefail
V=~/ew_cycles; NB=$V/bin; REC=~/spo_vs_gbt/bin_head_revert_fma/default; mkdir -p $V/alias
PINS="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
for rep in 1 2 3 4 5 6; do
for arm in default:R inl_v2:R inl_v2:EW inl_v3:EW 2p_v2:R 2p_v2:EW 2p_v3:EW lean_v2:R lean_v2:EW lean_v3:EW lean2p_v2:R simd2p_v2:EW simdlean2p_v2:EW; do
  b=$NB/${arm%%:*}; [ "${arm%%:*}" = default ] && b=$REC; t=Random; [ "${arm##*:}" = EW ] && t="Equal Width"
  n=trunk32_d6_b64_t1_${arm/:/_}_r$rep
  args="--input_mode trunk --rows=1000000 --cols=32 --num_trees=4 --num_threads=1 --seed=1 --feature_split_type Oblique --histogram_num_bins 64 --tree_depth=6 --min_examples=1 --compute_oob_performances=false $PINS"
  sudo perf stat -e cycles,instructions,ld_blocks.address_alias,ld_blocks.store_forward,machine_clears.memory_ordering,uops_issued.any,uops_retired.slots \
    -o $V/alias/$n.perf $b $args --numerical_split_type "$t" > $V/alias/$n.log 2>&1
  [ $rep = 1 ] && [ ! -s $V/alias/$n.topdown2 ] && sudo perf stat -M TopdownL2 -o $V/alias/$n.topdown2 $b $args --numerical_split_type "$t" > /dev/null 2>&1
  echo "alias $n $(grep -E 'cycles|address_alias' $V/alias/$n.perf | awk '{printf "%s ", $1}')"
done; done
echo ALIAS_DONE
