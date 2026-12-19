#!/usr/bin/env bash
# ariel-spaa-ew-2: does the end-to-end ranking depend on trees per thread? trunk32 d6 b64, 48 threads, 48 / 240 / 960 trees.
# Records train_s and CPU seconds (user+sys from /usr/bin/time) so idle pool time shows up as cpu_s / (48 * train_s) < 1.
set -uo pipefail
V=~/ew_cycles; NB=$V/bin; REC=~/spo_vs_gbt/bin_head_revert_fma/default; mkdir -p $V/treecount
PINS="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
echo "trees,arm,rep,train_s,cpu_s" > $V/treecount.csv
for trees in 48 240 960; do for rep in 1 2 3; do
for arm in default:R inl_v2:R lean_v2:R inl_v2:EW lean_v2:EW inl_v3:EW lean_v3:EW simd2p_v2:EW simdlean2p_v2:EW; do
  b=$NB/${arm%%:*}; [ "${arm%%:*}" = default ] && b=$REC; t=Random; [ "${arm##*:}" = EW ] && t="Equal Width"; log=$V/treecount/t${trees}_${arm/:/_}_r$rep.log
  /usr/bin/time -f "CPU %U %S" $b --input_mode trunk --rows=1000000 --cols=32 --num_trees=$trees --num_threads=48 --seed=1 --feature_split_type Oblique --histogram_num_bins 64 \
    --tree_depth=6 --min_examples=1 --compute_oob_performances=false $PINS --numerical_split_type "$t" > $log 2>&1
  echo "$trees,$arm,$rep,$(grep -o 'Training block took: [0-9.e+-]*' $log | awk '{print $4}'),$(awk '/^CPU/{print $2+$3}' $log)" | tee -a $V/treecount.csv
done; done; done
echo TREECOUNT_DONE
