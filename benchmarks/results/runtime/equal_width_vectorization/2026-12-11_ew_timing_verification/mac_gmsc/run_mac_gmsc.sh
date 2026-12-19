#!/usr/bin/env bash
# Mac (arm64, Random = scalar std::upper_bound): GiveMeSomeCredit EW vs Random, fine-EP chrono, 1 thread, 20 trees.
cd "$(dirname "$0")/../../../.."
R=ariel_notes/results/2026-12-11_ew_timing_verification
CSV=benchmarks/data/tabarena_binary_csv/GiveMeSomeCredit/train.csv
for d in 6 10 -1; do for bins in 64 256; do for t in "Equal Width" "Random"; do
  tag=$(echo "$t" | tr -d ' ')_${bins}_d${d}
  $R/bin/fine_ep --input_mode csv --train_csv $CSV --label_col label --num_trees=20 --num_threads=1 --seed=1 \
    --feature_split_type Oblique --numerical_split_type "$t" --histogram_num_bins $bins --tree_depth=$d --min_examples=1 \
    --compute_oob_performances=false --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5 \
    > $R/mac_gmsc/chrono_${tag}.log 2>&1
done; done; done
