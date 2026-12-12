#!/usr/bin/env bash
# Cross-socket hypothesis test after the sweep: HIGGS T=64 on nodes 0,3 (vs 0,1) and T=128 on 0,1,3,4 (vs 0-3). Same args as weak.sh.
set -uo pipefail
until grep -q WEAK_DONE ~/weak.log 2>/dev/null; do sleep 30; done
B=$HOME/spo_vs_gbt/bin_top/default; D=$HOME/yggdrasil-oblique-forests/benchmarks/data; O=$HOME/spo_vs_gbt/weak; CSV=$O/socket_test.csv
echo "dataset,threads,trees,nodes,peak_rss_kb,train_s,wall_s,exit,utc" > $CSV; numactl --hardware | sed -n '/distances/,$p' > $O/numa_distances.txt
SPO=(--tree_depth=-1 --min_examples=1 --feature_split_type Oblique --numerical_split_type 'Dynamic Random Histogram' --histogram_num_bins 64
  --dynamic_split_threshold 250 --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5 --seed=1
  --compute_oob_performances=false --label_col class --input_mode csv --train_csv $D/HIGGS_train_10500k.csv)
for c in "64 0,3" "128 0,1,3,4"; do set -- $c; T=$1; n=$2; L=$O/socket_HIGGS_T${T}_n${n//,/}; t0=$(date +%s.%N)
  /usr/bin/time -v numactl --cpunodebind=$n --membind=$n $B --num_threads=$T --num_trees=$((5*T)) "${SPO[@]}" > $L.log 2> $L.err
  echo "HIGGS,$T,$((5*T)),\"$n\",$(grep -oP 'Maximum resident set size \(kbytes\): \K[0-9]+' $L.err),$(grep -ohP 'Training block took:\s*\K[0-9.]+' $L.log $L.err | tail -1),$(echo "$(date +%s.%N)-$t0" | bc),$(grep -oP 'Exit status: \K[0-9]+' $L.err),$(date -u +%FT%TZ)" >> $CSV; done
echo SOCKET_DONE
