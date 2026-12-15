#!/usr/bin/env bash
# HIGGS RF T=128, 640 trees: 96/32 bind vs 64/64 bind vs 96/32 interleave. Samples per-node RSS (numastat -p) and per-node CPU busy every 15 s.
set -uo pipefail
B=$HOME/spo_vs_gbt/bin_top/default; D=$HOME/yggdrasil-oblique-forests/benchmarks/data; O=$HOME/spo_vs_gbt/numa_probe; mkdir -p $O; CSV=$O/numa_probe.csv
[ "$(nproc)" = 192 ] && [ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)" = 0 ] || { echo "BAD: SMT/turbo"; exit 2; }
echo "arm,threads,trees,cpunodes,mempolicy,peak_rss_kb,train_s,wall_s,exit,utc" > $CSV
SPO=(--tree_depth=-1 --min_examples=1 --feature_split_type Oblique --numerical_split_type 'Dynamic Random Histogram' --histogram_num_bins 64
  --dynamic_split_threshold 250 --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5 --seed=1
  --compute_oob_performances=false --label_col class --input_mode csv --train_csv $D/HIGGS_train_10500k.csv)
for c in "bind9632 0,1,2,3 --membind=0,1,2,3" "bind6464 0,1,3,4 --membind=0,1,3,4" "ilv9632 0,1,2,3 --interleave=0,1,2,3"; do
  set -- $c; A=$1; n=$2; mp=$3; T=128; L=$O/$A; t0=$(date +%s.%N)
  /usr/bin/time -v numactl --cpunodebind=$n $mp $B --num_threads=$T --num_trees=$((5*T)) "${SPO[@]}" > $L.log 2> $L.err &
  tp=$!; sleep 2; pid=$(pgrep -P $tp)
  while kill -0 $tp 2>/dev/null; do
    { echo "=== $(date -u +%FT%TZ)"; numastat -p $pid 2>/dev/null | grep -E 'Node|Total'
      mpstat -N ALL 1 1 2>/dev/null | grep -E '^Average' ; } >> $L.numa; sleep 13; done
  wait $tp
  echo "$A,$T,$((5*T)),\"$n\",$mp,$(grep -oP 'Maximum resident set size \(kbytes\): \K[0-9]+' $L.err),$(grep -ohP 'Training block took:\s*\K[0-9.]+' $L.log $L.err | tail -1),$(echo "$(date +%s.%N)-$t0" | bc),$(grep -oP 'Exit status: \K[0-9]+' $L.err),$(date -u +%FT%TZ)" >> $CSV
done
echo NUMA_DONE
