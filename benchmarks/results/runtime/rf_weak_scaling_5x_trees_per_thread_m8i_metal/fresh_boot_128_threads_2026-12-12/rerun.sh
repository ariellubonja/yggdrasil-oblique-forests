#!/usr/bin/env bash
# After numa_probe: fresh reruns of the sweep's YT8M T=128/192 and HIGGS T=96 cells (same args as weak.sh).
set -uo pipefail
until grep -q NUMA_DONE ~/numa_probe.log 2>/dev/null; do sleep 20; done
B=$HOME/spo_vs_gbt/bin_top/default; D=$HOME/yggdrasil-oblique-forests/benchmarks/data; O=$HOME/spo_vs_gbt/numa_probe; CSV=$O/rerun.csv
echo "dataset,threads,trees,nodes,peak_rss_kb,train_s,wall_s,exit,utc" > $CSV
SPO=(--tree_depth=-1 --min_examples=1 --feature_split_type Oblique --numerical_split_type 'Dynamic Random Histogram' --histogram_num_bins 64
  --dynamic_split_threshold 250 --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5 --seed=1
  --compute_oob_performances=false --label_col class --input_mode csv)
for c in "YT8M youtube8m/youtube8m_video_train.csv 128 0,1,2,3" "YT8M youtube8m/youtube8m_video_train.csv 192 0,1,2,3,4,5" "HIGGS HIGGS_train_10500k.csv 96 0,1,2"; do
  set -- $c; ds=$1; tr=$D/$2; T=$3; n=$4; L=$O/rerun_${ds}_T$T; t0=$(date +%s.%N)
  /usr/bin/time -v numactl --cpunodebind=$n --membind=$n $B --train_csv $tr --num_threads=$T --num_trees=$((5*T)) "${SPO[@]}" > $L.log 2> $L.err
  echo "$ds,$T,$((5*T)),\"$n\",$(grep -oP 'Maximum resident set size \(kbytes\): \K[0-9]+' $L.err),$(grep -ohP 'Training block took:\s*\K[0-9.]+' $L.log $L.err | tail -1),$(echo "$(date +%s.%N)-$t0" | bc),$(grep -oP 'Exit status: \K[0-9]+' $L.err),$(date -u +%FT%TZ)" >> $CSV
done
echo RERUN_DONE
