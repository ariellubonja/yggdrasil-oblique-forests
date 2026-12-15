#!/usr/bin/env bash
# SPO-GBT strong scaling over threads, 300 trees, SPAA settings (exponent 0.5, max 1000, density 1.5, Dynamic Random
# Histogram 64, threshold 250), depth 6. Code origin/main 3db9a005 (parallel UpdatePredictions + oblique jobs = min(T, P)).
# numactl-pinned to the first ceil(T/32) NUMA nodes. Datasets outer, threads inner (descending). Resumable.
set -uo pipefail
B=$HOME/spo_vs_gbt/bin_gbtcap/default; D=$HOME/yggdrasil-oblique-forests/benchmarks/data; O=$HOME/spo_vs_gbt/gbtsweep; mkdir -p $O; CSV=$O/sweep.csv
[ "$(nproc)" = 192 ] && [ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)" = 0 ] || { echo "BAD: SMT/turbo"; exit 2; }
[ -f $CSV ] || echo "dataset,threads,trees,nodes,train_s,wall_s,user_s,sys_s,peak_rss_kb,exit,utc" > $CSV
declare -A TR=([SUSY]=$D/SUSY_train_4500k.csv [HIGGS]=$D/HIGGS_train_10500k.csv [YT8M]=$D/youtube8m/youtube8m_video_train.csv)
GBT=(--ensemble_method Boosting --num_trees=300 --tree_depth=6 --min_examples=5 --seed=1 --compute_oob_performances=false
  --label_col class --input_mode csv --feature_split_type Oblique --numerical_split_type 'Dynamic Random Histogram'
  --histogram_num_bins 64 --dynamic_split_threshold 250 --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5)
nodes() { local k=$(( ($1 + 31) / 32 )); seq -s, 0 $((k-1)); }
g() { grep -oP "$1" $2 | head -1; }
cell() { # ds T
  local ds=$1 T=$2 n=$(nodes $2) L=$O/${1}_T${2}
  grep -q "^$ds,$T,300,.*,0,[0-9T:-]*Z$" $CSV && return
  local t0=$(date +%s.%N)
  /usr/bin/time -v numactl --cpunodebind=$n --membind=$n $B --train_csv ${TR[$ds]} --num_threads=$T "${GBT[@]}" > $L.log 2> $L.err
  echo "$ds,$T,300,\"$n\",$(grep -ohP 'Training block took:\s*\K[0-9.]+' $L.log $L.err | tail -1),$(echo "$(date +%s.%N)-$t0" | bc),$(g 'User time \(seconds\): \K[0-9.]+' $L.err),$(g 'System time \(seconds\): \K[0-9.]+' $L.err),$(g 'Maximum resident set size \(kbytes\): \K[0-9]+' $L.err),$(g 'Exit status: \K[0-9]+' $L.err),$(date -u +%FT%TZ)" >> $CSV
}
for ds in SUSY HIGGS YT8M; do
  $B --train_csv ${TR[$ds]} --num_threads=192 "${GBT[@]}" --print_params_only > $O/params_$ds.txt 2>&1 || { echo "BAD: params $ds"; exit 2; }
  cat ${TR[$ds]} > /dev/null
  for T in 192 128 96 64 48 32 16 8 2 4 1; do cell $ds $T; done  # 4 between 2 and 1: no hour under the 1 % idle alarm
done
echo SWEEP_DONE
