#!/usr/bin/env bash
# RF weak scaling: trees = 5 x threads, T in {1..192}, HIGGS / SUSY / YouTube-8M (datasets outer), SPAA settings.
# m8i.metal-96xl, SMT off, turbo on. NUMA: CPUs and memory bound to the first ceil(T/32) nodes (numactl).
set -uo pipefail
B=$HOME/spo_vs_gbt/bin_top/default; D=$HOME/yggdrasil-oblique-forests/benchmarks/data; O=$HOME/spo_vs_gbt/weak; mkdir -p $O
CSV=$O/weak.csv; [[ -s $CSV ]] || echo "dataset,threads,trees,nodes,peak_rss_kb,train_s,wall_s,rc,killed_low_mem,utc" > $CSV
SPO=(--tree_depth=-1 --min_examples=1 --feature_split_type Oblique --numerical_split_type 'Dynamic Random Histogram' --histogram_num_bins 64
  --dynamic_split_threshold 250 --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5 --seed=1
  --compute_oob_performances=false --label_col class --input_mode csv)
NPN=$(numactl --hardware | awk '/node 0 cpus:/{print NF-3}')   # cores per NUMA node
done_cell() { grep -q "^$1,$2,$3," $CSV; }
run() { # run <ds> <csv> <T>
  local ds=$1 tr=$2 T=$3 N=$((5*$3)); done_cell $ds $T $N && return
  local k=$(( (T + NPN - 1) / NPN )) nodes; nodes=$(seq -s, 0 $((k-1)))
  local L=$O/${ds}_T${T}_N${N}; local t0=$(date +%s.%N) kill=0
  /usr/bin/time -v numactl --cpunodebind=$nodes --membind=$nodes $B --train_csv $tr --num_threads=$T --num_trees=$N "${SPO[@]}" > $L.log 2> $L.err &
  local tp=$!
  while kill -0 $tp 2>/dev/null; do
    local free=0; for n in ${nodes//,/ }; do free=$(( free + $(awk '/MemFree|FilePages/{s+=$4} END{print s}' /sys/devices/system/node/node$n/meminfo) )); done
    if (( free < 4194304 )); then pkill -9 -f bin_top/default; kill=1; fi; sleep 5; done   # bound nodes: free + page cache < 4 GB
  wait $tp; local rc=$?
  echo "$ds,$T,$N,\"$nodes\",$(grep -oP 'Maximum resident set size \(kbytes\): \K[0-9]+' $L.err),$(grep -ohP 'Training block took:\s*\K[0-9.]+' $L.log $L.err | tail -1),$(echo "$(date +%s.%N)-$t0" | bc),$rc,$kill,$(date -u +%FT%TZ)" >> $CSV; }
[[ $NPN == 32 && $(nproc) == 192 && $(cat /sys/devices/system/cpu/intel_pstate/no_turbo) == 0 ]] || { echo "STOP: need SMT off (192), 32 cores/node and turbo on"; exit 2; }
TS="1 2 4 8 16 32 48 64 96 128 192"
for T in $TS; do run HIGGS $D/HIGGS_train_10500k.csv $T; done
for T in $TS; do run SUSY $D/SUSY_train_4500k.csv $T; done
for T in $TS; do run YT8M $D/youtube8m/youtube8m_video_train.csv $T; done
echo "WEAK_DONE $(date -u +%FT%TZ)"
