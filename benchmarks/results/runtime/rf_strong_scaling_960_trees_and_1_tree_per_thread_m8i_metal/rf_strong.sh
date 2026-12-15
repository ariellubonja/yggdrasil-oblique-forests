#!/usr/bin/env bash
# SPO-RF strong scaling. Part A: 960 trees at T = 48, 64, 96, 128 (T = 192 reused from the weak sweep, same binary/args).
# CPUs bound to the first ceil(T/32) nodes, memory unbound (960 HIGGS trees ~1 TB > 2 nodes). Part B: trees = T = 1, 2, 4, 8,
# CPUs and memory on node 0. Binary bin_top (e242fa9d, same as the weak sweep, RF unchanged through 3db9a005). Resumable.
set -uo pipefail
B=$HOME/spo_vs_gbt/bin_top/default; D=$HOME/yggdrasil-oblique-forests/benchmarks/data; O=$HOME/spo_vs_gbt/rfstrong; mkdir -p $O
CSV=$O/rf_strong.csv; [[ -s $CSV ]] || echo "part,dataset,threads,trees,cpunodes,membind,peak_rss_kb,train_s,wall_s,user_s,sys_s,rc,killed_low_mem,utc" > $CSV
SPO=(--tree_depth=-1 --min_examples=1 --feature_split_type Oblique --numerical_split_type 'Dynamic Random Histogram' --histogram_num_bins 64
  --dynamic_split_threshold 250 --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5 --seed=1
  --compute_oob_performances=false --label_col class --input_mode csv)
declare -A TR=([HIGGS]=$D/HIGGS_train_10500k.csv [SUSY]=$D/SUSY_train_4500k.csv [YT8M]=$D/youtube8m/youtube8m_video_train.csv)
g() { grep -oP "$1" $2 | head -1; }
run() { # run <part> <ds> <T> <N> <cpunodes> <membind: nodes|none>
  local part=$1 ds=$2 T=$3 N=$4 cn=$5 mb=$6; grep -q "^$part,$ds,$T,$N," $CSV && return
  local L=$O/${part}_${ds}_T${T}_N${N} kill=0 mem=(); [[ $mb != none ]] && mem=(--membind=$mb)
  sync; echo 1 | sudo tee /proc/sys/vm/compact_memory > /dev/null; sleep 5; local t0=$(date +%s.%N)   # undo box state from the last run
  /usr/bin/time -v numactl --cpunodebind=$cn "${mem[@]}" $B --train_csv ${TR[$ds]} --num_threads=$T --num_trees=$N "${SPO[@]}" > $L.log 2> $L.err &
  local tp=$!
  local i=0; while kill -0 $tp 2>/dev/null; do   # whole box: free + page cache < 8 GB. Per-node MemUsed every 30 s (no process lock).
    (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) < 8388608 )) && { pkill -9 -f bin_top/default; kill=1; }
    (( i++ % 6 == 0 )) && echo "$(date +%s) $(awk '/MemUsed/{printf "%d ", $4/1048576}' /sys/devices/system/node/node[0-5]/meminfo)" >> $L.nodemem_gb
    sleep 5; done
  wait $tp; local rc=$?
  echo "$part,$ds,$T,$N,\"$cn\",$mb,$(g 'Maximum resident set size \(kbytes\): \K[0-9]+' $L.err),$(grep -ohP 'Training block took:\s*\K[0-9.]+' $L.log $L.err | tail -1),$(echo "$(date +%s.%N)-$t0" | bc),$(g 'User time \(seconds\): \K[0-9.]+' $L.err),$(g 'System time \(seconds\): \K[0-9.]+' $L.err),$rc,$kill,$(date -u +%FT%TZ)" >> $CSV; }
[[ $(nproc) == 192 && $(cat /sys/devices/system/cpu/intel_pstate/no_turbo) == 0 ]] || { echo "STOP: need SMT off (192) and turbo on"; exit 2; }
for ds in HIGGS SUSY YT8M; do cat ${TR[$ds]} > /dev/null
  for T in 48 64 96 128; do k=$(( (T + 31) / 32 )); run A $ds $T 960 $(seq -s, 0 $((k-1))) none; done
  for T in 1 2 4 8; do run B $ds $T $T 0 0; done
done
echo "RF_STRONG_DONE $(date -u +%FT%TZ)"
