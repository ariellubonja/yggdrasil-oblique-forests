#!/usr/bin/env bash
# ApplyProjection loop-fusion microbenchmark stages (DESIGN.md section 10). SPO-RF at P = ceil(sqrt F) only.
# Usage: run_loop_fusion_microbench.sh m|build|preflight|s0|exitcheck|s1|s2a|s2b|s2r|s3|all|quick
# Env: OUT, WORK, DATASETS, NPROC, PY. `m` runs on the Mac (correctness only, timings never count).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
P=benchmarks/src/microbenchmarks/apply_projection_loop_fusion
ROOT=benchmarks/results/runtime/apply_projection_loop_fusion
OUT=${OUT:-$ROOT/microbench_m7i_spo_rf_sqrtF_four_datasets}
OUT_QUICK=${OUT_QUICK:-$ROOT/first_look_m7i_spo_rf_sqrtF_higgs_youtube8m_levelB_t48}
WORK=${WORK:-ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_work_m7i}  # banks, caches (gitignored)
DATASETS=${DATASETS:-"HIGGS YouTube8M Epsilon Trunk512"}
NPROC=${NPROC:-$(getconf _NPROCESSORS_ONLN)}
PY=${PY:-python3}  # analysis scripts are pure python (the box python has no numpy)
SPAA=(--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5)
HARNESS_RF=(--feature_split_type Oblique --numerical_split_type "Dynamic Random Histogram" --histogram_num_bins 256
  --dynamic_split_threshold 1000 --tree_depth -1 --seed 1 "${SPAA[@]}")
ARMS_A=s_lib,s_copy,s_sorted,c_4row,c_spec,f_anchor,f_batch16,f_batchP,t_tile32,t_tile128,t_tileauto
ARMS_REDUCED=s_lib,s_lib_seq,s_copy,s_sorted,c_4row,f_anchor,t_tileauto  # D.7: datasets with f < 0.29
ARMS_QUICK=s_lib,s_lib_seq,s_copy,s_sorted,f_anchor,f_batchP,t_tileauto
IMC="uncore_imc/cas_count_read/,uncore_imc/cas_count_write/"
NUMA_WRAP=()
WRAP=()
STOP_ON_GATE=1  # `all` stops on a failed bridge or closure. `quick` marks its outputs and goes on (exit 4 at the end)

guard_out() { case "$1" in /tmp/*) echo "outputs must not be under /tmp: $1" >&2; exit 2;; esac; }
guard_out "$OUT"; guard_out "$WORK"; guard_out "$OUT_QUICK"

harness_input() {  # key -> harness input flags
  case "$1" in
    HIGGS) echo "--input_mode csv --train_csv benchmarks/data/HIGGS_with_header.csv --label_col class";;
    YouTube8M) echo "--input_mode csv --train_csv benchmarks/data/youtube8m/youtube8m_video_train.csv --label_col class";;
    Epsilon) echo "--input_mode csv --train_csv benchmarks/data/epsilon_normalized_train.csv --label_col label";;
    Trunk512) echo "--input_mode trunk --rows 1500000 --cols 512";;
    *) echo "unknown dataset key $1" >&2; exit 2;;
  esac
}
bench_first() {  # key -> benchmark data flags for the first load (bank mode writes the raw cache)
  case "$1" in
    HIGGS) echo "--dataset=csv --train_csv=benchmarks/data/HIGGS_with_header.csv --label_col=class --dataset_cache=$WORK/$1.dscache";;
    YouTube8M) echo "--dataset=csv --train_csv=benchmarks/data/youtube8m/youtube8m_video_train.csv --label_col=class --dataset_cache=$WORK/$1.dscache";;
    Epsilon) echo "--dataset=csv --train_csv=benchmarks/data/epsilon_normalized_train.csv --label_col=label --dataset_cache=$WORK/$1.dscache";;
    Trunk512) echo "--dataset=trunk --rows=1500000 --cols=512";;
  esac
}
bench_data() {  # key -> benchmark data flags after the bank stage
  if [[ "$1" == Trunk512 ]]; then echo "--dataset=trunk --rows=1500000 --cols=512"
  else echo "--dataset=cache --dataset_cache=$WORK/$1.dscache"; fi
}

provenance() {
  mkdir -p "$OUT/logs"
  local f="$OUT/logs/provenance_$(date -u +%Y%m%dT%H%M%SZ)_$1.txt"
  {
    echo "date_utc: $(date -u +%FT%TZ)"
    echo "git_sha: $(git rev-parse --short HEAD) dirty_files: $(git status --porcelain | wc -l | tr -d ' ')"
    echo "machine: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 || sysctl -n machdep.cpu.brand_string) (nproc=$NPROC)"
    echo "machine_serial: $(sudo -n cat /sys/class/dmi/id/product_uuid 2>/dev/null || cat /sys/class/dmi/id/board_asset_tag 2>/dev/null || echo n/a)"
    echo "compiler: $( (icpx --version 2>/dev/null || c++ --version) | head -1)"
    echo "smt_active: $(cat /sys/devices/system/cpu/smt/active 2>/dev/null || echo n/a)"
    echo "no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo n/a)"
    echo "thp: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo n/a)"
    echo "stage: $1 OUT: $OUT WORK: $WORK DATASETS: $DATASETS"
  } > "$f"
  cat "$f"
}

numa_setup() {  # C.8: more than one NUMA node -> interleave, as the harness's block-parallel parser spreads pages
  if command -v numactl >/dev/null && [[ $(numactl -H | sed -n 's/^available: \([0-9]*\) nodes.*/\1/p') -gt 1 ]]; then
    NUMA_WRAP=(numactl --interleave=all)
  fi
}

BENCH() { "${NUMA_WRAP[@]}" "$OUT/bin/loop_fusion_microbench" "$@"; }
cell() {  # stage tag args...: one benchmark cell, full output kept in $OUT/<stage>/<tag>.log
  local st=$1 tag=$2; shift 2
  mkdir -p "$OUT/$st"
  BENCH "$@" 2>&1 | tee "$OUT/$st/$tag.log" | tail -1
}

build() {
  source benchmarks/src/utils/bench_common.sh
  ensure_icx
  provenance build
  local flags=(-c opt --cxxopt="-O3" --cxxopt="-march=native")
  local T=//$P:loop_fusion_microbench H=//examples:train_oblique_forest
  mkdir -p "$OUT/bin"
  EXTRA_BAZEL_CONFIGS_ARR=()
  bazel_build "${flags[@]}" "$T" "$H"
  cp -f bazel-bin/$P/loop_fusion_microbench "$OUT/bin/loop_fusion_microbench"
  cp -f bazel-bin/examples/train_oblique_forest "$OUT/bin/train_oblique_forest_default"
  for c in coarse_chrono_profile nodewise_chrono; do
    EXTRA_BAZEL_CONFIGS_ARR=(--config="$c")
    bazel_build "${flags[@]}" "$H"
    cp -f bazel-bin/examples/train_oblique_forest "$OUT/bin/train_oblique_forest_$c"
  done
  EXTRA_BAZEL_CONFIGS_ARR=()
  sha256sum "$OUT"/bin/* > "$OUT/bin/SHA256SUMS.txt"
  echo "bazel_build ${flags[*]} $T $H [+ --config=coarse_chrono_profile|nodewise_chrono for $H]" > "$OUT/bin/BUILD_COMMANDS.txt"
  "$OUT/bin/loop_fusion_microbench" --mode=selftest 2>&1 | tee "$OUT/logs/selftest.log" | tail -1
  "$OUT/bin/loop_fusion_microbench" --mode=probe --out_dir="$OUT" 2>&1 | tee "$OUT/logs/probe.log" | tail -1
}

preflight() {  # C.8: stop on any failure
  provenance preflight
  local f="$OUT/logs/preflight.txt" bad=0
  {
    lscpu; numactl -H 2>/dev/null || echo "numactl missing"
    echo "thp_enabled: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
    echo "thp_defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
  } > "$f" 2>&1
  [[ "$(cat /sys/devices/system/cpu/smt/active)" == 0 ]] || { echo "FAIL: SMT is on" | tee -a "$f"; bad=1; }
  [[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo 0)" == 0 ]] || { echo "FAIL: turbo off" | tee -a "$f"; bad=1; }
  for t in apt-daily.timer apt-daily-upgrade.timer; do
    [[ "$(systemctl is-enabled $t 2>/dev/null)" == masked ]] || { echo "FAIL: $t not masked" | tee -a "$f"; bad=1; }
  done
  local sudo_ok=1
  sudo -n true 2>/dev/null || { echo "FAIL: passwordless sudo unavailable" | tee -a "$f"; bad=1; sudo_ok=0; }
  command -v perf >/dev/null || { echo "FAIL: perf not installed (linux-tools for $(uname -r))" | tee -a "$f"; exit 3; }
  command -v numactl >/dev/null || { echo "FAIL: numactl not installed" | tee -a "$f"; bad=1; }
  for key in $DATASETS; do  # inputs exist before the build (Trunk512 is generated in-process)
    local csv; csv=$(harness_input "$key" | sed -n 's/.*--train_csv \([^ ]*\).*/\1/p')
    [[ -z "$csv" || -s "$csv" ]] || { echo "FAIL: dataset $key missing or empty: $csv" | tee -a "$f"; bad=1; }
  done
  mkdir -p "$WORK"
  local free_gb; free_gb=$(df -Pk "$WORK" | awk 'NR == 2 {print int($4 / 1048576)}')
  ((free_gb >= 25)) || { echo "FAIL: $free_gb GB free under $WORK (need >= 25)" | tee -a "$f"; bad=1; }
  if ((sudo_ok == 1)); then sudo -n sysctl -w kernel.perf_event_paranoid=-1 >> "$f" 2>&1 || bad=1; fi
  local lrc=0
  perf list > "$OUT/logs/perf_list.txt" 2>&1 || lrc=$?  # never pipe into grep -q under pipefail
  if ((lrc != 0)) || (( $(wc -l < "$OUT/logs/perf_list.txt") < 10 )); then
    echo "FAIL: perf list exit $lrc, $(wc -l < "$OUT/logs/perf_list.txt") lines: $(head -3 "$OUT/logs/perf_list.txt" | tr '\n' ' ')" | tee -a "$f"
    bad=1
  fi
  STALL_EV=memory_activity.stalls_l3_miss
  grep -q "$STALL_EV" "$OUT/logs/perf_list.txt" || STALL_EV=cycle_activity.stalls_l3_miss
  echo "stall event: $STALL_EV" >> "$f"
  GROUP_A="cycles,instructions,mem_inst_retired.all_loads,mem_inst_retired.all_stores,mem_load_retired.l1_miss,mem_load_retired.l2_miss,mem_load_retired.l3_miss,l2_rqsts.all_rfo"
  GROUP_B="cycles,instructions,l1d_pend_miss.pending,l1d_pend_miss.pending_cycles,l1d_pend_miss.fb_full,$STALL_EV"
  for ev in ${GROUP_A//,/ } ${GROUP_B//,/ } uncore_imc/cas_count_read/ uncore_imc/cas_count_write/; do
    local pout prc=0
    pout=$(perf stat -a -e "$ev" -x, true 2>&1) || prc=$?
    if ((prc != 0)) || ! grep -qE '^[0-9.]+,' <<< "$pout" || grep -q "not supported\|not counted" <<< "$pout"; then
      echo "FAIL: perf event $ev unusable (exit $prc): $(tr '\n' ' ' <<< "$pout" | cut -c1-200)" | tee -a "$f"; bad=1
    fi
  done
  printf 'GROUP_A=%s\nGROUP_B=%s\n' "$GROUP_A" "$GROUP_B" > "$OUT/logs/perf_groups.env"
  numa_setup
  echo "numa_wrap: ${NUMA_WRAP[*]:-none}" | tee -a "$f"
  ((bad == 0)) || { echo "preflight failed, see $f" >&2; exit 3; }
  echo "preflight passed"
}

thp_sampler() {  # max system AnonHugePages (kB) while $1 runs; the box is otherwise idle
  local pid=$1 out=$2 mx=0 v
  while kill -0 "$pid" 2>/dev/null; do
    v=$(awk '/AnonHugePages/{print $2}' /proc/meminfo); ((v > mx)) && mx=$v
    sleep 5
  done
  echo "max_AnonHugePages_kB=$mx" > "$out"
}

harness() {  # tag key binary-suffix [env...]: one 48-tree, NPROC-thread harness run, log + THP sample
  local tag=$1 key=$2 bin=$3; shift 3
  local d="$OUT/s0"; mkdir -p "$d"
  local args=($(harness_input "$key") "${HARNESS_RF[@]}" --num_trees "$NPROC" --num_threads "$NPROC")
  "$OUT/bin/train_oblique_forest_$bin" "${args[@]}" --print_params_only > "$d/${key}_${tag}_params.txt" 2>&1
  "${WRAP[@]}" env "$@" "${NUMA_WRAP[@]}" "$OUT/bin/train_oblique_forest_$bin" "${args[@]}" > "$d/${key}_${tag}.log" 2>&1 &
  local pid=$!
  thp_sampler $pid "$d/${key}_${tag}_thp.txt" &
  wait $pid
  grep -h "Training block took" "$d/${key}_${tag}.log" | tail -1
}

s0() {  # in-situ: uninstrumented (T_train + IMC), coarse chrono (closure, f), nodewise chrono tree 0 (bridge)
  provenance s0; numa_setup
  mkdir -p "$WORK/s0"
  for key in $DATASETS; do
    local extra=(LF_S0=1); [[ $key == Trunk512 ]] && extra=(TRUNK_DATA_HASH=1)
    WRAP=(perf stat -a -I 1000 -x, -e "$IMC" -o "$OUT/s0/${key}_default_imc.csv")  # paranoid = -1 since preflight
    harness default "$key" default "${extra[@]}"
    WRAP=()
    harness coarse "$key" coarse_chrono_profile "${extra[@]}"
    harness nodewise "$key" nodewise_chrono "${extra[@]}" NODEWISE_TREE=0 NODEWISE_DEPTHS='*' \
      NODEWISE_RESERVE=8000000 NODEWISE_OUT="$WORK/s0/${key}_nodewise_ap.csv"
    sha256sum "$WORK/s0/${key}_nodewise_ap.csv" > "$OUT/s0/${key}_nodewise_ap.sha256"
  done
}

exitcheck() {  # f = in-situ AP share of TreeTrain CPU. D.7: f < 0.29 -> reduced arm list for that dataset
  provenance exitcheck
  : > "$OUT/exitcheck.txt"
  for key in $DATASETS; do
    PYTHONPATH=$P "$PY" -c "
import sys; from lf_common import parse_chrono_log
t, n = parse_chrono_log('$OUT/s0/${key}_coarse.log')
f = t.get('ProjEval', 0) / t['TreeTrain']
print('$key', 'f=%.4f' % f, 'REDUCED' if f < 0.29 else 'FULL')" | tee -a "$OUT/exitcheck.txt"
  done
}
arms_b_for() {  # key -> Level B arm list
  if grep -q "^$1 .*REDUCED" "$OUT/exitcheck.txt" 2>/dev/null; then echo "$ARMS_REDUCED"; return; fi
  local pick; pick=$(cat "$OUT/s2b/${1}_pick.txt" 2>/dev/null || echo "F_BATCH=f_batchP T_TILE=t_tileauto")
  eval "$pick"
  echo "s_lib,s_lib_seq,s_copy,s_sorted,f_anchor,$F_BATCH,$T_TILE"
}

s1() {  # banks (+ raw caches), count mode, 8-tree harness models -> node_hist. Untimed: datasets in parallel
  provenance s1; numa_setup
  mkdir -p "$WORK" "$OUT/s1"
  local pids=()
  for key in $DATASETS; do
    (
      BENCH --mode=bank $(bench_first "$key") "${SPAA[@]}" --rf_bins=256 --rf_threshold=1000 \
        --bank="$WORK/$key.bank" --out_dir="$OUT/s1" > "$OUT/s1/${key}_bank.log" 2>&1
      cp -f "$WORK/$key.bank.node_hist.csv" "$OUT/s1/${key}_bank_tree_node_hist.csv"
      cp -f "$WORK/$key.bank.meta" "$OUT/s1/${key}_bank.meta"
      sha256sum "$WORK/$key.bank" > "$OUT/s1/${key}_bank.sha256"
      BENCH --mode=count $(bench_data "$key") "${SPAA[@]}" --bank="$WORK/$key.bank" --count_nodes=2000 \
        --out_dir="$OUT/s1" --tag="$key" > "$OUT/s1/${key}_count.log" 2>&1
      local model="$WORK/models/$key"; rm -rf "$model"
      "$OUT/bin/train_oblique_forest_default" $(harness_input "$key") "${HARNESS_RF[@]}" --num_trees 8 --num_threads 8 \
        --model_out_dir "$model" > "$OUT/s1/${key}_models.log" 2>&1
      "$OUT/bin/loop_fusion_microbench" --mode=node_hist --model_dir="$model" --out_dir="$OUT/s1" --tag="$key" \
        >> "$OUT/s1/${key}_models.log" 2>&1
      rm -rf "$model"
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { echo "s1 job failed" >&2; exit 1; }; done
  if [[ " $DATASETS " == *" Trunk512 "* ]]; then  # harness and benchmark trunk values must be identical
    local h1 h2
    h1=$(sed -n 's/.*trunk data hash: \(0x\)\{0,1\}\([0-9a-f]*\).*/\2/p' "$OUT/s0/Trunk512_default.log" | head -1)
    h2=$(sed -n 's/.*trunk data hash: \(0x\)\{0,1\}\([0-9a-f]*\).*/\2/p' "$OUT/s1/Trunk512_bank.log" | head -1)
    echo "harness=$h1 benchmark=$h2" | tee "$OUT/s1/trunk_hash_check.txt"
    [[ -n "$h1" && "$h1" == "$h2" ]] || { echo "trunk hash mismatch: harness and benchmark data differ" >&2; exit 1; }
  fi
  "$PY" $P/summarize_reuse.py "$OUT"/s1/reuse_counts_*.csv | tee "$OUT/s1/V5_summary.txt" | tail -1
}

s2a() {  # bridge (cold gates, self_warm and root_all diagnose) + closure, before the grid (D.3)
  provenance s2a; numa_setup
  mkdir -p "$OUT/s2a"
  rm -f "$OUT/BRIDGE_FAILED" "$OUT/CLOSURE_FAILED"  # never mark outputs from a stale run
  for key in $DATASETS; do
    local D=($(bench_data "$key") "${SPAA[@]}" --bank="$WORK/$key.bank" --threads="$NPROC" --out_dir="$OUT/s2a")
    cell s2a "${key}_bridge_cold" --mode=time "${D[@]}" --level=bridge --tag="$key"
    cell s2a "${key}_bridge_self_warm" --mode=time "${D[@]}" --level=bridge --entry=self_warm --tag="$key"
    cell s2a "${key}_bridge_root_all" --mode=time "${D[@]}" --level=bridge --node_subset=root_all --tag="$key"
    cell s2a "${key}_closure" --mode=time "${D[@]}" --level=B --arms=s_lib,s_lib_seq --tag="${key}_closure"
    local brc=0 crc=0
    "$PY" $P/bridge_check.py --insitu "$WORK/s0/${key}_nodewise_ap.csv" \
      --bench "$OUT"/s2a/nodes_*_levelbridge_t${NPROC}_cold_${key}.csv \
      --self_warm "$OUT"/s2a/nodes_*_levelbridge_t${NPROC}_self_warm_${key}.csv \
      --root_all "$OUT"/s2a/nodes_*_levelbridge_t${NPROC}_cold_root_all_${key}.csv \
      --out "$OUT/s2a/${key}_bridge.csv" > "$OUT/s2a/${key}_bridge.txt" 2>&1 || brc=$?
    tail -2 "$OUT/s2a/${key}_bridge.txt"
    "$PY" $P/predict_e2e_saving.py --closure_only --eval "$OUT"/s2a/nodes_*_levelB_t${NPROC}_cold_${key}_closure.csv \
      --node_hist "$OUT/s1/node_hist_${key}.csv" --coarse_log "$OUT/s0/${key}_coarse.log" \
      > "$OUT/s2a/${key}_closure.txt" 2>&1 || crc=$?
    cat "$OUT/s2a/${key}_closure.txt"
    if ((brc >= 2 || crc >= 2)); then  # an input error is not a gate result: stop in both modes
      echo "bridge_check rc $brc or closure rc $crc on $key: input error, stopping" >&2; exit 2
    fi
    ((brc == 0)) || echo "$key: bridge failed, see s2a/${key}_bridge.txt" >> "$OUT/BRIDGE_FAILED"
    ((crc == 0)) || echo "$key: closure failed, see s2a/${key}_closure.txt" >> "$OUT/CLOSURE_FAILED"
    if ((brc != 0 || crc != 0)); then
      echo "bridge (rc $brc) or closure (rc $crc) failed on $key: diagnostics (Level B self_warm, Level A)" >&2
      cell s2a "${key}_diag_levelB_self_warm" --mode=time "${D[@]}" --level=B --arms=s_lib,s_copy --entry=self_warm \
        --tag="${key}_diag"
      cell s2a "${key}_diag_levelA" --mode=time "${D[@]}" --level=A --arms=s_lib,s_copy --tag="${key}_diag"
      ((STOP_ON_GATE == 0)) || { echo "stopping (all): report to the user" >&2; exit 4; }
    fi
  done
}

s2b() {  # full grid per dataset (datasets outer)
  provenance s2b; numa_setup
  mkdir -p "$OUT/s2b" "$OUT/counters"
  source "$OUT/logs/perf_groups.env"
  local calibrated=0
  for key in $DATASETS; do
    local D=($(bench_data "$key") "${SPAA[@]}" --bank="$WORK/$key.bank" --out_dir="$OUT/s2b")
    if ! grep -q "^$key .*REDUCED" "$OUT/exitcheck.txt"; then
      cell s2b "${key}_levelA_t1" --mode=time "${D[@]}" --level=A --arms="$ARMS_A" --threads=1 --bank_fraction=0.125 --tag="$key"
      "$PY" $P/pick_arms.py "$OUT"/s2b/nodes_*_levelA_t1_cold_${key}.csv --node_hist "$OUT/s1/node_hist_${key}.csv" \
        | tail -1 > "$OUT/s2b/${key}_pick.txt"
    fi
    local AB; AB=$(arms_b_for "$key"); echo "$key Level B arms: $AB"
    cell s2b "${key}_levelB_t$NPROC" --mode=time "${D[@]}" --level=B --arms="$AB" --threads="$NPROC" --tag="$key"
    grep -q "^$key .*REDUCED" "$OUT/exitcheck.txt" && continue
    cell s2b "${key}_levelB_t1" --mode=time "${D[@]}" --level=B --arms="$AB" --threads=1 --bank_fraction=0.125 --tag="$key"
    cell s2b "${key}_levelA_t${NPROC}_ap_saturated" --mode=time "${D[@]}" --level=A --arms="$ARMS_A" --threads="$NPROC" \
      --tag="${key}_ap_saturated"
    cell s2b "${key}_root_all" --mode=time "${D[@]}" --level=B --arms=s_lib --threads="$NPROC" --passes=1 \
      --node_subset=root_all --tag="$key"
    if [[ $key == YouTube8M ]]; then
      eval "$(cat "$OUT/s2b/${key}_pick.txt")"
      cell s2b "${key}_self_warm" --mode=time "${D[@]}" --level=B --arms="s_lib,s_copy,f_anchor,$T_TILE" \
        --threads="$NPROC" --entry=self_warm --tag="$key"
    fi
    eval "$(cat "$OUT/s2b/${key}_pick.txt")"
    local CA="s_lib,s_copy,s_sorted,f_anchor,$F_BATCH,$T_TILE"
    for g in A B; do
      local evs; evs=$([[ $g == A ]] && echo "$GROUP_A" || echo "$GROUP_B")
      for rep in 1 2; do
        perf stat -a -I 200 -x, -e "$evs,$IMC" -o "$OUT/counters/perf_${key}_group${g}_rep$rep.csv" -- \
          "${NUMA_WRAP[@]}" "$OUT/bin/loop_fusion_microbench" --mode=counter $(bench_data "$key") "${SPAA[@]}" \
          --bank="$WORK/$key.bank" --arms="$CA" --threads="$NPROC" --out_dir="$OUT/counters" \
          --tag="${key}_group${g}_rep$rep" > "$OUT/counters/${key}_group${g}_rep$rep.log" 2>&1
      done
    done
    if ((calibrated == 0)); then
      cell s2b calibrate --mode=calibrate --threads="$NPROC" --out_dir="$OUT/s2b"; calibrated=1
    fi
  done
}

s2r() {  # repeat of the T = NPROC Level B cells in reversed arm order: the evaluation set for S_a (D.5)
  provenance s2r; numa_setup
  mkdir -p "$OUT/s2r"
  for key in $DATASETS; do
    cell s2r "${key}_levelB_t${NPROC}_reverse" --mode=time $(bench_data "$key") "${SPAA[@]}" --bank="$WORK/$key.bank" \
      --level=B --arms="$(arms_b_for "$key")" --threads="$NPROC" --arm_order=reverse_rotate --out_dir="$OUT/s2r" --tag="$key"
  done
}

s3() {  # analysis (pure python). Mirror $OUT afterwards, then stop the box
  provenance s3
  local sel_dir=${1:-s2b} ev_dir=${2:-s2r} bf=() marks=()
  [[ -f "$OUT/BRIDGE_FAILED" ]] && { bf+=(--bridge_failed); marks+=("# BRIDGE FAILED (see BRIDGE_FAILED)"); }
  [[ -f "$OUT/CLOSURE_FAILED" ]] && { bf+=(--closure_failed); marks+=("# CLOSURE FAILED (see CLOSURE_FAILED)"); }
  "$PY" $P/summarize_time.py --out "$OUT/bins.csv" "$OUT"/s2*/nodes_*.csv | tee "$OUT/drift.txt"
  if ((${#marks[@]} > 0)); then  # mark every output
    for f in "$OUT/bins.csv" "$OUT/drift.txt"; do { printf '%s\n' "${marks[@]}"; cat "$f"; } > "$f.tmp"; mv "$f.tmp" "$f"; done
  fi
  for key in $DATASETS; do
    "$PY" $P/predict_e2e_saving.py --select "$OUT"/$sel_dir/nodes_*_levelB_t${NPROC}_cold_${key}.csv \
      --eval "$OUT"/$ev_dir/nodes_*_levelB_t${NPROC}_cold_${key}.csv --node_hist "$OUT/s1/node_hist_${key}.csv" \
      --coarse_log "$OUT/s0/${key}_coarse.log" --train_log "$OUT/s0/${key}_default.log" --trees "$NPROC" \
      --threads "$NPROC" --rf_threshold 1000 "${bf[@]}" --out "$OUT/prediction_${key}.csv" | tee "$OUT/prediction_${key}.txt"
  done
  ls "$OUT"/counters/counter_phases_*.csv >/dev/null 2>&1 && for f in "$OUT"/counters/perf_*.csv; do
    local tag; tag=$(basename "$f" .csv); tag=${tag#perf_}
    "$PY" $P/counters_to_arms.py --phases "$OUT/counters/counter_phases_"*"_${tag}.csv" --perf "$f" \
      --out "$OUT/counters/per_ma_${tag}.csv" > /dev/null
  done
  echo "s3 done: mirror $OUT to the Mac, then stop the box (stop, never terminate)"
}

quick() {  # first look: HIGGS + YouTube-8M, Level B, T = NPROC, fixed arms (DESIGN 10, stage Q)
  OUT=$OUT_QUICK; DATASETS="HIGGS YouTube8M"; STOP_ON_GATE=0
  preflight; build; s0; exitcheck; s1; s2a
  quick_cells
}
quick_cells() {  # the two Level B cells per dataset and s3. Exit 4 at the end if a gate failed
  provenance quick_s2; numa_setup
  for key in $DATASETS; do
    for order in rotate reverse_rotate; do
      local d; d=$([[ $order == rotate ]] && echo s2b || echo s2r)
      cell $d "${key}_levelB_t${NPROC}_$order" --mode=time $(bench_data "$key") "${SPAA[@]}" --bank="$WORK/$key.bank" \
        --level=B --arms="$ARMS_QUICK" --threads="$NPROC" --arm_order=$order --out_dir="$OUT/$d" --tag="$key"
    done
  done
  s3 s2b s2r
  [[ ! -f "$OUT/BRIDGE_FAILED" ]] || { echo "BRIDGE FAILED: outputs are marked, no decision" >&2; exit 4; }
  [[ ! -f "$OUT/CLOSURE_FAILED" ]] || { echo "CLOSURE FAILED: outputs are marked, BLOCKED_BY_CLOSURE" >&2; exit 4; }
}

m() {  # Mac correctness checks only (DESIGN 10, stage M). Timings here never count
  local M=${M_OUT:-ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_design/stage_m_mac_checks}
  guard_out "$M"; mkdir -p "$M"/{banks,count,time,counter,calibrate,node_hist,trunk_hash}
  bazel build -c opt //$P:loop_fusion_microbench //examples:train_oblique_forest 2>&1 | tail -1
  local B=bazel-bin/$P/loop_fusion_microbench L="$M/stage_m.log"
  : > "$L"
  "$B" --mode=probe --out_dir="$M" 2>&1 | tee -a "$L" | tail -1
  "$B" --mode=selftest 2>&1 | tee "$M/selftest.log" | tail -1 | tee -a "$L"
  for F in 28 512 1152 2000; do
    "$B" --mode=count --dataset=synthetic --rows=500 --cols=$F --count_nodes=2000 --out_dir="$M/count" --tag=sqrt 2>&1 | grep "count:" >> "$L"
  done
  "$PY" $P/summarize_reuse.py "$M"/count/reuse_counts_*.csv > "$M/count/V5_summary.txt"; tail -1 "$M/count/V5_summary.txt" | tee -a "$L"
  local MAD=benchmarks/data/cc18_binary_csv/task_9976_madelon/repeat0_fold0_sample0_train.csv
  "$B" --mode=bank --train_csv=$MAD --label_col=Class --bank="$M/banks/madelon.bank" --dataset_cache="$M/banks/madelon.dscache" \
    --out_dir="$M/banks" 2>&1 | grep "^bank:" | tee -a "$L"
  local syn
  for syn in 200000:28 30000:1152 20000:2000; do
    "$B" --mode=bank --dataset=synthetic --rows=${syn%%:*} --cols=${syn##*:} --bank="$M/banks/synth_${syn%%:*}x${syn##*:}.bank" \
      --out_dir="$M/banks" 2>&1 | grep "^bank:" | tee -a "$L"
  done
  "$B" --mode=bank --dataset=synthetic --rows=2000000 --cols=28 --bank="$M/banks/synth_2000000x28.bank" \
    --out_dir="$M/banks" 2>&1 | grep "^bank:" | tee -a "$L"  # bins above 4096 rows overflow their cap (reservoir)
  grep "^bin_" "$M/banks/synth_2000000x28.bank.meta" > "$M/banks/synth_2000000x28_bins.txt"
  "$B" --mode=bank --dataset=trunk --rows=20000 --cols=300 --bank="$M/banks/trunk_20000_x_300.bank" --out_dir="$M/banks" \
    2>&1 | grep -E "^bank:|trunk data hash" | tee -a "$L"
  TRUNK_DATA_HASH=1 ./bazel-bin/examples/train_oblique_forest --input_mode trunk --rows 20000 --cols 300 --num_trees 1 \
    --num_threads 1 --tree_depth 2 "${SPAA[@]}" 2>&1 | grep -o "trunk data hash: 0x[0-9a-f]*" | tee -a "$L"
  local LB=s_lib,s_lib_seq,s_copy,s_sorted,c_4row,c_spec,f_anchor,f_batch16,f_batchP,t_tile32,t_tile128,t_tileauto
  "$B" --mode=time --dataset=cache --dataset_cache="$M/banks/madelon.dscache" --bank="$M/banks/madelon.bank" --level=A \
    --arms="$ARMS_A" --threads=1 --passes=2 --out_dir="$M/time" 2>&1 | grep -E "^time" | tee -a "$L"
  "$B" --mode=time --dataset=cache --dataset_cache="$M/banks/madelon.dscache" --bank="$M/banks/madelon.bank" --level=B \
    --arms="$LB" --threads=4 --passes=2 --rf_threshold=64 --out_dir="$M/time" --tag=thr64 2>&1 | grep -E "^time" | tee -a "$L"
  for syn in 200000:28 30000:1152 20000:2000; do
    local S=(--dataset=synthetic --rows=${syn%%:*} --cols=${syn##*:} --bank="$M/banks/synth_${syn%%:*}x${syn##*:}.bank" --out_dir="$M/time")
    "$B" --mode=time "${S[@]}" --level=B --arms="$LB" --threads=4 --passes=2 2>&1 | grep -E "^time" | tee -a "$L"
    "$B" --mode=time "${S[@]}" --level=A --arms="$ARMS_A" --threads=4 --passes=2 --arm_order=reverse_rotate --tag=rev \
      2>&1 | grep -E "^time" | tee -a "$L"
    "$B" --mode=time "${S[@]}" --level=B --arms=s_lib,s_copy,s_sorted,f_anchor,f_batch16,f_batchP,t_tileauto,t_tile32 \
      --threads=2 --passes=1 --slab_budget_mb=1 --tag=tinyarena 2>&1 | grep -E "^time" | tee -a "$L"
  done
  "$B" --mode=time --dataset=trunk --rows=20000 --cols=300 --bank="$M/banks/trunk_20000_x_300.bank" --out_dir="$M/time" \
    --level=B --arms="$LB" --threads=4 --passes=1 2>&1 | grep -E "^time" | tee -a "$L"
  local S28=(--dataset=synthetic --rows=200000 --cols=28 --bank="$M/banks/synth_200000x28.bank")
  "$B" --mode=time "${S28[@]}" --out_dir="$M/time" --level=bridge --threads=4 --passes=2 2>&1 | grep -E "^time" | tee -a "$L"
  "$B" --mode=time "${S28[@]}" --out_dir="$M/time" --level=bridge --entry=self_warm --threads=4 --passes=1 2>&1 \
    | grep -E "^time" | tee -a "$L"
  "$B" --mode=time "${S28[@]}" --out_dir="$M/time" --level=B --arms=s_lib --threads=4 --passes=1 --node_subset=root_all \
    2>&1 | grep -E "^time" | tee -a "$L"
  "$B" --mode=time "${S28[@]}" --out_dir="$M/time" --level=B --arms=s_lib,s_copy,f_anchor,t_tileauto --threads=4 --passes=2 \
    --entry=self_warm --bank_fraction=0.125 2>&1 | grep -E "^time" | tee -a "$L"
  "$B" --mode=counter "${S28[@]}" --arms=s_lib,s_copy,f_anchor,t_tileauto --threads=4 --counter_block_s=0.3 \
    --out_dir="$M/counter" > /dev/null 2>&1 && echo "counter mode ran" | tee -a "$L"
  "$B" --mode=calibrate --threads=4 --calibrate_mb=64 --out_dir="$M/calibrate" > /dev/null 2>&1 && echo "calibrate ran" | tee -a "$L"
  local model="$M/node_hist/model_tmp"; rm -rf "$model"
  ./bazel-bin/examples/train_oblique_forest --input_mode csv --train_csv $MAD --label_col Class --num_trees 4 --num_threads 4 \
    "${HARNESS_RF[@]}" --model_out_dir "$model" > /dev/null 2>&1
  "$B" --mode=node_hist --model_dir="$model" --out_dir="$M/node_hist" 2>&1 | tail -1 | tee -a "$L"; rm -rf "$model"
  bash $P/flag_guard_tests.sh "$B" "$M" 2>&1 | tee "$M/flag_guards.log" | tail -1 | tee -a "$L"
  bash $P/launcher_stub_tests.sh "$M/launcher_stubs" 2>&1 | tee "$M/launcher_stub_tests.log" | tail -1 | tee -a "$L"
  "$B" --mode=time "${S28[@]}" --out_dir="$M/time" --level=bridge --node_subset=root_all --threads=2 --passes=1 2>&1 \
    | grep -E "^time" | tee -a "$L"  # root_all must pick the depth-1 node
  awk -F, 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "depth") d = i; next} {print $d}' \
    "$M"/time/nodes_synthetic_200000x28_levelbridge_t2_cold_root_all.csv | sort -u | sed 's/^/root_all depth: /' | tee -a "$L"
  grep "^root_kept=1" "$M"/banks/*.bank.meta | wc -l | sed 's/^ */banks with root_kept=1: /' | tee -a "$L"
  echo "stage m done: $L"
}

case "${1:-}" in
  m) m;; build) build;; preflight) preflight;; s0) s0;; exitcheck) exitcheck;; s1) s1;;
  s2a) s2a;; s2b) s2b;; s2r) s2r;; s3) s3;; quick) quick;;
  all) preflight; build; s0; exitcheck; s1; s2a; s2b; s2r; s3;;
  *) echo "usage: $0 m|build|preflight|s0|exitcheck|s1|s2a|s2b|s2r|s3|all|quick" >&2; exit 2;;
esac
