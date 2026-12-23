#!/usr/bin/env bash
# Vectorized finder_microbench with node banks that reach the root (the 2026-12-16 bank stopped at 65,536 rows).
# Usage: run_fullrange_bank.sh build|gate|run|all    Env: OUT, DATASETS, NPROC, BANKS, LAST_CELL_DEADLINE_H
# Per dataset: P1 = full-range bank (s1_<key>_fullrange), P2 = nodes >= 1,048,576 rows (s1_<key>_fullsize).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=${OUT:-benchmarks/results/runtime/dynamic_histogram_breakeven/finder_microbench_m7i_spaa_rf_profile}
DATASETS=${DATASETS:-"HIGGS SUSY Epsilon YouTube8M"}
BANKS=${BANKS:-"fullrange fullsize"}
NPROC=${NPROC:-$(nproc)}
LAST_CELL_DEADLINE_H=${LAST_CELL_DEADLINE_H:-4}  # no new cell starts after this many hours
case "$OUT" in /tmp/*) echo "OUT must not be under /tmp" >&2; exit 2;; esac
BIN="$OUT/bin/finder_microbench"
mkdir -p "$OUT/bin" "$OUT/logs"

csv_of() {  # key -> "path|label|bytes" (bytes: run_scalar_breakeven.sh spec, ariel-ydf-2 2026-12-16)
  case "$1" in
    HIGGS) echo "benchmarks/data/HIGGS_with_header.csv|class|8035498257";;
    SUSY) echo "benchmarks/data/SUSY_with_header.csv|class|2390277737";;
    Epsilon) echo "benchmarks/data/epsilon_normalized_train.csv|label|15699544601";;
    YouTube8M) echo "benchmarks/data/youtube8m/youtube8m_video_train.csv|class|56293879593";;
    *) echo "unknown dataset key $1" >&2; exit 2;;
  esac
}

provenance() {
  {
    echo "date_utc: $(date -u +%FT%TZ)  stage: $1  DATASETS: $DATASETS  BANKS: $BANKS"
    echo "git_sha: $(git rev-parse HEAD)  dirty library files: $(git status --porcelain -- yggdrasil_decision_forests examples | wc -l)"
    echo "git_status: $(git status --porcelain | tr '\n' ' ')"
    echo "host: $(hostname)  machine: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)  nproc: $NPROC"
    echo "smt_active: $(cat /sys/devices/system/cpu/smt/active)  no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)  thp: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
    echo "apt_timers: $(systemctl is-enabled apt-daily.timer apt-daily-upgrade.timer 2>/dev/null | tr '\n' ' ')"
    echo "compiler: $( (icpx --version 2>/dev/null || echo n/a) | head -1)"
    echo "binary_md5: $(md5sum "$BIN" 2>/dev/null || echo 'not built yet')"
    echo "loadavg: $(cat /proc/loadavg)"
  } | tee "$OUT/logs/provenance_fullrange_$(date -u +%Y%m%dT%H%M%SZ)_$1.txt"
}

build() {  # the sweep's flags, default (vectorized) config, icx checked by bazel_build
  source benchmarks/src/utils/bench_common.sh
  EXTRA_BAZEL_CONFIGS_ARR=()
  bazel_build -c opt --cxxopt="-O3" --cxxopt="-march=native" \
    //benchmarks/src/microbenchmarks/dynamic_threshold:finder_microbench
  cp -f bazel-bin/benchmarks/src/microbenchmarks/dynamic_threshold/finder_microbench "$BIN"
  provenance build
}

preflight() {
  [[ "$NPROC" == 48 ]] || { echo "STOP: nproc=$NPROC, expected 48" >&2; exit 2; }
  [[ "$(cat /sys/devices/system/cpu/smt/active)" == 0 ]] || { echo "STOP: SMT is on" >&2; exit 2; }
  [[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)" == 0 ]] || { echo "STOP: turbo is off" >&2; exit 2; }
  for key in $DATASETS; do
    IFS='|' read -r path _ bytes <<< "$(csv_of "$key")"
    [[ "$(stat -Lc %s "$path")" == "$bytes" ]] || { echo "STOP: size of $path is not $bytes" >&2; exit 2; }
  done
}

clock_log() {  # mean/min/max core clock (MHz) every $2 s until killed: a stop/start can land on slower hardware
  while true; do
    echo "$(date -u +%FT%TZ) $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null \
      | awk '{s+=$1; if(!n||$1<lo)lo=$1; if($1>hi)hi=$1; n++} END{printf "%.0f %.0f %.0f", s/n/1000, lo/1000, hi/1000}')"
    sleep "$2"
  done >> "$1"
}

gate() {  # same synthetic control as 2026-12-16: every arm's median cost per bin at 48 threads must be within 3 %
  local ref="$OUT/s1_HIGGS_controls/synthetic/finder_microbench_bins_synthetic_2000000x32_subsample.csv"
  local d; d="$OUT/speed_gate_$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$d"
  provenance gate
  clock_log "$d/core_clock_mhz.log" 5 & local pid=$!
  "$BIN" --dataset=synthetic --nodes=subsample --threads="1,$NPROC" --out_dir="$d" --tune 2>&1 | tee "$d/gate.log"
  kill "$pid"
  local bad=0 t arm med
  for t in 1 "$NPROC"; do for arm in exact hist64 hist256; do
    med=$(awk -F, -v t="$t" -v a="$arm" '$4==a && $7==t {if(NR==FNR)r[$10]=$14; else if($10 in r)print $14/r[$10]}' \
      "$ref" "$d"/finder_microbench_bins_*.csv | sort -g | awk '{v[NR]=$1} END{print v[int((NR+1)/2)]}')
    echo "gate T=$t $arm: median cost / 2026-12-16 = $med" | tee -a "$d/gate_result.txt"
    [[ "$t" == 1 ]] || awk -v m="$med" 'BEGIN{exit !(m>=0.97 && m<=1.03)}' || bad=1
  done; done
  if [[ $bad == 0 ]]; then echo "gate PASS" | tee -a "$d/gate_result.txt"; else echo "gate FAIL" | tee -a "$d/gate_result.txt"; return 1; fi
}

cell() {  # key, bank -> one process: loads the CSV, trains the bank tree, times every arm
  local key="$1" bank="$2" path label threads flags
  IFS='|' read -r path label _ <<< "$(csv_of "$key")"
  if [[ "$bank" == fullrange ]]; then
    flags=(--max_node_rows=16777216)
    threads=$([[ "$key" == HIGGS ]] && echo "1,$NPROC" || echo "$NPROC")
  else
    flags=(--min_node_rows=1048576 --max_node_rows=16777216 --max_rows_per_bin=16000000)
    threads="1,$NPROC"
  fi
  local d="$OUT/s1_${key}_$bank"; mkdir -p "$d"
  echo "start $key $bank $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)"
  "$BIN" --dataset=csv --train_csv="$path" --label_col="$label" --nodes=tree --level=EvaluateProjection --ap=real \
    --arms=exact,hist64,hist256 --threads="$threads" "${flags[@]}" --out_dir="$d" --tune \
    2>&1 | tee "$OUT/logs/s1_${key}_$bank.log"
}

run() {  # datasets outer: the page cache keeps the CSV for the second bank
  preflight
  [[ -x "$BIN" ]] || { echo "STOP: $BIN missing, run build first" >&2; exit 2; }
  provenance run
  clock_log "$OUT/logs/fullrange_core_clock_mhz.log" 30 & local clock_pid=$!
  local failed=0
  for key in $DATASETS; do
    for bank in $BANKS; do
      [[ "$key $bank" == "Epsilon fullsize" ]] && continue  # 400k rows, no node reaches 1M
      if (( SECONDS > LAST_CELL_DEADLINE_H * 3600 )); then
        echo "SKIPPED $key $bank: past ${LAST_CELL_DEADLINE_H} h"; failed=1; continue
      fi
      if cell "$key" "$bank"; then echo "done $key $bank $(date -u +%FT%TZ)"
      else echo "FAILED $key $bank $(date -u +%FT%TZ)"; failed=1; fi
    done
  done
  kill "$clock_pid"
  return $failed
}

case "${1:-}" in
  build) build;; gate) preflight; gate;; run) run;; all) preflight; build; gate; run;;
  *) echo "usage: $0 build|gate|run|all" >&2; exit 2;;
esac
