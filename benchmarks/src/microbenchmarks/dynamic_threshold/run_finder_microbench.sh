#!/usr/bin/env bash
# Dynamic-threshold microbenchmark stages (DESIGN.md 6.3, 8).
# Usage: run_finder_microbench.sh build|s0|s1|s2|s3|s0chrono|all
# Env: OUT (results dir), DATASETS (keys, default all 4), NPROC (default nproc), SKIP_CONTROLS=1,
# DATASET_SPEC_<key>="csv|label|sweep" for extra keys, S2_JOBS (parallel untimed node dumps, default 6).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=${OUT:-benchmarks/results/runtime/dynamic_histogram_breakeven/finder_microbench_m7i_spaa_rf_profile}
DATASETS=${DATASETS:-"HIGGS SUSY Epsilon YouTube8M"}
NPROC=${NPROC:-$(getconf _NPROCESSORS_ONLN)}
SWEEPS=benchmarks/results/runtime/dynamic_histogram_breakeven
SPAA_RF="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
PROBE_TAUS="100 200 400 1000 2500 10000"
PY=${PY:-python3}  # needs numpy (the box system python has none)
mkdir -p "$OUT/bin" "$OUT/logs" "$OUT/nodes"
case "$OUT" in /tmp/*) echo "OUT must not be under /tmp" >&2; exit 2;; esac

csv_of() {  # key -> "path|label|sweep-name"; DATASET_SPEC_<key> overrides (smoke tests)
  local o="DATASET_SPEC_$1"
  if [[ -n "${!o:-}" ]]; then echo "${!o}"; return; fi
  case "$1" in
    HIGGS) echo "benchmarks/data/HIGGS_with_header.csv|class|higgs";;
    SUSY) echo "benchmarks/data/SUSY_with_header.csv|class|susy";;
    Epsilon) echo "benchmarks/data/epsilon_normalized_train.csv|label|epsilon";;
    YouTube8M) echo "benchmarks/data/youtube8m/youtube8m_video_train.csv|class|youtube8m";;
    *) echo "unknown dataset key $1" >&2; exit 2;;
  esac
}

provenance() {
  local f="$OUT/provenance_$(date -u +%Y%m%dT%H%M%SZ)_$1.txt"
  {
    echo "date_utc: $(date -u +%FT%TZ)"
    echo "git_sha: $(git rev-parse --short HEAD) dirty: $(git status --porcelain -- yggdrasil_decision_forests examples benchmarks/src | wc -l | tr -d ' ') files"
    echo "machine: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 || sysctl -n machdep.cpu.brand_string) (nproc=$NPROC)"
    echo "machine_serial: $(cat /sys/class/dmi/id/product_uuid 2>/dev/null || echo n/a)"
    echo "compiler: $( (icpx --version 2>/dev/null || c++ --version) | head -1)"
    echo "smt_active: $(cat /sys/devices/system/cpu/smt/active 2>/dev/null || echo n/a)"
    echo "no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo n/a)"
    echo "apt_timers: $(systemctl is-enabled apt-daily.timer apt-daily-upgrade.timer 2>/dev/null | tr '\n' ' ' || echo n/a)"
    echo "stage: $1  OUT: $OUT  DATASETS: $DATASETS"
  } > "$f"
  cat "$f"
}

perf_wrap() {  # perf stat sidecar when available (frequency at T = 1 vs nproc)
  local tag="$1"; shift
  if command -v perf >/dev/null && perf stat -e cycles -o /dev/null true 2>/dev/null; then
    perf stat -e cycles,instructions,task-clock,page-faults -o "$OUT/logs/perf_$tag.txt" -- "$@"
  else
    echo "perf stat unavailable: no sidecar for $tag" >&2; "$@"
  fi
}

build() {  # the sweep's bazel_build: same flags as the e2e binary (cache hit in s0), icx check per binary
  provenance build
  source benchmarks/src/utils/bench_common.sh
  local flags=(-c opt --cxxopt="-O3" --cxxopt="-march=native")
  local T=//benchmarks/src/microbenchmarks/dynamic_threshold:finder_microbench
  local D=//benchmarks/src/cc18_gbt_feature_study:dump_forest_nodes
  local BIN=bazel-bin/benchmarks/src/microbenchmarks/dynamic_threshold/finder_microbench
  if [[ "${SKIP_CONTROLS:-0}" != 1 ]]; then
    for c in disable_std_upper_bound_vectorization exact_std_sort; do
      EXTRA_BAZEL_CONFIGS_ARR=(--config="$c")
      bazel_build "${flags[@]}" "$T"
      cp -f "$BIN" "$OUT/bin/finder_microbench_$c"
    done
  fi
  EXTRA_BAZEL_CONFIGS_ARR=()
  bazel_build "${flags[@]}" "$T" "$D" //examples:train_oblique_forest
  cp -f "$BIN" "$OUT/bin/finder_microbench"
  cp -f bazel-bin/benchmarks/src/cc18_gbt_feature_study/dump_forest_nodes "$OUT/bin/dump_forest_nodes"
  md5sum "$OUT"/bin/finder_microbench* "$OUT/bin/dump_forest_nodes" bazel-bin/examples/train_oblique_forest \
    > "$OUT/bin/MD5SUMS.txt" 2>/dev/null || true
  echo "bazel_build ${flags[*]} $T $D //examples:train_oblique_forest [+ --config=disable_std_upper_bound_vectorization|exact_std_sort]" \
    > "$OUT/bin/BUILD_COMMANDS.txt"
}

s0() {  # e2e spot check at HEAD: HIGGS, tau 100/400/10000, both binners, as the September sweeps
  provenance s0
  for bins in 64 256; do
    local isa; isa=$([[ $bins == 64 ]] && echo avx2_64 || echo avx512_256)
    CSV_DATASETS_OVERRIDE="benchmarks/data/HIGGS_with_header.csv|class" TRUNK_DATASETS_OVERRIDE="" \
    DYNAMIC_SPLIT_THRESHOLDS_OVERRIDE="100 400 10000" \
    EXTRA_TRAIN_ARGS="--feature_split_type Oblique --numerical_split_type \"Dynamic Random Histogram\" --histogram_num_bins $bins $SPAA_RF" \
      bash benchmarks/src/dynamic_histogram_threshold_sweep.sh "s0_spotcheck_head_higgs_$isa" < /dev/null
  done
}

s0chrono() {  # 48-thread in-situ fits (bridge check B2) + 1-thread Dynamic-64 tau 100 (H2). Rebuilds chrono binaries: run last
  provenance s0chrono
  local common=(--input_mode csv --train_csv benchmarks/data/HIGGS_with_header.csv --label_col class
    --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5 --chrono_level coarse)
  "$PY" benchmarks/src/profiling/parallel_chrono.py "${common[@]}" --num_threads 48 --num_trees 48 \
    --numerical_split_type Exact --experiment_name finder_microbench_s0_exact_48t
  "$PY" benchmarks/src/profiling/parallel_chrono.py "${common[@]}" --num_threads 48 --num_trees 48 \
    --numerical_split_type Random --vectorized avx2 --histogram_num_bins 64 --experiment_name finder_microbench_s0_random64_48t
  "$PY" benchmarks/src/profiling/parallel_chrono.py "${common[@]}" --num_threads 48 --num_trees 48 \
    --numerical_split_type Random --vectorized avx512 --histogram_num_bins 256 --experiment_name finder_microbench_s0_random256_48t
  "$PY" benchmarks/src/profiling/parallel_chrono.py "${common[@]}" --num_threads 1 --num_trees 1 \
    --numerical_split_type "Dynamic Random Histogram" --vectorized avx2 --histogram_num_bins 64 \
    --dynamic_split_threshold 100 --experiment_name finder_microbench_s0_dyn64_thr100_1t
}

s1() {  # datasets outer: one process loads once and loops over its cells
  provenance s1
  for key in $DATASETS; do
    IFS='|' read -r path label _ <<< "$(csv_of "$key")"
    local d="$OUT/s1_$key"; mkdir -p "$d"
    perf_wrap "s1_${key}_tree" "$OUT/bin/finder_microbench" --dataset=csv --train_csv="$path" --label_col="$label" \
      --nodes=tree --level=EvaluateProjection,FindBestConditionOblique --threads="1,$NPROC" --ap=real,none --out_dir="$d" --tune \
      2>&1 | tee "$OUT/logs/s1_${key}_tree.log"
    if [[ "$key" == HIGGS ]]; then
      local h="$OUT/s1_HIGGS_controls"; mkdir -p "$h/subsample" "$h/blocked" "$h/synthetic" "$h/bank256"
      "$OUT/bin/finder_microbench" --dataset=csv --train_csv="$path" --label_col="$label" --nodes=subsample \
        --threads="1,$NPROC" --out_dir="$h/subsample" --tune 2>&1 | tee "$OUT/logs/s1_HIGGS_subsample.log"
      "$OUT/bin/finder_microbench" --dataset=csv --train_csv="$path" --label_col="$label" --nodes=tree \
        --arm_order=blocked --threads="1,$NPROC" --out_dir="$h/blocked" --tune 2>&1 | tee "$OUT/logs/s1_HIGGS_blocked.log"
      "$OUT/bin/finder_microbench" --dataset=csv --train_csv="$path" --label_col="$label" --nodes=tree \
        --tree_bins=256 --tree_threshold=1000 --threads="1,$NPROC" --out_dir="$h/bank256" --tune \
        2>&1 | tee "$OUT/logs/s1_HIGGS_bank256.log"
      "$OUT/bin/finder_microbench" --dataset=synthetic --nodes=subsample --threads="1,$NPROC" \
        --out_dir="$h/synthetic" --tune 2>&1 | tee "$OUT/logs/s1_synthetic.log"
      for c in disable_std_upper_bound_vectorization exact_std_sort; do
        [[ -x "$OUT/bin/finder_microbench_$c" ]] || continue
        mkdir -p "$h/$c"
        # scalar binner: breakeven expected above 50000 rows (DESIGN 5.3), so widen the bank
        "$OUT/bin/finder_microbench_$c" --dataset=csv --train_csv="$path" --label_col="$label" --nodes=tree \
          --threads="1,$NPROC" --max_node_rows=262144 --out_dir="$h/$c" --tune 2>&1 | tee "$OUT/logs/s1_HIGGS_$c.log"
      done
    fi
  done
}

s2_cell() {  # one (dataset, bins, tau) node dump; untimed, so cells may run in parallel
  local key="$1" bins="$2" tau="$3" path label
  IFS='|' read -r path label _ <<< "$(csv_of "$key")"
  local tag="${key}_${bins}_thr${tau}" model="$OUT/nodes/model_${key}_${bins}_thr${tau}"
  local args=(--input_mode csv --train_csv "$path" --label_col "$label" --num_trees 8 --num_threads 8
    --feature_split_type Oblique --numerical_split_type "Dynamic Random Histogram"
    --histogram_num_bins "$bins" --dynamic_split_threshold "$tau" $SPAA_RF)
  if [[ -s "$OUT/nodes/node_hist_$tag.csv" ]]; then echo "s2 skip $tag (done)"; return; fi
  if ! grep -q "Model saved to" "$OUT/logs/s2_$tag.log" 2>/dev/null || [[ ! -s "$OUT/nodes/raw_$tag.csv" ]]; then
    ./bazel-bin/examples/train_oblique_forest "${args[@]}" --print_params_only > "$OUT/logs/s2_params_$tag.txt" 2>&1
    rm -rf "$model"
    ./bazel-bin/examples/train_oblique_forest "${args[@]}" --model_out_dir "$model" > "$OUT/logs/s2_$tag.log" 2>&1
    "$OUT/bin/dump_forest_nodes" --model "$model" --leaves --output "$OUT/nodes/raw_$tag.csv.part"
    mv "$OUT/nodes/raw_$tag.csv.part" "$OUT/nodes/raw_$tag.csv"
  fi
  "$PY" benchmarks/src/microbenchmarks/dynamic_threshold/summarize_nodes.py "$OUT/nodes/raw_$tag.csv" \
    "$OUT/nodes/node_hist_$tag.csv" "$OUT/nodes/subtree_stats_$tag.csv"
  rm -rf "$model" "$OUT/nodes/raw_$tag.csv"
  echo "s2 done $tag"
}

s2() {  # node-size histograms of harness-trained forests (8 trees per cell), models deleted
  provenance s2
  md5sum bazel-bin/examples/train_oblique_forest > "$OUT/logs/s2_harness_md5.txt"
  local jobs=${S2_JOBS:-6}
  for key in $DATASETS; do  # datasets outer: one dataset's CSV in the page cache at a time
    local pids=()
    for bins in 64 256; do
      for tau in $PROBE_TAUS; do
        s2_cell "$key" "$bins" "$tau" &
        pids+=($!)
        while (( $(jobs -rp | wc -l) >= jobs )); do sleep 5; done
      done
    done
    for p in "${pids[@]}"; do wait "$p" || { echo "s2 cell failed ($key)" >&2; exit 1; }; done
  done
}

s3() {
  rm -f "$OUT/validation_summary.csv"
  for key in $DATASETS; do
    IFS='|' read -r path _ sweep <<< "$(csv_of "$key")"
    local name; name=$(basename "$path" .csv)
    local meta="$OUT/s1_$key/finder_microbench_${name}_tree.binary_meta"
    local P; P=$(sed -n 's/^num_projections=//p' "$meta")
    for binner in hist64 hist256; do
      local e2e="$SWEEPS/dynamic_threshold_sweep_natural_${sweep}_$([[ $binner == hist64 ]] && echo avx2_64 || echo avx512_256).csv"
      for t in 1 "$NPROC"; do
        "$PY" benchmarks/src/microbenchmarks/dynamic_threshold/predict_e2e.py predict \
          --nodes_csv "$OUT/s1_$key/finder_microbench_nodes_${name}_tree.csv" --binner "$binner" \
          --node_dir "$OUT/nodes" --dataset_key "$key" --e2e_csv "$e2e" --out_dir "$OUT" \
          --num_projections "$P" --threads "$t" --threads_e2e 48
      done
    done
  done
  "$PY" benchmarks/src/microbenchmarks/dynamic_threshold/predict_e2e.py summarize --out_dir "$OUT"
}

case "${1:-}" in
  build) build;; s0) s0;; s1) s1;; s2) s2;; s3) s3;; s0chrono) s0chrono;;
  all) build; s0; s1; s2; s3; s0chrono;;
  rest) s2; s3; s0chrono;;
  *) echo "usage: $0 build|s0|s1|s2|s3|s0chrono|all|rest" >&2; exit 2;;
esac
