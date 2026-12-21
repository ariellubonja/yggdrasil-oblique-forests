#!/usr/bin/env bash
# Scalar-binner (64 bins) arm of fig:threshold-sensitivity: e2e threshold sweep + finder microbenchmark.
# Usage: run_scalar_breakeven.sh data|build|micro|sweep|anchor   (env DATASETS, DATA_DIR, OUT, PY)
# Run from a clean worktree at origin/main. Datasets live in DATA_DIR and are symlinked into benchmarks/data.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
DATASETS=${DATASETS:-"HIGGS SUSY Epsilon YouTube8M"}
DATA_DIR=${DATA_DIR:-$PWD/benchmarks/data}
OUT=${OUT:-benchmarks/results/runtime/dynamic_histogram_breakeven/finder_microbench_m7i_spaa_rf_profile}
PY=${PY:-python3}
SCALAR=--config=disable_std_upper_bound_vectorization
SPAA_RF="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
# The paper's 26-point ladder plus a tail past the scalar break-even (> 262k rows in the microbenchmark).
LADDER="100 200 300 400 500 600 700 800 900 1000 1200 1400 1600 1800 2000 2500 3000 3500 4000 4500 5000 6000 7000 8000 9000 10000 12000 15000 20000 30000 50000 75000 100000 150000 200000 300000 500000 1000000"
case "$OUT" in /tmp/*) echo "OUT must not be under /tmp" >&2; exit 2;; esac
mkdir -p "$OUT/logs"

spec() {  # key -> "file|label|sweep name|expected bytes (ariel-ydf-2, 2026-12-16)"
  case "$1" in
    HIGGS) echo "HIGGS_with_header.csv|class|higgs|8035498257";;
    SUSY) echo "SUSY_with_header.csv|class|susy|2390277737";;
    Epsilon) echo "epsilon_normalized_train.csv|label|epsilon|15699544601";;
    YouTube8M) echo "youtube8m/youtube8m_video_train.csv|class|youtube8m|56293879593";;
    *) echo "unknown dataset $1" >&2; exit 2;;
  esac
}

provenance() {
  {
    echo "date_utc: $(date -u +%FT%TZ)  stage: $1  DATASETS: $DATASETS"
    echo "git_sha: $(git rev-parse --short HEAD)  dirty files: $(git status --porcelain -- yggdrasil_decision_forests examples | wc -l)"
    echo "host: $(hostname)  machine: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)  nproc: $(nproc)"
    echo "smt_active: $(cat /sys/devices/system/cpu/smt/active)  no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
  } | tee "$OUT/logs/provenance_scalar_$(date -u +%Y%m%dT%H%M%SZ)_$1_$(hostname).txt"
}

data() {  # repo download scripts, then byte-size check against the files the September sweeps used
  provenance data
  mkdir -p "$DATA_DIR"
  for key in $DATASETS; do
    IFS='|' read -r file _ _ bytes <<< "$(spec "$key")"
    if [[ ! -s "$DATA_DIR/$file" ]]; then
      case "$key" in
        HIGGS|SUSY)
          local id lower nfeat; lower=$(echo "$key" | tr '[:upper:]' '[:lower:]')
          [[ $key == HIGGS ]] && { id=280; nfeat=28; } || { id=279; nfeat=18; }
          (cd "$DATA_DIR" && wget -q -c -O "$lower.zip" "https://archive.ics.uci.edu/static/public/$id/$lower.zip" \
            && unzip -o -q "$lower.zip" && gzip -d -f "$key.csv.gz" \
            && { echo "class,$(seq -s, -f 'feature%g' 1 "$nfeat")"; cat "$key.csv"; } > "$file" \
            && rm -f "$lower.zip" "$key.csv");;
        Epsilon) "$PY" benchmarks/data/download_epsilon.py && mv -f benchmarks/data/epsilon_normalized_train.csv "$DATA_DIR/$file" 2>/dev/null || true
                 rm -rf benchmarks/data/epsilon_parquet_temp;;
        YouTube8M) "$PY" benchmarks/data/download_youtube8m.py --partitions train
                   [[ -s "$DATA_DIR/$file" ]] || mv -f "benchmarks/data/$file" "$DATA_DIR/$file"
                   rm -rf benchmarks/data/youtube8m/tfrecord_temp;;
      esac
    fi
    local got; got=$(stat -c %s "$DATA_DIR/$file")
    [[ "$got" == "$bytes" ]] || { echo "SIZE MISMATCH $file: $got vs $bytes" >&2; exit 1; }
    echo "data ok $file ($got bytes)"
    if [[ "$DATA_DIR" != "$PWD/benchmarks/data" ]]; then
      mkdir -p "benchmarks/data/$(dirname "$file")"
      ln -sfn "$DATA_DIR/$file" "benchmarks/data/$file"
    fi
  done
}

build() {  # scalar microbench with the sweep's flags; the sweep script builds its own harness
  provenance build
  source benchmarks/src/utils/bench_common.sh
  EXTRA_BAZEL_CONFIGS_ARR=("$SCALAR")
  bazel_build -c opt --cxxopt="-O3" --cxxopt="-march=native" \
    //benchmarks/src/microbenchmarks/dynamic_threshold:finder_microbench
  mkdir -p "$OUT/bin"
  cp -f bazel-bin/benchmarks/src/microbenchmarks/dynamic_threshold/finder_microbench \
    "$OUT/bin/finder_microbench_disable_std_upper_bound_vectorization"
}

micro() {  # 48 threads only (the e2e comparison), bank up to 4M rows so a late crossing is still found
  provenance micro
  for key in $DATASETS; do
    IFS='|' read -r file label _ _ <<< "$(spec "$key")"
    local d="$OUT/s1_${key}_scalar"; mkdir -p "$d"
    "$OUT/bin/finder_microbench_disable_std_upper_bound_vectorization" --dataset=csv \
      --train_csv="benchmarks/data/$file" --label_col="$label" --nodes=tree --level=EvaluateProjection --ap=real \
      --arms=exact,hist64 --threads="$(nproc)" --max_node_rows=4194304 --out_dir="$d" --tune \
      2>&1 | tee "$OUT/logs/s1_${key}_scalar.log"
  done
}

sweep() {  # one sweep file per dataset, named like the paper's natural_* sweeps
  provenance sweep
  for key in $DATASETS; do
    IFS='|' read -r file label name _ <<< "$(spec "$key")"
    EXTRA_BAZEL_CONFIGS="$SCALAR" CSV_DATASETS_OVERRIDE="benchmarks/data/$file|$label" TRUNK_DATASETS_OVERRIDE="" \
    DYNAMIC_SPLIT_THRESHOLDS_OVERRIDE="$LADDER" \
    EXTRA_TRAIN_ARGS="--feature_split_type Oblique --numerical_split_type \"Dynamic Random Histogram\" --histogram_num_bins 64 $SPAA_RF" \
      bash benchmarks/src/dynamic_histogram_threshold_sweep.sh "natural_${name}_scalar_64" < /dev/null
  done
}

anchor() {  # vectorized AVX2/64 points on the same box, so scalar vs vectorized carries no host offset
  provenance anchor
  for key in $DATASETS; do
    IFS='|' read -r file label name _ <<< "$(spec "$key")"
    EXTRA_BAZEL_CONFIGS="" CSV_DATASETS_OVERRIDE="benchmarks/data/$file|$label" TRUNK_DATASETS_OVERRIDE="" \
    DYNAMIC_SPLIT_THRESHOLDS_OVERRIDE="100 400 10000" \
    EXTRA_TRAIN_ARGS="--feature_split_type Oblique --numerical_split_type \"Dynamic Random Histogram\" --histogram_num_bins 64 $SPAA_RF" \
      bash benchmarks/src/dynamic_histogram_threshold_sweep.sh "natural_${name}_avx2_64_anchor_$(hostname)" < /dev/null
  done
}

case "${1:-}" in
  data) data;; build) build;; micro) micro;; sweep) sweep;; anchor) anchor;;
  *) echo "usage: $0 data|build|micro|sweep|anchor" >&2; exit 2;;
esac
