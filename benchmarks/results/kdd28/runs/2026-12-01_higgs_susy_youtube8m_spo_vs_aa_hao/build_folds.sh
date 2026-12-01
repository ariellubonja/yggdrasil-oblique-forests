#!/usr/bin/env bash
# Build each dataset's folds into data/build/<name>/, hashes into data/build/<name>.sha256 (run_queue.py starts a
# dataset's jobs once that file exists). Usage (run dir on the box): bash build_folds.sh <jobs> <name>...
set -uo pipefail
B=$(cd "$(dirname "$0")" && pwd); J=${1:?jobs}; shift
mkdir -p "$B/data/build" "$B/logs"
build() { n=$1; cd "$B/code" && "$B/code/.venv/bin/python" benchmarks/data/prep_higgs_susy_youtube8m_folds.py "$B/data/build/$n" --raw "$B/data/raw" \
  --only "$n" --sha "$B/data/build/$n.sha256.part" > "$B/logs/build_$n.log" 2>&1 && mv "$B/data/build/$n.sha256.part" "$B/data/build/$n.sha256" \
  && echo "BUILT $n" || echo "FAILED $n rc=$?"; }
export -f build; export B
printf '%s\n' "$@" | xargs -P "$J" -I{} bash -c 'build {}'
