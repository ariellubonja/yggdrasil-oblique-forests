#!/usr/bin/env bash
# In-process MULTI_THREAD twin of the 2026-11-01 Vertex pfhm4fix grid: per-stage manager times via DGBT_BARRIER_CSV.
# Profile vertex_grid_pf (P = F, per-worker budget, 10 trees). In-process timing, never report it as distributed.
# Cache in tmpfs, built by the first W of each dataset x arm, so later cells report a lower train_incl_cache_s.
# HIGGS_TEST / SUSY_TEST: test CSVs whose labels match the train files (Vertex used *_floatlabel.csv).
# PERF=1: wrap each cell in `sudo perf record --call-graph lbr` (CLOCK_MONOTONIC, offset in <cell>/clock_offset) -> <cell>/perf.data. Timings then not clean.
# Usage: OUT=<dir> [SETS=..] [WORKERS="4 16"] [ARMS="aa spo"] [THREADS=6] run_mt_stage_grid.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); PARAMS=$HERE/../params/params.py
. "$(dirname "$PARAMS")/drift.sh"  # run_cell: pre-flight + drift stop
REPO=$(git -C "$HERE" rev-parse --show-toplevel); BIN=$REPO/bazel-bin/examples/train_distributed_gbt
D=${DATA:-$REPO/benchmarks/data}; OUT=${OUT:?set OUT}; WORK=${WORK:-/dev/shm/dgbt_mt_work}
SETS=${SETS:-"youtube8m epsilon higgs susy"}; WORKERS=${WORKERS:-"4 16"}; ARMS=${ARMS:-"aa spo"}; THREADS=${THREADS:-6}
eval "$(python3 "$PARAMS" export vertex_grid_pf.spo Q_)"
PY=$REPO/.venv/bin/python; [ -x "$PY" ] || PY=python3
row() { case $1 in  # train test label F (Vertex DATASETS in run_vertex_barriers.py)
  youtube8m) echo "$D/youtube8m/youtube8m_video_train.csv $D/youtube8m/youtube8m_video_validate.csv class 1152";;
  epsilon) echo "$D/epsilon_normalized_train.csv ${EPS_TEST:-$HOME/spo_vs_gbt/data/epsilon_test_100k.csv} label 2000";;
  higgs) echo "$D/HIGGS_train_10500k.csv ${HIGGS_TEST:-$D/HIGGS_test_500k.csv} class 28";;
  susy) echo "$D/SUSY_train_4500k.csv ${SUSY_TEST:-$D/SUSY_test_500k.csv} class 18";;
  *) echo "unknown set $1" >&2; exit 2;; esac; }
mkdir -p "$OUT"; CELLS=$OUT/cells.csv
[ -f "$CELLS" ] || echo "tag,dataset,arm,workers,threads,exponent,rc,train_incl_cache_s,accuracy,max_rss_kb,start_utc,end_utc,commit" > "$CELLS"
COMMIT=$(git -C "$REPO" rev-parse --short=8 HEAD)
for ds in $SETS; do read -r TR TE LB F <<< "$(row "$ds")"
  for arm in $ARMS; do rm -rf "$WORK"; mkdir -p "$WORK"  # one cache per dataset x arm, reused across W (no W in its signature)
  for W in $WORKERS; do
    TAG=${ds}_${arm}_w$W; C=$OUT/$TAG
    grep -q "^$TAG,.*,0,[0-9]" "$CELLS" && { echo "skip $TAG (done)"; continue; }
    mkdir -p "$C"; export DGBT_BARRIER_CSV=$C/barriers.csv; rm -f "$DGBT_BARRIER_CSV"
    PROF=vertex_grid_pf.aa; AX=AXIS_ALIGNED; E=-; S=()
    if [ "$arm" = spo ]; then PROF=vertex_grid_pf.spo; AX=SPARSE_OBLIQUE
      E=$(python3 -c "import math;p=max(1,$F//$W);print(f'{math.log(p-0.5)/math.log($F):.6f}' if p>1 else '0.0')")
      S=(--sparse_oblique_num_projections_exponent "$E" --sparse_oblique_projection_density_factor "$Q_SPO_DENSITY"
         --sparse_oblique_max_num_projections "$Q_SPO_MAX_PROJECTIONS" --sparse_oblique_split_budget="$Q_SPLIT_BUDGET"); fi
    _PREFLIGHTED=" "  # the exponent changes per cell, so pre-flight every cell
    T0=$(date -u +%FT%TZ); rc=0; P=()
    [ "${PERF:-0}" = 1 ] && P=(sudo --preserve-env=DGBT_BARRIER_CSV perf record -q -F "${PERF_FREQ:-499}" --call-graph lbr
      --clockid monotonic -o "$C/perf.data" --)
    [ "${PERF:-0}" = 1 ] && python3 -c "import time;print(time.time()-time.monotonic())" > "$C/clock_offset"
    DRIFT_EXPECT="F=$F W=$W" run_cell "$PROF" "$C/run.log" /usr/bin/time -v ${P[@]+"${P[@]}"} "$BIN" --alsologtostderr --train_csv "$TR" \
      --test_csv "$TE" --label "$LB" --work_dir "$WORK" --num_workers "$W" --num_threads "$THREADS" --num_trees "$Q_TREES" \
      --max_depth "$Q_MAX_DEPTH" --split_axis "$AX" --worker_logs=false ${S[@]+"${S[@]}"} || rc=$?
    TS=$(grep -o "Training (incl. cache creation) took [^ ]*" "$C/run.log" | awk '{print $NF}')
    ACC=$(grep -m1 "^Accuracy:" "$C/run.log" | awk '{print $2}'); RSS=$(grep "Maximum resident" "$C/run.log" | awk '{print $NF}')
    echo "$TAG,$ds,$arm,$W,$THREADS,$E,$rc,$TS,$ACC,$RSS,$T0,$(date -u +%FT%TZ),$COMMIT" >> "$CELLS"
    [ -s "$DGBT_BARRIER_CSV" ] && "$PY" "$HERE/summarize_barriers.py" "$DGBT_BARRIER_CSV" > "$C/summary.txt" 2>&1
    echo "$(date -u +%FT%TZ) $TAG rc=$rc train=$TS acc=$ACC rss_kb=$RSS"
  done; done; done
rm -rf "$WORK"; echo "$(date -u +%FT%TZ) grid finished"
