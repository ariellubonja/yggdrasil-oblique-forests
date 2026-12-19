#!/usr/bin/env bash
# SPO-GBT strong scaling at P = F (spo_gbt_rand_vec_fullproj), m8i.metal-96xl, pinned to the first ceil(T/32) NUMA nodes.
# YouTube-8M at T <= 32 runs 30 trees (scaled x10 in the figure, T=48 at 30 trees checks the scaling), else 300 trees.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/gbt_venv/bin/python}
BIN=${BIN:-$HOME/spo_vs_gbt/bin_main}
O=${O:?set O to the results dir}
mkdir -p "$O/logs"
declare -A CSV=([HIGGS]=HIGGS_train_10500k.csv [SUSY]=SUSY_train_4500k.csv [YT8M]=youtube8m/youtube8m_video_train.csv)

run() {  # ds T N
  local ds=$1 T=$2 N=$3 nodes=$(( ($2 + 31) / 32 )) rc
  local nl; nl=$(seq -s, 0 $((nodes - 1)))
  local tag=${ds}_T${T}_N${N}
  echo "$(date -u +%FT%TZ) start $tag nodes=$nl"
  /usr/bin/time -v -o "$O/logs/$tag.time" numactl --cpunodebind="$nl" --membind="$nl" "$PY" "$HERE/run_speedup_map.py" \
    --cells-file "$HERE/cells_gbt_strong_scaling_fullproj_$ds.json" --bin-dir "$BIN" \
    --threads "$T" --trees "$N" --timeout 21600 --log-dir "$O/logs/$tag" --out "$O/$tag.csv"
  rc=$?
  echo "$(date -u +%FT%TZ) done $tag rc=$rc"
}
warm() { cat "$HOME/yggdrasil-oblique-forests/benchmarks/data/${CSV[$1]}" > /dev/null; }

ONLY=${ONLY:-HIGGS SUSY YT8M}  # subset of datasets to run (YT8M moved to ariel-ydf-4 on 2026-12-18 by the efficiency review)
on() { [[ " $ONLY " == *" $1 "* ]]; }
on HIGGS && { warm HIGGS; for T in 192 128 96 64 48 32 16 8 2 4 1; do run HIGGS $T 300; done; }
on SUSY && { warm SUSY; for T in 192 128 96 64 48 32 16 8 2 4 1; do run SUSY $T 300; done; }
on YT8M && { warm YT8M; for T in 192 128 96 64 48; do run YT8M $T 300; done
  for T in ${YT8M_LOW_T:-48 32 16 8 2 4 1}; do run YT8M $T 30; done; }
echo "$(date -u +%FT%TZ) ALL DONE"
