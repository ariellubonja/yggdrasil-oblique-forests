#!/usr/bin/env bash
# Follow-ups after the 2026-12-18 GBT strong-scaling efficiency review (YT8M moved from ariel-ydf-1 to ariel-ydf-4).
# BOX=1: after SUSY_T1 ends, stop gbtss before YT8M, rerun uncapped HIGGS T=192 (first run overlapped a bazel server).
# BOX=4: after gbtcap ends, rerun capped HIGGS T=4 (overlapped a find), uncapped HIGGS T=32 anchor, then the YT8M curve.
# YT8M T=2, 1 (30 trees) run on BOX=1 after its rerun (+3 h efficiency review: both boxes finish ~2.3 h sooner).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}; R=$HOME/yggdrasil-oblique-forests/ariel_notes/results
M=$R/2026-12-18_spo_gbt_strong_scaling_fullproj_300_trees_m8i_metal
C=$R/2026-12-18_spo_gbt_strong_scaling_fullproj_upstream_job_cap_higgs_susy_m8i_metal
run() {  # bin out ds T N tag
  local bin=$1 out=$2 ds=$3 T=$4 N=$5 tag=$6 nodes=$(( ($4 + 31) / 32 )) rc; local nl; nl=$(seq -s, 0 $((nodes - 1)))
  mkdir -p "$out/logs"; echo "$(date -u +%FT%TZ) start $tag nodes=$nl bin=$bin"
  /usr/bin/time -v -o "$out/logs/$tag.time" numactl --cpunodebind="$nl" --membind="$nl" "$PY" "$HERE/run_speedup_map.py" \
    --cells-file "$HERE/cells_gbt_strong_scaling_fullproj_$ds.json" --bin-dir "$bin" \
    --threads "$T" --trees "$N" --timeout 21600 --log-dir "$out/logs/$tag" --out "$out/$tag.csv"
  rc=$?; echo "$(date -u +%FT%TZ) done $tag rc=$rc"
}
D=$HOME/yggdrasil-oblique-forests/benchmarks/data
if [ "$BOX" = 1T1 ]; then  # 1-thread cells, run with the idle alarm's stop action paused (user OK, 2026-12-18)
  while tmux has-session -t gbtss 2>/dev/null; do sleep 30; done
  cat "$D/HIGGS_train_10500k.csv" > /dev/null; run ~/spo_vs_gbt/bin_main "$M" HIGGS 1 300 HIGGS_T1_N300
  cat "$D/youtube8m/youtube8m_video_train.csv" > /dev/null; run ~/spo_vs_gbt/bin_main "$M" YT8M 1 30 YT8M_T1_N30
elif [ "$BOX" = 1 ]; then
  until grep -q "done SUSY_T1_N300" "$M/driver.log"; do sleep 30; done
  # never kill our own session (after the 2026-12-18 alarm stop this runs inside gbtss, chained after ONLY=SUSY)
  if [ "$(tmux display-message -p '#S' 2>/dev/null)" != gbtss ]; then tmux kill-session -t gbtss; sleep 5; pkill -f "youtube8m_video_train.csv" || true; fi
  echo "$(date -u +%FT%TZ) stopped gbtss before YT8M"
  cat "$D/HIGGS_train_10500k.csv" > /dev/null; run ~/spo_vs_gbt/bin_main "$M" HIGGS 192 300 HIGGS_T192_N300_rerun
  cat "$D/youtube8m/youtube8m_video_train.csv" > /dev/null
  for T in ${BOX1_YT8M_T:-2 1}; do run ~/spo_vs_gbt/bin_main "$M" YT8M $T 30 YT8M_T${T}_N30; done
else
  while tmux has-session -t gbtcap 2>/dev/null; do sleep 30; done
  cat "$D/HIGGS_train_10500k.csv" > /dev/null
  run ~/spo_vs_gbt/bin_cap "$C" HIGGS 4 300 HIGGS_T4_N300_rerun
  run ~/spo_vs_gbt/bin_main "$R/2026-12-18_spo_gbt_strong_scaling_fullproj_uncapped_higgs_t192_calibration_ariel_ydf_4" HIGGS 32 300 HIGGS_T32_N300
  O=$R/2026-12-18_spo_gbt_strong_scaling_fullproj_youtube8m_ariel_ydf_4_m8i_metal; mkdir -p "$O"
  ONLY=YT8M YT8M_LOW_T="48 32 16 8 4" O=$O PY=$PY BIN=$HOME/spo_vs_gbt/bin_main bash "$HERE/run_gbt_strong_scaling_fullproj.sh" 2>&1 | tee "$O/driver.log"
fi
echo "$(date -u +%FT%TZ) FOLLOWUP DONE"
