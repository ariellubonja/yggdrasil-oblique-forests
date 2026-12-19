#!/usr/bin/env bash
# ariel-spaa-ew-2: measurement-only binning-loop variants at 025a72b3 + revert 5e42cd20 (icx) -> ~/ew_cycles/bin.
# Patch = bin_loop_variants_measurement_only.patch (includes the earlier EW_VARIANT patch). Source restored at the end.
set -uo pipefail
cd ~/yggdrasil-oblique-forests
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
V=~/ew_cycles; OUT=$V/bin; L=$V/logs; mkdir -p $OUT $L
B=(bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx)
T=//examples:train_oblique_forest
TR=yggdrasil_decision_forests/learner/decision_tree/training.cc
build() { local name="$1" defs="$2"; shift 2; [ -x $OUT/$name ] && { echo "=== $name exists"; return; }
  echo "=== $(date -u +%FT%TZ) build $name $defs $*"
  "${B[@]}" "$@" "--per_file_copt=.*training\\.cc@$defs" $T > $L/build_$name.log 2>&1; local rc=$?; echo "    rc=$rc"
  [ $rc -eq 0 ] && cp -f bazel-bin/examples/train_oblique_forest $OUT/$name && chmod u+w $OUT/$name; }
git status --short; git log -1 --format=%h
git apply $V/bin_loop_variants_measurement_only.patch || { echo PATCH_FAILED; exit 1; }
I=-DBIN_FORCE_INLINE
FC=--config=fine_chrono_evaluateprojection
for v in 2 3; do
  build f_inl_v$v "$I,-DEW_VARIANT=$v" $FC
  build f_2p_v$v "$I,-DEW_VARIANT=$v,-DBIN_TWOPASS" $FC
  build f_lean_v$v "$I,-DEW_VARIANT=$v,-DBIN_LEAN_UPDATE=1" $FC
  build f_lean2p_v$v "$I,-DEW_VARIANT=$v,-DBIN_LEAN_UPDATE=1,-DBIN_TWOPASS" $FC
done
build f_lean2_v2 "$I,-DEW_VARIANT=2,-DBIN_LEAN_UPDATE=2" $FC
build f_splith_v2 "$I,-DEW_VARIANT=2,-DBIN_SPLIT_HIST" $FC
for v in 2 3; do
  build inl_v$v "$I,-DEW_VARIANT=$v"
  build 2p_v$v "$I,-DEW_VARIANT=$v,-DBIN_TWOPASS"
  build lean_v$v "$I,-DEW_VARIANT=$v,-DBIN_LEAN_UPDATE=1"
  build lean2p_v$v "$I,-DEW_VARIANT=$v,-DBIN_LEAN_UPDATE=1,-DBIN_TWOPASS"
done
build lean2_v2 "$I,-DEW_VARIANT=2,-DBIN_LEAN_UPDATE=2"
build splith_v2 "$I,-DEW_VARIANT=2,-DBIN_SPLIT_HIST"
build stats_v2 "$I,-DEW_VARIANT=2,-DBIN_TWOPASS,-DBIN_STATS"
build stats_v3 "$I,-DEW_VARIANT=3,-DBIN_TWOPASS,-DBIN_STATS"
# round 2: pass-1 floor (null lookup) and a 16-lane exact EW (two-pass)
build f_null2p "$I,-DEW_VARIANT=2,-DBIN_TWOPASS,-DBIN_NULL_LOOKUP" $FC
build f_simd2p_v2 "$I,-DEW_VARIANT=2,-DBIN_TWOPASS,-DBIN_SIMD_EW" $FC
build f_simdlean2p_v2 "$I,-DEW_VARIANT=2,-DBIN_TWOPASS,-DBIN_SIMD_EW,-DBIN_LEAN_UPDATE=1" $FC
build simd2p_v2 "$I,-DEW_VARIANT=2,-DBIN_TWOPASS,-DBIN_SIMD_EW"
build simdlean2p_v2 "$I,-DEW_VARIANT=2,-DBIN_TWOPASS,-DBIN_SIMD_EW,-DBIN_LEAN_UPDATE=1"
git checkout -- $TR && echo "training.cc restored"; git status --short
"${B[@]}" $T > $L/build_default_restore.log 2>&1
cmp bazel-bin/examples/train_oblique_forest ~/spo_vs_gbt/bin_head_revert_fma/default && echo "bazel-bin restored == recorded default"
ls -la $OUT; echo BUILD_ALL_DONE $(date -u +%FT%TZ)
