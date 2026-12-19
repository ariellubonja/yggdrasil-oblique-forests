#!/usr/bin/env bash
# ariel-spaa-ew-2: 16-lane MinMax variants (second phase) (measurement only) at 025a72b3 + revert 5e42cd20 (icx) -> ~/ew_lb/bin.
# Patch = bin_loop_variants_v3_measurement_only.patch (the v2 patch + BIN_SIMD_MINMAX). Source restored at the end.
set -uo pipefail
cd ~/yggdrasil-oblique-forests
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
V=~/ew_lb; OUT=$V/bin; L=$V/logs; mkdir -p $OUT $L
B=(bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx)
T=//examples:train_oblique_forest
TR=yggdrasil_decision_forests/learner/decision_tree/training.cc
FAIL=0
build() { local name="$1" defs="$2"; shift 2; [ -x $OUT/$name ] && { echo "=== $name exists"; return; }
  echo "=== $(date -u +%FT%TZ) build $name $defs $*"
  "${B[@]}" "$@" "--per_file_copt=.*training\\.cc@$defs" $T > $L/build_$name.log 2>&1; local rc=$?; echo "    rc=$rc"
  if [ $rc -eq 0 ]; then cp -f bazel-bin/examples/train_oblique_forest $OUT/$name && chmod u+w $OUT/$name; else FAIL=1; grep -E "error|Error" $L/build_$name.log | head -20; fi; }
git status --short; git log -1 --format=%h
git diff --quiet -- $TR || { echo "training.cc already modified"; exit 1; }
git apply $V/bin_loop_variants_v3_measurement_only.patch || { echo PATCH_FAILED; exit 1; }
I=-DBIN_FORCE_INLINE,-DEW_VARIANT=2
FC=--config=fine_chrono_evaluateprojection
build blk512_mm "$I,-DBIN_BLK=512,-DBIN_SIMD_MINMAX"
if [ $FAIL -eq 0 ]; then
build inl_v2_mm "$I,-DBIN_SIMD_MINMAX"
build f_blk512_mm "$I,-DBIN_BLK=512,-DBIN_SIMD_MINMAX" $FC
build f_inl_v2_mm "$I,-DBIN_SIMD_MINMAX" $FC
fi
git checkout -- $TR && echo "training.cc restored"; git status --short
"${B[@]}" $T > $L/build_default_restore.log 2>&1
cmp bazel-bin/examples/train_oblique_forest ~/spo_vs_gbt/bin_head_revert_fma/default && echo "bazel-bin restored == recorded default"
bazel shutdown > /dev/null 2>&1
ls -la $OUT; [ $FAIL -eq 0 ] && echo BUILD_ALL_DONE $(date -u +%FT%TZ) || echo BUILD_FAILED
