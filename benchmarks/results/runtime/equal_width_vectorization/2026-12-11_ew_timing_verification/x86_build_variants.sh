#!/usr/bin/env bash
# ariel-spaa-ew-2: build verification binaries at 025a72b3 + revert 5e42cd20 (icx), into ~/ew_verify/bin.
# Stock: scalar, fine-EP chrono (default, scalar). Measurement-only EW variants: ew_v1/2/3, fine-EP ew_v2.
set -uo pipefail
cd ~/yggdrasil-oblique-forests
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
OUT=~/ew_verify/bin; L=~/ew_verify/logs; mkdir -p $OUT $L
B=(bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx)
T=//examples:train_oblique_forest
PATCH=~/ew_verify/ew_variant_measurement_only.patch
TR=yggdrasil_decision_forests/learner/decision_tree/training.cc
build() { local name="$1"; shift; echo "=== $(date -u +%FT%TZ) build $name $*"
  "${B[@]}" "$@" $T > $L/build_$name.log 2>&1; local rc=$?; echo "    rc=$rc"
  [ $rc -eq 0 ] && cp -f bazel-bin/examples/train_oblique_forest $OUT/$name && chmod u+w $OUT/$name; }
build default_rebuilt
cmp $OUT/default_rebuilt ~/spo_vs_gbt/bin_head_revert_fma/default && echo "default_rebuilt == recorded default binary" || echo "default_rebuilt DIFFERS from recorded default binary"
build scalar --config=disable_std_upper_bound_vectorization
build fine_ep_default --config=fine_chrono_evaluateprojection
build fine_ep_scalar --config=fine_chrono_evaluateprojection --config=disable_std_upper_bound_vectorization
git apply $PATCH || { echo PATCH_FAILED; exit 1; }
for v in 1 2 3; do build ew_v$v "--per_file_copt=.*training\\.cc@-DEW_VARIANT=$v"; done
build fine_ep_ew_v2 --config=fine_chrono_evaluateprojection "--per_file_copt=.*training\\.cc@-DEW_VARIANT=2"
build fine_ep_ew_v3 --config=fine_chrono_evaluateprojection "--per_file_copt=.*training\\.cc@-DEW_VARIANT=3"
git checkout -- $TR && echo "training.cc restored"; git status --short
build default_restore
ls -la $OUT; echo BUILD_ALL_DONE $(date -u +%FT%TZ)
