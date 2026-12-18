#!/usr/bin/env bash
# Builds the 4 SPAA code versions with -g (icx -O3 -march=native) into $OUT/bin/<arm>.
# May-2025 branches build with bazel 6.5.0 (WORKSPACE), the fork with its pinned bazel.
# Usage: build_spaa_versions.sh <out_dir> [fork_ref]   (fork_ref defaults to origin/main)
set -euo pipefail
OUT=$1; FORK_REF=${2:-origin/main}
REPO=/home/ubuntu/yggdrasil-oblique-forests; WT=/home/ubuntu/wt
mkdir -p "$OUT/bin" "$WT"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
git -C $REPO fetch -q origin
COPTS=(-c opt --copt=-g --strip=never --cxxopt=-O3 --copt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx)
# FRAMEPTR=1: keep frame pointers (Advisor then attaches ~7 points more of May-2025 training to its kernels, 2026-12-14)
[[ ${FRAMEPTR:-0} == 1 ]] && COPTS+=(--copt=-fno-omit-frame-pointer --copt=-mno-omit-leaf-frame-pointer)
SG=""; [[ ${STACKGROWER:-0} == 1 ]] && SG="-stackgrower"   # May-based branches with the 72106329 stack grower
SG="$SG${BRANCH_SUFFIX:-}"   # BRANCH_SUFFIX=-fastcsv: May harness with the fork's single-pass CSV loader
build() { # arm ref bazel extra...   ONLY="fork ..." builds just those arms
  local arm=$1 ref=$2 bz=$3; shift 3
  [[ -z ${ONLY:-} || " $ONLY " == *" $arm "* ]] || return 0
  local d=$WT/roofline_$arm${SG:+_sg}
  [[ -d $d ]] || git -C $REPO worktree add -q --detach $d $ref
  git -C $d checkout -q --detach $ref
  echo "=== $(date -u +%FT%TZ) build $arm @ $(git -C $d rev-parse --short HEAD)"
  (cd $d && $bz build "${COPTS[@]}" "$@" //examples:train_oblique_forest)
  cp -f $d/bazel-bin/examples/train_oblique_forest $OUT/bin/$arm; chmod u+w $OUT/bin/$arm
  git -C $d rev-parse HEAD > $OUT/bin/$arm.gitsha
  echo "    icx strings: $(strings $OUT/bin/$arm | grep -c -i -E 'intel|svml' || true)"
}
B65="env USE_BAZEL_VERSION=6.5.0 bazel"
build may2025      origin/roofline/may2025$SG            "$B65" --config=linux_cpp17
build may2025_hwy  origin/roofline/may2025-hwy$SG        "$B65" --config=linux_cpp17
build ourprs       ${OURPRS_REF:-origin/roofline/may2025-hwy-ourprs$SG} "$B65" --config=linux_cpp17   # OURPRS_REF: e.g. the -gbtfixes branch
build fork         $FORK_REF                          bazel
build fork_scalar  $FORK_REF                          bazel --config=disable_std_upper_bound_vectorization   # "Random Hist. scalar"
echo "BUILD_ALL_DONE $(date -u +%FT%TZ)"
