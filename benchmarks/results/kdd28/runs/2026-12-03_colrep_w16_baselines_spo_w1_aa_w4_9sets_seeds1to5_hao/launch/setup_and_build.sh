#!/bin/bash
# Code = git clone at origin/main, binaries built here (toolchain from SETUP_FRESH_BOX.md), m8i.metal-96xl (ariel-ydf-4).
set -euo pipefail
R=~/results/2026-12-03_colrep_w16_baselines_spo_w1_aa_w4_9sets_seeds1to5_hao; mkdir -p $R/{bin,logs,data}
[ -d $R/code ] || git clone -q https://github.com/ariellubonja/yggdrasil-oblique-forests $R/code
cd $R/code; git fetch -q origin; git checkout -q --detach origin/main; git rev-parse --short=8 HEAD > $R/GIT
git status --short
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u
bazel build -c opt //examples:train_oblique_forest //examples:train_distributed_gbt
cp -f bazel-bin/examples/train_oblique_forest bazel-bin/examples/train_distributed_gbt $R/bin/
sha256sum $R/bin/* | tee $R/bin/SHA256
echo BUILD_OK
