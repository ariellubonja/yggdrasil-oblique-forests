#!/bin/bash
# Code = git clone at origin/main + the uncommitted dataset_lists.{py,json} (copied in), binaries built here
# (toolchain already installed from SETUP_FRESH_BOX.md), m8i.metal-96xl (ariel-ydf-4 retyped 2026-12-02: no c8i.metal capacity).
set -euo pipefail
R=~/results/2026-12-02_trunk43_spo_w1_aa_w4_and_mix21_colrep_w16_r0_to_50pct_hao; mkdir -p $R/{bin,logs,data}
[ -d $R/code ] || git clone -q https://github.com/ariellubonja/yggdrasil-oblique-forests $R/code
cd $R/code; git fetch -q origin; git checkout -q --detach origin/main; echo "$(git rev-parse --short=8 HEAD)-dirty" > $R/GIT
cp $R/incoming/dataset_lists.py $R/incoming/dataset_lists.json benchmarks/src/distributed_spo_gbt/params/
git status --short
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u
bazel build -c opt //examples:train_oblique_forest //examples:train_distributed_gbt
cp -f bazel-bin/examples/train_oblique_forest bazel-bin/examples/train_distributed_gbt $R/bin/
sha256sum $R/bin/* | tee $R/bin/SHA256
echo BUILD_OK
