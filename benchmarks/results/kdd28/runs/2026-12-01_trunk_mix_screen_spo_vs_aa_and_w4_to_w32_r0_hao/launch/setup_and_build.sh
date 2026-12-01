#!/bin/bash
# Code = git clone at origin/main + the uncommitted prep script and eval_suites.json (copied in), binaries built here
# (toolchain already installed from SETUP_FRESH_BOX.md), folds generated here in parallel with the build.
set -euo pipefail
R=~/results/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao; mkdir -p $R/{bin,logs,data}
[ -d $R/code ] || git clone -q https://github.com/ariellubonja/yggdrasil-oblique-forests $R/code
cd $R/code; git fetch -q origin; git checkout -q --detach origin/main; echo "$(git rev-parse --short=8 HEAD)-dirty" > $R/GIT
cp $R/incoming/prep_trunk_generator_screen_folds.py benchmarks/data/; cp $R/incoming/eval_suites.json benchmarks/src/distributed_spo_gbt/params/
git status --short
( python3 benchmarks/data/prep_trunk_generator_screen_folds.py $R/data --suite mix_screen --jobs 23 > $R/logs/prep.log 2>&1; echo "PREP_EXIT $?" >> $R/logs/prep.log ) &
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u
bazel build -c opt //examples:train_oblique_forest //examples:train_distributed_gbt
cp -f bazel-bin/examples/train_oblique_forest bazel-bin/examples/train_distributed_gbt $R/bin/
sha256sum $R/bin/* | tee $R/bin/SHA256
echo BUILD_OK; wait; tail -2 $R/logs/prep.log
