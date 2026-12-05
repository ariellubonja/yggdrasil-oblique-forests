#!/bin/bash
# Code = git clone at origin/main, binaries built here (toolchain from SETUP_FRESH_BOX.md). Box ariel-ydf-4 (m8i.metal-96xl).
set -euo pipefail
RUN=2026-12-04_spo_w4_w8_w32_and_w1_aa_fill_beyondarena_wide_tall_7sets_seeds1to5_hao
R=~/results/$RUN; P=~/results/2026-12-03_colrep_w16_baselines_spo_w1_aa_w4_9sets_seeds1to5_hao; mkdir -p $R/{bin,logs,data}
[ -d $R/code ] || git clone -q https://github.com/ariellubonja/yggdrasil-oblique-forests $R/code
cd $R/code; git fetch -q origin; git checkout -q --detach origin/main; git rev-parse --short=8 HEAD > $R/GIT; git status --short
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u
# Root disk is 99 % full: bazel output root in /dev/shm, removed after the copy.
B="bazel --output_user_root=/dev/shm/bazel_root_fill"
$B build -c opt //examples:train_oblique_forest //examples:train_distributed_gbt
cp -f bazel-bin/examples/train_oblique_forest bazel-bin/examples/train_distributed_gbt $R/bin/
sha256sum $R/bin/* | tee $R/bin/SHA256; $B shutdown; rm -rf /dev/shm/bazel_root_fill; echo BUILD_OK
# Folds: kick, mercedes, prostate, top_tagging, loan_default from the 2026-12-03 run (sha256-checked there). covertype, rossmann built here.
mkdir -p $R/data/folds; for d in $(ls $P/data/folds); do ln -sfn $(readlink -f $P/data/folds/$d) $R/data/folds/$d; done
[ -x $R/venv/bin/python ] || { python3 -m venv $R/venv && $R/venv/bin/pip install -q numpy==2.5.2 pandas==3.0.5 scikit-learn==1.9.0 pyarrow==25.0.1 tables scipy; }
$R/venv/bin/python $R/code/benchmarks/data/prep_beyondarena_candidate_folds.py $R/data/ba --only covertype,rossmann_store_sales
for d in covertype rossmann_store_sales; do ln -sfn $R/data/ba/folds/$d $R/data/folds/$d; done
ls -la $R/data/folds; echo PREP_OK
