#!/bin/bash
# Shard box ariel-ydf-5 (m8i.96xlarge): colrep seeds 4-5. Toolchain per SETUP_FRESH_BOX.md if missing, same git commit and
# copied dataset_lists.{py,json} as ariel-ydf-4, build here, mixture folds rebuilt here and checked against the manifest.
set -euo pipefail
R=~/results/2026-12-02_trunk43_spo_w1_aa_w4_and_mix21_colrep_w16_r0_to_50pct_hao; mkdir -p $R/{bin,logs}
G=$(cut -d- -f1 $R/incoming/GIT); cp $R/incoming/GIT $R/GIT
[ -d $R/code ] || git clone -q https://github.com/ariellubonja/yggdrasil-oblique-forests $R/code
cd $R/code; git fetch -q origin; git checkout -q --detach $G
cp $R/incoming/dataset_lists.py $R/incoming/dataset_lists.json benchmarks/src/distributed_spo_gbt/params/
if ! command -v bazel >/dev/null || [ ! -d /opt/intel/oneapi ]; then SKIP_BUILD=1 SKIP_DATASETS=1 SKIP_SMT=1 bash benchmarks/setup_fresh_box.sh >/dev/null; fi
F=~/results/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao/data; mkdir -p $F
( python3 benchmarks/data/prep_trunk_generator_screen_folds.py $F --suite mix_screen --only $(cat $R/incoming/passers.txt) --jobs 21 > $R/logs/prep.log 2>&1; echo "PREP_EXIT $?" >> $R/logs/prep.log ) &
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u
bazel build -c opt //examples:train_oblique_forest //examples:train_distributed_gbt
cp -f bazel-bin/examples/train_oblique_forest bazel-bin/examples/train_distributed_gbt $R/bin/
sha256sum $R/bin/* | tee $R/bin/SHA256
echo BUILD_OK; wait; tail -2 $R/logs/prep.log
