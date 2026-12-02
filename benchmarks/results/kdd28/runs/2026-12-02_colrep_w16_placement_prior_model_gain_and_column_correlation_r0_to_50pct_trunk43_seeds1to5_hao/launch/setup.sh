#!/bin/bash
# Run dir from the trunk43 run on this box: same git checkout (d0d93299 + dataset_lists.{py,json}), same binaries
# (train_distributed_gbt f171a9ee..., built on this box), plus kdd28_params.json patched with the two placement r0_to_50pct
# profiles (incoming/patch_params.py) and show_model built here in that checkout (warm bazel cache).
set -euo pipefail
T=~/results/2026-12-02_trunk43_spo_w1_aa_w4_and_mix21_colrep_w16_r0_to_50pct_hao
R=~/results/2026-12-02_colrep_w16_placement_prior_model_gain_and_column_correlation_r0_to_50pct_trunk43_seeds1to5_hao
mkdir -p $R/{bin,logs}
[ -d $R/code ] || cp -a $T/code $R/code
cp $T/GIT $R/GIT; echo "$1" > $R/MACHINE
python3 $R/incoming/patch_params.py $R/code/benchmarks/src/distributed_spo_gbt/params/kdd28_params.json $R/incoming/profiles_r0_to_50pct.txt || true
cd $T/code; set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u
bazel build -c opt //yggdrasil_decision_forests/cli:show_model > $R/logs/build_show_model.log 2>&1
cp -f $T/bin/train_distributed_gbt $T/bin/train_oblique_forest bazel-bin/yggdrasil_decision_forests/cli/show_model $R/bin/
sha256sum $R/bin/* | tee $R/bin/SHA256
cd $R/code && git status --short && echo SETUP_OK
