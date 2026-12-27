#!/bin/bash
# ariel-ydf-4: fresh clone at origin/main d9977482 (virtual workers + harness tables), icx opt build of both harness binaries.
set -eu
R=~/results/2026-12-10_colrep_w16_random_virtual_workers_single_machine_r0_to_100pct_23sets_seeds1to5_hao
G=~/results/2026-12-07_colrep_w16_gap_points_r30_40_50_75_100pct_random_and_placement_25sets_no_prostate_seeds1to5_hao
mkdir -p $R/logs $R/bin
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1 || true
[ -d $R/code/.git ] || git clone -q --reference $G/code https://github.com/ariellubonja/yggdrasil-oblique-forests $R/code
cd $R/code && git fetch -q origin && git checkout -q d99774820e3dc3f70215907dc5faca623191d828
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
bazel build -c opt //examples:train_oblique_forest //examples:train_distributed_gbt > $R/logs/build.log 2>&1
cp -f bazel-bin/examples/train_oblique_forest bazel-bin/examples/train_distributed_gbt $R/bin/
git rev-parse --short=8 HEAD > $R/GIT; sha256sum $R/bin/* > $R/bin/SHA256; echo m8i.metal-96xl > $R/MACHINE
strings $R/bin/train_oblique_forest | grep -m1 -i "intel(r) oneapi\|icx" > $R/bin/COMPILER || true
echo "BUILD_DONE $(date -u +%FT%TZ) $(sha256sum $R/bin/train_oblique_forest | cut -c1-12)" >> $R/logs/queue.log
