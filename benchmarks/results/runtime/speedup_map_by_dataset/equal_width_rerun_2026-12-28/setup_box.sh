#!/usr/bin/env bash
# Build on the box: origin/main at $1 + revert of 5e42cd20 (SPAA model parity), icx, in its own worktree.
set -uo pipefail
SHA=$1; WT=~/wt/ew_inlined; BIN=~/spo_vs_gbt/bin_ew_inlined
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer
echo off | sudo tee /sys/devices/system/cpu/smt/control >/dev/null 2>&1
cd ~/yggdrasil-oblique-forests && git fetch -q origin && git worktree prune
[ -d $WT ] || git worktree add -q --detach $WT $SHA || { echo EW_SETUP_FAIL worktree; exit 1; }
cd $WT && [ "$(git rev-parse HEAD)" = "$(git rev-parse $SHA)" ] || { echo EW_SETUP_FAIL sha; exit 1; }
git diff --quiet && { git apply ~/ew_rerun/revert_5e42cd20.patch || { echo EW_SETUP_FAIL patch; exit 1; }; }
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
export PATH=$HOME/.local/bin:/usr/local/bin:$PATH
mkdir -p $BIN ~/spo_vs_gbt/logs
bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx //examples:train_oblique_forest > ~/ew_rerun/build.log 2>&1 \
  || { tail -5 ~/ew_rerun/build.log; echo EW_SETUP_FAIL build; exit 1; }
cp -f bazel-bin/examples/train_oblique_forest $BIN/default
echo "$SHA+revert5e42cd20" > $BIN/default.gitsha
readelf -p .comment $BIN/default | grep -o "Intel.*Compiler [0-9.]*" | head -1
echo "cpus $(nproc) smt $(cat /sys/devices/system/cpu/smt/active) noturbo $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null) mem $(free -g | awk '/Mem/{print $2}')G disk $(df -h ~ | tail -1 | awk '{print $4}')"
echo EW_SETUP_OK $(date -u +%FT%TZ)
