#!/usr/bin/env bash
# setup_box.sh <dataset...>: worktree at commit.txt, icx build, data and drift checks. Prints SETUP_OK or SETUP_FAIL.
set -uo pipefail
RD=~/tau_depth; COMMIT=$(cat $RD/commit.txt); MAIN=~/yggdrasil-oblique-forests; WT=~/wt/tau_depth
die() { echo "SETUP_FAIL $*"; exit 1; }
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer
echo off | sudo tee /sys/devices/system/cpu/smt/control >/dev/null 2>&1
[ "$(nproc)" = 48 ] || die "nproc $(nproc), want 48"
# These boxes' ~/yggdrasil-oblique-forests is a plain copy, not a git checkout, so clone the fork at the commit.
[ -d $WT/.git ] || { mkdir -p $WT && cd $WT && git init -q && git remote add origin https://github.com/ariellubonja/yggdrasil-oblique-forests.git; } || die init
cd $WT && { git cat-file -e $COMMIT 2>/dev/null || GIT_TERMINAL_PROMPT=0 git fetch -q --depth 1 origin $COMMIT; } && git checkout -q --detach $COMMIT || die clone
cd $WT && [ "$(git rev-parse HEAD)" = "$COMMIT" ] && git diff --quiet || die "worktree not clean at $COMMIT"
source $RD/cells.sh
bash $RD/get_data.sh "$@" > $RD/data.log 2>&1 & dp=$!   # downloads run next to the build, nothing is timed yet
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
export PATH=$HOME/.local/bin:/usr/local/bin:$PATH
bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx //examples:train_oblique_forest > $RD/build.log 2>&1 || { tail -5 $RD/build.log; die build; }
check_params || die drift
wait $dp || { cat $RD/data.log; die data; }
echo "$(readelf -p .comment $BIN | grep -o 'Intel.*Compiler [0-9.]*' | head -1) smt $(cat /sys/devices/system/cpu/smt/active) noturbo $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null)"
echo "SETUP_OK $(date -u +%FT%TZ)"
