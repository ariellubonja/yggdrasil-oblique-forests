#!/usr/bin/env bash
# Build the fork with the split loop + vectorized Equal Width (icx, -g, frame pointers), then 5 Advisor rooflines on YouTube-8M.
set -uo pipefail
RD=~/roofline_split; WT=~/wt/roofline_split; OUT=$RD/out; CSV=~/yggdrasil-oblique-forests/benchmarks/data/youtube8m/youtube8m_video_train.csv
fail() { echo "RL_FAIL $*"; sudo shutdown -h +20; exit 1; }
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer; echo off | sudo tee /sys/devices/system/cpu/smt/control >/dev/null 2>&1
[ -s $CSV ] || fail csv; mkdir -p $OUT/bin; cd ~/yggdrasil-oblique-forests && git fetch -q origin && git worktree prune
[ -d $WT ] || git worktree add -q --detach $WT $(cat $RD/commit.txt) || fail worktree
cd $WT && git checkout -q -- . && rm -f yggdrasil_decision_forests/learner/decision_tree/histogram_ew_hwy.{cc,h}
for p in vectorized_equal_width_highway regression_split_loop_and_equal_width; do git apply $RD/$p.patch || fail "patch $p"; done
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u; export PATH=$HOME/.local/bin:/usr/local/bin:$PATH; which advisor || fail advisor
bazel build -c opt --copt=-g --strip=never --cxxopt=-O3 --copt=-march=native --copt=-fno-omit-frame-pointer --copt=-mno-omit-leaf-frame-pointer --repo_env=CC=icx --repo_env=CXX=icpx \
  "--per_file_copt=.*training\\.cc@-DBIN_HWY,-DBIN_BLK=512,-DBIN_BLK_STRUCT" //examples:train_oblique_forest > $RD/build.log 2>&1 || { tail -5 $RD/build.log; fail build; }
cp -f bazel-bin/examples/train_oblique_forest $OUT/bin/fork; chmod u+w $OUT/bin/fork; echo "$(cut -c1-8 $RD/commit.txt)+ew_highway+split_loop" > $OUT/bin/fork.gitsha; echo "RL_BUILT $(date -u +%FT%TZ)"
exec 9>$RD/lock; flock 9
export TRAIN_CSV=$CSV LABEL_COL=class STACKS=1 RF_DEPTH=20
bash $RD/run_spaa_versions_plus_ew.sh $OUT gbt:fork_rand256 gbt:fork_ew256 rf:fork_rand256 rf:fork_ew256 rf:fork_dyn256
echo "RL_DONE $(date -u +%FT%TZ)"; sudo shutdown -h +20
