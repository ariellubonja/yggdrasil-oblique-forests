#!/usr/bin/env bash
# Finder microbenchmark: Exact, Vec. Random, Equal Width from ONE binary (commit.txt + EW Highway + split loop patches).
# Plus Scalar Random and the time inside the bin lookup (finder_hooks.patch).
# Usage: run_box.sh <dataset keys...>   Inputs in ~/ew_lookup, output in ~/ew_lookup/out. Stops the box 20 min after the end.
set -uo pipefail
RD=~/ew_lookup; WT=~/wt/ew_micro; OUT=$RD/out; REPO=~/yggdrasil-oblique-forests; DATA=$REPO/benchmarks/data
fail() { echo "EWM_FAIL $*"; sudo shutdown -h +20; exit 1; }
spec() { case "$1" in
  HIGGS) echo "HIGGS_with_header.csv|class|8035498257";; SUSY) echo "SUSY_with_header.csv|class|2390277737";;
  Epsilon) echo "epsilon_normalized_train.csv|label|15699544601";;
  YouTube8M) echo "youtube8m/youtube8m_video_train.csv|class|56293879593";; *) echo "||";; esac; }
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1
echo off | sudo tee /sys/devices/system/cpu/smt/control >/dev/null 2>&1
[ "$(cat /sys/devices/system/cpu/smt/active)" = 0 ] || fail smt_on
[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)" = 0 ] || fail turbo_off
for k in "$@"; do IFS='|' read -r f _ bytes <<< "$(spec "$k")"
  [ -n "$f" ] && [ "$(stat -c %s "$DATA/$f" 2>/dev/null)" = "$bytes" ] || fail "data $k"; done
mkdir -p $OUT/bin $OUT/logs
cd $REPO && git fetch -q origin && git worktree prune
[ -d $WT ] || git worktree add -q --detach $WT "$(cat $RD/commit.txt)" || fail worktree
cd $WT && [ "$(git rev-parse HEAD)" = "$(cat $RD/commit.txt)" ] || fail sha
D=yggdrasil_decision_forests/learner/decision_tree; git checkout -q -- . && rm -f $D/histogram_ew_hwy.cc $D/histogram_ew_hwy.h
for p in vectorized_equal_width_highway regression_split_loop_and_equal_width finder_hooks; do git apply $RD/$p.patch || fail "patch $p"; done
cp $RD/finder_microbench.cc benchmarks/src/microbenchmarks/dynamic_threshold/finder_microbench.cc
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u; export PATH=$HOME/.local/bin:/usr/local/bin:$PATH
T=//benchmarks/src/microbenchmarks/dynamic_threshold:finder_microbench
bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx \
  "--per_file_copt=.*training\\.cc@-DBIN_HWY,-DBIN_BLK=512,-DBIN_BLK_STRUCT" \
  "--per_file_copt=.*(training|finder_microbench)\\.cc@-DFINDER_HOOKS" $T > $RD/build.log 2>&1 || { tail -5 $RD/build.log; fail build; }
cp -f bazel-bin/benchmarks/src/microbenchmarks/dynamic_threshold/finder_microbench $OUT/bin/finder_microbench; chmod u+w $OUT/bin/finder_microbench
{ echo "date_utc: $(date -u +%FT%TZ)"; echo "commit: $(cat $RD/commit.txt) + vectorized_equal_width_highway.patch + regression_split_loop_and_equal_width.patch + finder_hooks.patch + finder_microbench.cc (scalar and lookup arms)"
  echo "copts: -c opt -O3 -march=native icx, training.cc: -DBIN_HWY -DBIN_BLK=512 -DBIN_BLK_STRUCT"; git status --short
  echo "machine: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) nproc=$(nproc) host=$(hostname)"; echo "compiler: $(icpx --version | head -1)"
  echo "smt_active: $(cat /sys/devices/system/cpu/smt/active) no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
  echo "apt_timers: $(systemctl is-enabled apt-daily.timer apt-daily-upgrade.timer | tr '\n' ' ')"; md5sum $OUT/bin/finder_microbench
  echo "datasets: $*"; } > $OUT/provenance_$(hostname).txt
echo "EWM_BUILT $(date -u +%FT%TZ)"
for k in "$@"; do IFS='|' read -r f label _ <<< "$(spec "$k")"; d=$OUT/$k; mkdir -p $d
  $OUT/bin/finder_microbench --dataset=csv --train_csv="$DATA/$f" --label_col="$label" --nodes=tree --level=EvaluateProjection \
    --arms=exact,scalar64,hist64,ew64,scalar256,hist256,ew256,scalar64_lookup,hist64_lookup,ew64_lookup,scalar256_lookup,hist256_lookup,ew256_lookup --threads=1 --ap=real --out_dir=$d --tune > $OUT/logs/$k.log 2>&1 || { tail -5 $OUT/logs/$k.log; fail "run $k"; }
  grep -aq 'EW_HWY target=AVX3' $OUT/logs/$k.log || fail "ew kernel not AVX3 on $k"
  grep -aq 'binner_hist64=avx2_64' $d/*.binary_meta && grep -aq 'binner_hist256=avx512_256' $d/*.binary_meta || fail "random binner $k"
  gzip -f $d/finder_microbench_nodes_*.csv; echo "EWM_CELL_DONE $k $(date -u +%FT%TZ)"; done
echo "EWM_DONE $(date -u +%FT%TZ)"; sudo shutdown -h +20
