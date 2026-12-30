#!/usr/bin/env bash
# GBT vectorized Equal Width binary: 0b540b48b + revert 5e42cd20 + RF Highway patch + regression patch, then a GBT model identity gate.
set -uo pipefail
RD=~/ew_gbt; WT=~/wt/ew_inlined; OLD=~/spo_vs_gbt/bin_ew_inlined; NEW=~/spo_vs_gbt/bin_gbt_ew_vectorized; GATE=$1
fail() { echo "SETUP_FAIL $*"; exit 1; }
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer; echo off | sudo tee /sys/devices/system/cpu/smt/control >/dev/null 2>&1
cd $WT && [ "$(git rev-parse HEAD)" = "$(cat $RD/commit.txt)" ] || fail sha
D=yggdrasil_decision_forests/learner/decision_tree; git checkout -q -- . && rm -f $D/histogram_ew_hwy.cc $D/histogram_ew_hwy.h
for p in revert_5e42cd20 vectorized_equal_width_highway regression_split_loop_and_equal_width; do git apply $RD/$p.patch || fail "patch $p"; done
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u; export PATH=$HOME/.local/bin:/usr/local/bin:$PATH; mkdir -p $NEW
bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx "--per_file_copt=.*training\\.cc@-DBIN_HWY,-DBIN_BLK=512,-DBIN_BLK_STRUCT" //examples:train_oblique_forest > $RD/build.log 2>&1 || { tail -5 $RD/build.log; fail build; }
cp -f bazel-bin/examples/train_oblique_forest $NEW/default; echo "$(cat $RD/commit.txt)+revert5e42cd20+ew_highway+regression_split_loop_and_ew" > $NEW/default.gitsha
for b in 64 256; do for v in $OLD $NEW; do m=$RD/id/$(basename $v)_$b; mkdir -p $m
  $v/default $GATE --num_trees=60 --num_threads=48 --seed=1 --feature_split_type Oblique --numerical_split_type 'Equal Width' --histogram_num_bins $b --ensemble_method Boosting --num_projections_exponent 1 --max_num_projections 2147483647 --projection_density_factor 1.5 --tree_depth=6 --min_examples=5 --compute_oob_performances=false --model_out_dir $m > $m.log 2>&1 || fail "gate run $b"
  echo "$(basename $v) $b $(grep -a 'Training block took' $m.log | grep -o 'took: *[0-9.]*') $(grep -ao 'EW_HWY_REG target=[A-Z0-9_]*' $m.log | head -1)"; done
  a=$RD/id/bin_ew_inlined_$b; w=$RD/id/bin_gbt_ew_vectorized_$b; f=$(cd $a && find . -name 'nodes*'); [ -n "$f" ] || fail nodes
  for x in $f; do cmp -s $a/$x $w/$x || fail "identity $b bins"; done; echo "identical $b bins"
  grep -aq 'EW_HWY_REG target=AVX3' $w.log || fail "kernel not used $b"; done
rm -rf $RD/id/*/; rm -f ~/spo_vs_gbt/HOLD_GBT; echo "cpus $(nproc) smt $(cat /sys/devices/system/cpu/smt/active) mem $(free -g | awk '/Mem/{print $2}')G"; echo SETUP_OK $(date -u +%FT%TZ)
