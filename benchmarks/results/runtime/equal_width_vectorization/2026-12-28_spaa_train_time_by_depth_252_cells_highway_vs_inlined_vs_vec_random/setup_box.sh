#!/usr/bin/env bash
# Vectorized Equal Width binary: today's ew_inlined worktree (0b540b48b + revert 5e42cd20) + Highway kernel patch, then a model identity gate.
set -uo pipefail
WT=~/wt/ew_inlined; OLD=~/spo_vs_gbt/bin_ew_inlined; BIN=~/spo_vs_gbt/bin_ew_vectorized; RD=~/ew_vec_rerun; GD=$1; GDEPTH=$2; PY=$3
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer
echo off | sudo tee /sys/devices/system/cpu/smt/control >/dev/null 2>&1
cd $WT && [ "$(git rev-parse HEAD)" = "$(cat $RD/commit.txt)" ] || { echo EW_SETUP_FAIL sha; exit 1; }
if [ ! -e yggdrasil_decision_forests/learner/decision_tree/histogram_ew_hwy.cc ]; then git apply $RD/vectorized_equal_width_highway.patch || { echo EW_SETUP_FAIL patch; exit 1; }; fi
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
export PATH=$HOME/.local/bin:/usr/local/bin:$PATH; mkdir -p $BIN
bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx \
  "--per_file_copt=.*training\\.cc@-DBIN_HWY,-DBIN_BLK=512,-DBIN_BLK_STRUCT" //examples:train_oblique_forest > $RD/build.log 2>&1 \
  || { tail -5 $RD/build.log; echo EW_SETUP_FAIL build; exit 1; }
cp -f bazel-bin/examples/train_oblique_forest $BIN/default
echo "$(cat $RD/commit.txt)+revert5e42cd20+ew_highway(BIN_HWY,BIN_BLK=512,BIN_BLK_STRUCT)" > $BIN/default.gitsha
SD=$WT/benchmarks/src/spaa27_experiments; REC=$WT/benchmarks/results/runtime/speedup_map_by_dataset
for b in 64 256; do for v in $OLD $BIN; do n=$(basename $v)_$b; rm -rf $RD/id/$n; mkdir -p $RD/id/$n
  c=$($PY $SD/run_equal_width.py --source $REC/speedup_map.csv --datasets $GD --depths=$GDEPTH --arms spo_rf_ew$b --out /dev/null --bin-dir $v --log-dir $RD/id --dry-run)
  eval "$c --model_out_dir $RD/id/$n" > $RD/id/$n.log 2>&1; echo "$n rc=$? hwy=$(grep -ao 'EW_HWY target=[A-Z0-9_]*' $RD/id/$n.log | head -1) $(grep -a -i 'training.*time\|time.*train' $RD/id/$n.log | head -1 | cut -c1-90)"; done
  a=$RD/id/bin_ew_inlined_$b; w=$RD/id/bin_ew_vectorized_$b; f=$(cd $a && find . -name 'nodes*' | sort); [ -n "$f" ] || { echo EW_SETUP_FAIL no_nodes; exit 1; }
  for x in $f; do cmp -s $a/$x $w/$x || { echo "EW_SETUP_FAIL identity $GD d$GDEPTH $b bins: $x differs"; exit 1; }; done; echo "identical $b bins: $(echo $f | wc -w) node files"
  grep -aq 'EW_HWY target=AVX3' $w.log || { echo "EW_SETUP_FAIL kernel not used at $b bins"; exit 1; }
done
rm -rf $RD/id/*/; echo EW_SETUP_OK $(date -u +%FT%TZ)
