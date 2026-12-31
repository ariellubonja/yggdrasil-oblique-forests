#!/usr/bin/env bash
# No build: uses the binary of today's GBT Equal Width run. Gate: split-loop GBT Vec. Random trains the same trees as the stock loop.
set -uo pipefail
RD=~/rand_gbt; OLD=~/spo_vs_gbt/bin_ew_inlined; NEW=~/spo_vs_gbt/bin_gbt_ew_vectorized; GATE=$1
fail() { echo "SETUP_FAIL $*"; exit 1; }
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer; echo off | sudo tee /sys/devices/system/cpu/smt/control >/dev/null 2>&1
grep -q 'regression_split_loop_and_ew$' $NEW/default.gitsha && grep -q '+revert5e42cd20$' $OLD/default.gitsha || fail binaries
for b in 64 256; do for v in $OLD $NEW; do m=$RD/id/$(basename $v)_$b; mkdir -p $m
  $v/default $GATE --num_trees=60 --num_threads=48 --seed=1 --feature_split_type Oblique --numerical_split_type Random --histogram_num_bins $b --ensemble_method Boosting --num_projections_exponent 1 --max_num_projections 2147483647 --projection_density_factor 1.5 --tree_depth=6 --min_examples=5 --compute_oob_performances=false --model_out_dir $m > $m.log 2>&1 || fail "gate run $b"
  echo "$(basename $v) $b $(grep -a 'Training block took' $m.log | grep -o 'took: *[0-9.]*')"; done
  a=$RD/id/bin_ew_inlined_$b; w=$RD/id/bin_gbt_ew_vectorized_$b; f=$(cd $a && find . -name 'nodes*'); [ -n "$f" ] || fail nodes
  for x in $f; do cmp -s $a/$x $w/$x || fail "identity $b bins"; done; echo "identical $b bins"; done
rm -rf $RD/id/*/; echo "cpus $(nproc) smt $(cat /sys/devices/system/cpu/smt/active)"; echo SETUP_OK $(date -u +%FT%TZ)
