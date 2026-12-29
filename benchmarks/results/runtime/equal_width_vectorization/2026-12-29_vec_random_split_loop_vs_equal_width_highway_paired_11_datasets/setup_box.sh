#!/usr/bin/env bash
# No build: checks yesterday's two binaries, then that the split loop trains the same Vec. Random trees as the stock loop.
set -uo pipefail
RD=~/ew_loop_test; NEW=~/spo_vs_gbt/bin_ew_vectorized; OLD=~/spo_vs_gbt/bin_ew_inlined; INPUT=$1
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer; echo off | sudo tee /sys/devices/system/cpu/smt/control >/dev/null 2>&1
grep -q ew_highway $NEW/default.gitsha && grep -q '+revert5e42cd20$' $OLD/default.gitsha || { echo SETUP_FAIL binaries; exit 1; }
for b in 64 256; do for v in $OLD $NEW; do m=$RD/id/$(basename $v)_$b; mkdir -p $m
  $v/default $INPUT --num_trees=240 --num_threads=48 --seed=1 --feature_split_type Oblique --numerical_split_type Random --histogram_num_bins $b --tree_depth=16 --min_examples=1 --compute_oob_performances=false --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5 --model_out_dir $m > $m.log 2>&1 || { echo SETUP_FAIL run $b; exit 1; }; done
  a=$RD/id/bin_ew_inlined_$b; w=$RD/id/bin_ew_vectorized_$b; f=$(cd $a && find . -name 'nodes*'); [ -n "$f" ] || { echo SETUP_FAIL nodes; exit 1; }
  for x in $f; do cmp -s $a/$x $w/$x || { echo "SETUP_FAIL identity $b bins"; exit 1; }; done; echo "Random identical $b bins"; done
rm -rf $RD/id/*/; echo "cpus $(nproc)"; echo SETUP_OK $(date -u +%FT%TZ)
