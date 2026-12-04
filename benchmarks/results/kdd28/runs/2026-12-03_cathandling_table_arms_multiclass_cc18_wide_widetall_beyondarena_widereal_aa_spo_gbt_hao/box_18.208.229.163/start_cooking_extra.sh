#!/bin/bash
# Phase 2 add-on (2026-12-04 02:10 UTC): start 5 cooking_time_full cells now instead of after delivery ends.
# Measured: cooking AA peak 29 GB / steady 14 GB, delivery and maps steady and flat. wide_tall_phase2.sh's threshold
# (peak 45 + 60 GB) would hold them ~12 h. Each start waits for MemAvailable >= 29 + 40 GB and for tree 1 of the
# previous one. A root DONE marker in each --out makes wide_tall_phase2.sh skip these arms (it checks $out/DONE).
O=~/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao; DR=/mnt/derived_tmp; ds=cooking_time_full
F="$HOME/results/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/data/build/{dataset}/folds"
cd ~/wt/cat-aa-cat; D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
for arm in spo_ordinal_aa_cat spo_meanlabel_oof spo_meanlabel spo_dropped aa_native; do
  out=$O/run_full/${ds}__$arm; mkdir -p $out; touch $out/DONE
  until [ "$(avail)" -ge 69 ]; do sleep 60; done
  echo "$(date -u +%FT%TZ) start $ds $arm (MemAvailable $(avail) GB, add-on)"
  python3 $D --out $out --bin_dir bazel-bin/examples --tables cathandling_wide_tall_reg \
    --cat_folds "cathandling_wide_tall_reg=$F" --derived_root $DR --profile kdd28_hao --git 5cd30470 \
    --machine "r8i.24xlarge ariel-ydf-big-disc" --cat_arms $arm --only $ds --cpus 4 --single_threads 4 \
    > $O/driver_full_${ds}__$arm.log 2>&1 &
  t0=$(date +%s)
  until grep -qs "Train tree 1/" $out/cathandling_wide_tall_reg/logs/${ds}__0__$arm.log; do
    [ $(( $(date +%s) - t0 )) -gt 1500 ] && break; kill -0 $! 2>/dev/null || break; sleep 20
  done
done
wait; echo ADDON_DONE
