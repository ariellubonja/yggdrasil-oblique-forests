#!/bin/bash
# Wide-tall phase 2 on ariel-ydf-big-disc after the resize to r8i.24xlarge (96 vCPU, 768 GiB), 2026-12-03/04.
# The 3 _full sets x 8 arms (aa_ordinal, spo_ordinal reused from runs/2026-11-23_wide_tall_candidates_spo_vs_aa_hao).
# One driver per cell, started in order maps -> delivery -> cooking. Each start waits until MemAvailable covers the
# cell's measured load peak + 60 GB (probes 2026-12-03: maps AA/SPO peak 164 GiB, steady 80/40 GB; delivery AA peak
# 47 GiB, steady 23 GB; cooking estimated), then until that cell has trained tree 1 (load peak over).
set -u
O=~/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao; DR=/mnt/derived_tmp
F="$HOME/results/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/data/build/{dataset}/folds"
ARMS="aa_dropped aa_meanlabel aa_meanlabel_oof aa_native spo_dropped spo_meanlabel spo_meanlabel_oof spo_ordinal_aa_cat"
cd ~/wt/cat-aa-cat; D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
mountpoint -q $DR || { echo "STOP: $DR not mounted"; exit 1; }
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
for spec in maps_routing_full:175 delivery_eta_full:55 cooking_time_full:45; do
  ds=${spec%%:*}; peak=${spec#*:}
  for arm in $ARMS; do
    out=$O/run_full/${ds}__$arm
    [ -f $out/DONE ] && continue
    until [ "$(avail)" -ge $((peak + 60)) ]; do sleep 60; done
    echo "$(date -u +%FT%TZ) start $ds $arm (MemAvailable $(avail) GB)"
    python3 $D --out $out --bin_dir bazel-bin/examples --tables cathandling_wide_tall_reg \
      --cat_folds "cathandling_wide_tall_reg=$F" --derived_root $DR --profile kdd28_hao --git 5cd30470 \
      --machine "r8i.24xlarge ariel-ydf-big-disc" --cat_arms $arm --only $ds --cpus 4 --single_threads 4 \
      > $O/driver_full_${ds}__$arm.log 2>&1 &
    t0=$(date +%s)  # wait for this cell's load peak to pass (tree 1 logged) or 20 min
    until ls $out/cathandling_wide_tall_reg/logs/${ds}__0__$arm.log >/dev/null 2>&1 && \
          grep -q "Train tree 1/" $out/cathandling_wide_tall_reg/logs/${ds}__0__$arm.log; do
      [ $(( $(date +%s) - t0 )) -gt 1200 ] && break; kill -0 $! 2>/dev/null || break; sleep 20
    done
  done
done
wait; echo PHASE2_DONE
