#!/bin/bash
# 1 h review (2026-12-04): W = 32 cells at nice +5, per thread, every 2 min until the run ends. Scheduling only, no model change.
R=~/results/2026-12-04_spo_w4_w8_w32_and_w1_aa_fill_beyondarena_wide_tall_7sets_seeds1to5_hao
until grep -q ALL_EXIT $R/logs/queue.log; do
  for p in $(pgrep -f -- '--num_workers 32 '); do for t in /proc/$p/task/*; do renice -n 5 -p ${t##*/} >/dev/null 2>&1; done; done
  echo "$(date -u +%FT%TZ) reniced $(pgrep -fc -- '--num_workers 32 ')" >> $R/logs/renice.log; sleep 120; done
