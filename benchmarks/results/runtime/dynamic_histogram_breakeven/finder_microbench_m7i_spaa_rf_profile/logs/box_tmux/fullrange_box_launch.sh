#!/bin/bash
# tmux payload: speed gate, banks only if it passes, then stop the box whatever happened (shutdown behavior = stop)
cd ~/wt/finder_microbench_fullrange_bank
L=benchmarks/results/runtime/dynamic_histogram_breakeven/finder_microbench_m7i_spaa_rf_profile/logs/box_tmux/fullrange_run.log
B=benchmarks/src/microbenchmarks/dynamic_threshold/run_fullrange_bank.sh
{ bash $B gate && bash $B run; } >> "$L" 2>&1
echo "EXIT=$? $(date -u +%FT%TZ)" >> "$L"
sync
sudo shutdown -h now
