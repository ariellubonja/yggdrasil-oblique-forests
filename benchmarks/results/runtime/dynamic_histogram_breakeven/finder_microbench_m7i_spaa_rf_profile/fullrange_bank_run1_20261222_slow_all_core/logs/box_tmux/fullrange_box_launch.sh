#!/bin/bash
# tmux payload: run the banks, then stop the box whatever happened (instanceInitiatedShutdownBehavior = stop)
cd ~/wt/finder_microbench_fullrange_bank
L=benchmarks/results/runtime/dynamic_histogram_breakeven/finder_microbench_m7i_spaa_rf_profile/logs/box_tmux/fullrange_run.log
sleep 20  # let the build settle
bash benchmarks/src/microbenchmarks/dynamic_threshold/run_fullrange_bank.sh run > "$L" 2>&1
echo "EXIT=$? $(date -u +%FT%TZ)" >> "$L"
sync
sudo shutdown -h now
