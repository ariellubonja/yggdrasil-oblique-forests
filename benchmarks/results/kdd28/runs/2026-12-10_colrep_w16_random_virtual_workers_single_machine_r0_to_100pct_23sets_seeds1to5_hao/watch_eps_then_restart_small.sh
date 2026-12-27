#!/bin/bash
# +20 min review: once <= 8 epsilon cells remain, restart the small lane so its group runs at --cpus 72 (in-flight cells rerun).
R=~/results/2026-12-10_colrep_w16_random_virtual_workers_single_machine_r0_to_100pct_23sets_seeds1to5_hao
q() { echo "$* $(date -u +%FT%TZ)" >> $R/logs/queue.log; }
while [ "$(pgrep -fc 'train_oblique_forest.*/epsilon/')" -gt 8 ]; do sleep 20; done
grep -q "PIPELINE_EXIT small" $R/logs/queue.log && { q "WATCH small lane already done, no restart"; exit 0; }
P=$(pgrep -f "run.sh small" | head -1); G=$(ps -o pgid= -p "$P" | tr -d " ")
[ -n "$G" ] && [ "$G" != "$(ps -o pgid= -p "$(pgrep -f 'run.sh eps' | head -1)" | tr -d ' ')" ] || { q "WATCH abort: pgid $G"; exit 1; }
q "WATCH killing small lane pgid $G"; kill -TERM -"$G"; sleep 10; kill -KILL -"$G" 2>/dev/null; sleep 2
[ "$(pgrep -fc 'run_kdd28_ydf_ec2.py --out .*/(wr|spaa|cc18|phil|reg|ba_cls|ba_reg)/')" -eq 0 ] || { q "WATCH abort: small drivers alive"; exit 1; }
tmux kill-session -t vwsmall 2>/dev/null; q "WATCH restarting small lane"
tmux new-session -d -s vwsmall "bash $R/run.sh small"
