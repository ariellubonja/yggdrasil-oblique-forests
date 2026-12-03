#!/bin/bash
# Efficiency review 2026-12-02: when one of ydf-4's two groups (trunk 1-5, mix 1 2) exits, restart the other at 480 slots
# so the tail does not leave half the box idle. Resumable: done rows, priors and placement manifests are skipped. Run as root.
R=/home/ubuntu/results/2026-12-02_colrep_w16_placement_prior_model_gain_and_column_correlation_r0_to_50pct_trunk43_seeds1to5_hao
Q=$R/logs/queue_placement.log
until grep -q '^GROUP_EXIT \(mix\|trunk\)' $Q; do sleep 60; done
if grep -q '^GROUP_EXIT mix' $Q; then g=trunk; U=place-trunk; A="1 2 3 4 5"; else g=mix; U=place-mix12; A="1 2"; fi
grep -q "^GROUP_EXIT $g" $Q && { echo "both done"; exit 0; }
S=""; for s in $A; do grep -q "^EXIT colrep_placement $g seed$s rc=0" $Q || S="$S $s"; done; S=${S# }
systemctl stop $U; sleep 5
echo "REBALANCE $g restart seeds $S at 480 slots $(date -u +%FT%TZ)" >> $Q
systemd-run --unit ${U}-480 -p User=ubuntu -p OOMPolicy=continue --setenv HOME=/home/ubuntu \
  /usr/bin/bash $R/run_placement.sh $g "$S" 480 7
