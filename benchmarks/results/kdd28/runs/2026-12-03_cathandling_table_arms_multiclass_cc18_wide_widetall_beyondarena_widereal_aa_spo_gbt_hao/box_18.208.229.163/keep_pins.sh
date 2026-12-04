#!/bin/bash
# Keep cores 0-7 (+ SMT siblings 48-55) for the pinned maps cells 2522 and 4066: any other trainer is moved to
# 8-47,56-95 (affinity only, thread count unchanged). Runs until neither pinned cell is alive. Started 2026-12-04 09:40 UTC.
while kill -0 2522 2>/dev/null || kill -0 4066 2>/dev/null; do
  for p in $(pgrep -f "[t]rain_oblique_forest"); do
    [ $p = 2522 ] || [ $p = 4066 ] && continue
    taskset -cp $p 2>/dev/null | grep -q ": 0-95$" && taskset -a -cp 8-47,56-95 $p >/dev/null && echo "$(date -u +%TZ) moved $p"
  done
  sleep 30
done
echo "pinned cells gone, keep_pins done"
