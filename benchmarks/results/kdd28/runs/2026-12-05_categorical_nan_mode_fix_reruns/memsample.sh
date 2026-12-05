#!/bin/bash
# once a minute: used RAM, largest train_oblique_forest RSS, number of cells (peak RSS was never recorded before)
while sleep 60; do
  rss=$(ps -eo rss=,args= | awk '/[b]azel-bin\/examples\/train_oblique_forest/{print $1}' | sort -n)
  echo "$(date -u +%FT%TZ) used_gb=$(free -g | awk '/Mem:/{print $3}') top_rss_gb=$(echo "$rss" | tail -1 | awk '{printf "%.1f", $1/1048576}') cells=$(echo "$rss" | grep -c .)"
done
