#!/usr/bin/env bash
# perf_training_window_report.sh <cell dir>: flat self-time and spin-lock callers over the tree-training window only
# ("Start tree training" -> "Training done" in run.log). Needs perf.data recorded with --clockid monotonic and <cell>/clock_offset (realtime - monotonic).
set -euo pipefail
C=$1; L=$C/run.log
ts() { grep -m1 "$1" "$L" | awk -v y="$(date -u +%Y)" '{d=substr($1,2); printf "%s-%s-%s %s\n", y, substr(d,1,2), substr(d,3,2), $2}' | xargs -I{} date -u -d "{}" +%s.%N; }
OFF=$(cat "$C/clock_offset")
T0=$(echo "$(ts "Start tree training") - $OFF" | bc); T1=$(echo "$(ts "Training done") - $OFF" | bc)
echo "training window $T0 .. $T1 ($(echo "$T1 - $T0" | bc) s)" > "$C/perf_report.txt"
sudo perf report -i "$C/perf.data" --time "$T0,$T1" --no-children --sort sym --stdio -q --percent-limit 0.3 -g none \
  >> "$C/perf_report.txt" 2>/dev/null
sudo perf report -i "$C/perf.data" --time "$T0,$T1" --no-children --sort comm,dso --stdio -q --percent-limit 0.5 -g none \
  > "$C/perf_report_dso.txt" 2>/dev/null
sudo perf report -i "$C/perf.data" --time "$T0,$T1" --no-children -S native_queued_spin_lock_slowpath --stdio \
  -G --percent-limit 1 > "$C/perf_spinlock_callers.txt" 2>/dev/null || true
