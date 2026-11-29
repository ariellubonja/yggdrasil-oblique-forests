#!/usr/bin/env bash
# Wait for each candidate's download (.done or FAIL in logs/dl_*.log), then run wide_tall_metadata.py on it.
# Usage (from ~/wide_tall): run_wide_tall_metadata.sh <name>...   Results: meta/<name>.json, log on stdout.
set -uo pipefail
for n in "$@"; do
  [ -f "meta/$n.json" ] && ! grep -q '"error"' "meta/$n.json" && { echo "SKIP $n"; continue; }
  until [ -f "raw/$n/.done" ] || grep -qh "^FAIL $n " logs/dl_*.log; do sleep 60; done
  [ -f "raw/$n/.done" ] || { echo "NODATA $n"; continue; }
  echo "META $n $(date -u +%FT%TZ)"
  venv/bin/python -u wide_tall_metadata.py raw meta "$n"
done
echo "ALLDONE $(date -u +%FT%TZ)"
