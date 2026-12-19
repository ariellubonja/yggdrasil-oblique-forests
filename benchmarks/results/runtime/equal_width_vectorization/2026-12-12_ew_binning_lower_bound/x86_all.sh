#!/usr/bin/env bash
# ariel-spaa-ew-2: whole EW lower-bound session in order, each phase gated on the one before. Log: ~/ew_lb/run.log.
set -uo pipefail
V=~/ew_lb; cd $V
{
echo "ALL_START $(date -u +%FT%TZ) $(uptime)"
if [ ! -f $V/micro.done ]; then
  bash x86_microbench.sh || { echo ALL_STOPPED_AT micro; exit 1; }
  touch $V/micro.done
fi
bash x86_build_variants_v2.sh > $V/build.log 2>&1; tail -4 $V/build.log
grep -q BUILD_ALL_DONE $V/build.log || { echo ALL_STOPPED_AT build; exit 1; }
bash x86_run_tests_v2.sh ident > $V/ident.log 2>&1; cat $V/ident.log
grep -q IDENT_OK $V/ident.log || { echo ALL_STOPPED_AT ident; exit 1; }
bash x86_run_tests_v2.sh chrono
bash x86_run_tests_v2.sh timing
echo "ALL_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a $V/run.log
