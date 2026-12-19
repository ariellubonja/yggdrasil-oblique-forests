#!/usr/bin/env bash
# ariel-spaa-ew-2: second phase (16-lane MinMax), each step gated on the one before. Log: ~/ew_lb/run_mm.log.
set -uo pipefail
V=~/ew_lb; cd $V
{
echo "MM_START $(date -u +%FT%TZ) $(uptime)"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
icpx -O3 -march=native -std=c++17 -static-intel minmax_selftest.cc -o $V/micro/minmax_selftest 2>&1 | head -20
$V/micro/minmax_selftest | tee $V/micro/minmax_selftest.txt
grep -q "mismatches=0$" $V/micro/minmax_selftest.txt || { echo MM_STOPPED_AT selftest; exit 1; }
bash x86_build_variants_v3_minmax.sh > $V/build_mm.log 2>&1; tail -4 $V/build_mm.log
grep -q BUILD_ALL_DONE $V/build_mm.log || { echo MM_STOPPED_AT build; exit 1; }
bash x86_run_tests_v3_minmax.sh ident > $V/ident_mm.log 2>&1; cat $V/ident_mm.log
grep -q IDENT_OK $V/ident_mm.log || { echo MM_STOPPED_AT ident; exit 1; }
bash x86_run_tests_v3_minmax.sh chrono
bash x86_run_tests_v3_minmax.sh timing
echo "MM_ALL_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a $V/run_mm.log
