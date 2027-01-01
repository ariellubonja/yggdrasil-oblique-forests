#!/usr/bin/env bash
# Build lookup_microbench at HEAD (icx, flags of the paper binaries) and run four streams side by side:
# HIGGS and SUSY, SPO-RF (2 trees) and SPO-GBT (trees 0, 5, 20). Usage: run_lookup_microbench.sh <out dir> [data dir]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=${1:?out dir}; DATA=${2:-benchmarks/data}
case "$OUT" in /tmp/*) echo "OUT must not be under /tmp" >&2; exit 2;; esac
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
fail() { echo "LKM_FAIL $*" | tee -a "$OUT/progress.log"; exit 1; }
H=$DATA/HIGGS_train_10500k.csv; S=$DATA/SUSY_train_4500k.csv
[ -s "$H" ] && [ -s "$S" ] || fail "missing $H or $S"
sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1
echo off | sudo tee /sys/devices/system/cpu/smt/control >/dev/null 2>&1
sudo sysctl -q kernel.perf_event_paranoid=1  # user-space counters. Resets at reboot (Ubuntu default 4)
[ "$(cat /sys/devices/system/cpu/smt/active)" = 0 ] || fail smt_on
[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)" = 0 ] || fail turbo_off
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u; export PATH=$HOME/.local/bin:/usr/local/bin:$PATH
T=//benchmarks/src/microbenchmarks/bin_lookup:lookup_microbench
bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx $T > "$OUT/build.log" 2>&1 || fail build
cp -f bazel-bin/benchmarks/src/microbenchmarks/bin_lookup/lookup_microbench "$OUT/lookup_microbench"; chmod u+w "$OUT/lookup_microbench"
{ echo "date_utc: $(date -u +%FT%TZ)"; echo "git_sha: $(git rev-parse HEAD) dirty: $(git status --porcelain -- benchmarks/src/microbenchmarks/bin_lookup | wc -l)"
  echo "build: bazel -c opt -O3 -march=native icx"; echo "compiler: $(icpx --version | head -1)"
  echo "machine: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) nproc=$(nproc) host=$(hostname)"
  echo "smt_active: $(cat /sys/devices/system/cpu/smt/active) no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
  echo "apt_timers: $(systemctl is-enabled apt-daily.timer apt-daily-upgrade.timer | tr '\n' ' ')"
  echo "data: $(stat -c '%n %s bytes' "$H" "$S" | tr '\n' ' ')"; md5sum "$OUT/lookup_microbench"; } > "$OUT/provenance.txt"
# The compare of std::upper_bound must be a jump (ja in the training binary), not a conditional move.
objdump -d --no-show-raw-insn "$OUT/lookup_microbench" | awk '/Binner.*UpperBound/ && /^[0-9a-f]+ </ {p=1} p {print} p && /ret/ {exit}' > "$OUT/UpperBound.disasm.txt"
grep -A1 -E 'ucomiss' "$OUT/UpperBound.disasm.txt" | grep -qE '[[:space:]]j(a|be|b|ae)[[:space:]]' || echo "std::upper_bound is NOT a compare branch here" | tee "$OUT/WARNING.txt"
echo "LKM_BUILT $(date -u +%FT%TZ)" | tee -a "$OUT/progress.log"
one() { "$OUT/lookup_microbench" --csv "$2" --rows "$3" --mode "$4" "${@:5}" --out "$OUT/$1_$4" > "$OUT/$1_$4.txt" 2> "$OUT/$1_$4.log"; echo "$1 $4 rc=$?" >> "$OUT/progress.log"; }
one HIGGS "$H" 10500000 rf --trees 2 &
one SUSY "$S" 4500000 rf --trees 2 &
one HIGGS "$H" 10500000 gbt --trees 21 --measure_trees 0,5,20 --cb_proj 6 --threads 10 &
one SUSY "$S" 4500000 gbt --trees 21 --measure_trees 0,5,20 --cb_proj 6 --threads 10 &
wait
[ "$(grep -c 'rc=0' "$OUT/progress.log")" = 4 ] || fail "a stream failed: $(grep rc= "$OUT/progress.log" | tr '\n' ' ')"
for l in "$OUT"/*_rf.log "$OUT"/*_gbt.log; do grep -q 'EW_HWY target=AVX3' "$l" || fail "Equal Width kernel is not AVX3 in $l"; done
echo "LKM_DONE $(date -u +%FT%TZ)" | tee -a "$OUT/progress.log"
