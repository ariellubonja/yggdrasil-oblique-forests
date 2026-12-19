#!/usr/bin/env bash
# ariel-spaa-ew-2 (m7i.metal-24xl, 48 cores, SMT off, turbo on): EW kernel microbenchmark, exactness check, port counters.
# icpx -O3 -march=native (the flags of the training binary). Outputs ~/ew_lb/micro, mirrored to
# ariel_notes/results/2026-12-12_ew_binning_lower_bound/x86/micro.
set -uo pipefail
V=~/ew_lb; M=$V/micro; mkdir -p $M; cd $V
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
icpx --version | head -1 > $M/compiler.txt; lscpu > $M/lscpu.txt
CXX="icpx -O3 -march=native -std=c++17 -pthread -static-intel"
$CXX ew_kernel_microbench.cc -o $M/ew_kernel_microbench 2> $M/build.log || { echo MICRO_BUILD_FAILED; cat $M/build.log; exit 1; }
$M/ew_kernel_microbench --check > $M/exactness.txt; echo "exactness rc=$? $(tail -1 $M/exactness.txt)"
: > $M/blk_selftest.txt
for defs in "-DBIN_BLK=512" "-DBIN_BLK=0 -DBIN_BLK_NULL" "-DBIN_BLK=512 -DBIN_BLK_TABLES=4 -DBIN_DUP_LOOKUP=2 -DBIN_DUP_UPDATE=1" "-DBIN_BLK=512 -DBIN_BLK_NOCORR"; do
  echo "== $defs" >> $M/blk_selftest.txt
  $CXX $defs blk_selftest.cc -o $M/blk_selftest >> $M/blk_selftest.txt 2>&1 && $M/blk_selftest >> $M/blk_selftest.txt 2>&1
done
cat $M/blk_selftest.txt
# The first three flag sets are exact and must match the scalar reference. NOCORR is inexact by design.
[ "$(grep -c 'mismatching_counters=0$' $M/blk_selftest.txt)" -ge 3 ] || { echo SELFTEST_FAILED; exit 1; }
sudo $M/ew_kernel_microbench --threads 1 > $M/micro_t1.csv; echo "micro_t1 rows=$(wc -l < $M/micro_t1.csv)"
sudo $M/ew_kernel_microbench --threads 48 > $M/micro_t48.csv; echo "micro_t48 rows=$(wc -l < $M/micro_t48.csv)"
# Port counters, one kernel per process, 1 thread, L1-resident (n = 4096), same-bin rate 0.40.
EVN=cycles:u,instructions:u,uops_issued.any:u,uops_dispatched.port_0:u,uops_dispatched.port_1:u,uops_dispatched.port_5_11:u,uops_dispatched.port_2_3_10:u,uops_dispatched.port_4_9:u,uops_dispatched.port_7_8:u,uops_dispatched.port_6:u
EVR=cycles:u,instructions:u,cpu/event=0xae,umask=0x01,name=uops_issued_any/u,cpu/event=0xb2,umask=0x01,name=port_0/u,cpu/event=0xb2,umask=0x02,name=port_1/u,cpu/event=0xb2,umask=0x20,name=port_5_11/u,cpu/event=0xb2,umask=0x04,name=port_2_3_10/u,cpu/event=0xb2,umask=0x10,name=port_4_9/u,cpu/event=0xb2,umask=0x80,name=port_7_8/u,cpu/event=0xb2,umask=0x40,name=port_6/u
for k in L_null_simd L_simd_gather3 L_simd_gather2 L_simd_perm L_simd_perm_slot L_simd_v3 L_v2_scalar L_v3_scalar U_lean U_slot1 U_slot4 \
         F_fused_v2_lean F_2p_gather3_lean F_blk_perm_t1 F_blk_perm_t4 F_blk_v3_t1 F_blk_null_t1 F_blk_null_t4; do
  sudo perf stat -e $EVN -o $M/ports_$k.txt $M/ew_kernel_microbench --only $k --sizes 4096 --sticky 0.37 --seconds 1.2 > $M/ports_$k.out 2>&1 ||
    sudo perf stat -e $EVR -o $M/ports_$k.txt $M/ew_kernel_microbench --only $k --sizes 4096 --sticky 0.37 --seconds 1.2 > $M/ports_$k.out 2>&1
  echo "ports $k $(cat $M/ports_$k.out | tail -1)"
done
sudo chown -R ubuntu:ubuntu $M
echo MICRO_DONE $(date -u +%FT%TZ)
