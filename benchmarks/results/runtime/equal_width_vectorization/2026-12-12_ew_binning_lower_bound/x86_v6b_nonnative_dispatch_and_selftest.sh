#!/usr/bin/env bash
# ariel-spaa-ew-5, second job: (1) self-test in 4 float-mode combinations (which side changes under icx fast fp),
# (2) a build that really is not -march=native (.bazelrc adds it on Linux: override with --copt=-march=<baseline>),
# to check Highway's run-time dispatch picks AVX-512. Log ~/ew_lb/run_v6b.log.
set -uo pipefail
V=~/ew_lb; cd $V
{
echo "V6B_START $(date -u +%FT%TZ) $(uptime)"
cd ~/yggdrasil-oblique-forests
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
OUT=$V/bin; L=$V/logs; M=$V/micro; mkdir -p $OUT $L $M
T=//examples:train_oblique_forest
DD=yggdrasil_decision_forests/learner/decision_tree
TR=$DD/training.cc; BD=$DD/BUILD
restore_src() { git checkout -- $TR $BD; rm -f $DD/histogram_ew_hwy.h $DD/histogram_ew_hwy.cc; }
git diff --quiet -- $TR $BD || { echo "source already modified"; exit 1; }
git apply $V/bin_loop_variants_v5_upstream_math_measurement_only.patch || { echo PATCH_FAILED; exit 1; }
python3 $V/make_v6_highway_patch.py $TR $BD || { restore_src; echo V6_EDIT_FAILED; exit 1; }
cp $V/histogram_ew_hwy.h $V/histogram_ew_hwy.cc $DD/
if [ -z "${SKIP_SELFTEST:-}" ]; then
# ---- (1) self-test: scalar reference and Highway kernel compiled in default (icx fast) or strict float mode ----
HW=$(dirname $(dirname $(find $(bazel info output_base 2>/dev/null)/external -maxdepth 3 -path '*hwy/highway.h' | head -1)))
ST="-ffp-model=precise -ffp-contract=off"; CF="-std=c++17 -O3 -march=native -I$HW -I."
icpx $CF -c $HW/hwy/targets.cc -o $M/targets.o; icpx $CF -c $HW/hwy/abort.cc -o $M/abort.o
icpx $CF -c $V/histogram_ew_hwy_selftest.cc -o $M/ref_default.o; icpx $CF $ST -c $V/histogram_ew_hwy_selftest.cc -o $M/ref_strict.o
icpx $CF -c $DD/histogram_ew_hwy.cc -o $M/kern_default.o; icpx $CF $ST -c $DD/histogram_ew_hwy.cc -o $M/kern_strict.o
for r in default strict; do for k in default strict; do
  icpx $M/ref_$r.o $M/kern_$k.o $M/targets.o $M/abort.o -o $M/hwy_selftest_ref_${r}_kern_$k && $M/hwy_selftest_ref_${r}_kern_$k > $M/hwy_selftest_ref_${r}_kern_$k.txt 2>&1
  echo "SELFTEST ref=$r kernel=$k rc=$? $(tail -2 $M/hwy_selftest_ref_${r}_kern_$k.txt | tr '\n' ' ')"; done; done
for k in default strict; do objdump -d --no-show-raw-insn $M/kern_$k.o > $M/kern_$k.asm
  echo "SELFTEST_ASM kernel=$k vdivps=$(grep -c vdivps $M/kern_$k.asm) vmulps=$(grep -c vmulps $M/kern_$k.asm) fma=$(grep -cE 'vfm|vfnm' $M/kern_$k.asm) vrcp=$(grep -c vrcp $M/kern_$k.asm)"; done
for r in default strict; do objdump -d --no-show-raw-insn $M/ref_$r.o > $M/ref_$r.asm
  echo "SELFTEST_ASM ref=$r vdivss=$(grep -c vdivss $M/ref_$r.asm) vdivps=$(grep -c vdivps $M/ref_$r.asm) vmulss=$(grep -c vmulss $M/ref_$r.asm) fma=$(grep -cE 'vfm|vfnm' $M/ref_$r.asm)"; done
fi
# ---- (2) builds below the machine's ISA: try plain x86-64 (SSE2), else x86-64-v3 (AVX2) ----
H=-DBIN_HWY,-DBIN_BLK=512,-DBIN_BLK_STRUCT  # no BIN_FORCE_INLINE: it cannot inline the AVX kernels below their ISA
BASE=""
for march in x86-64 x86-64-v3; do
  echo "=== $(date -u +%FT%TZ) build nx_hwy512s -march=$march"
  bazel build -c opt --cxxopt=-O3 --copt=-march=$march --repo_env=CC=icx --repo_env=CXX=icpx "--per_file_copt=.*training\\.cc@$H" $T > $L/build_nx_hwy512s_$march.log 2>&1; rc=$?; echo "    rc=$rc"
  if [ $rc -eq 0 ]; then BASE=$march; cp -f bazel-bin/examples/train_oblique_forest $OUT/nx_hwy512s && chmod u+w $OUT/nx_hwy512s; break; else grep -E "error" $L/build_nx_hwy512s_$march.log | head -8; fi
done
if [ -n "$BASE" ]; then
  echo "=== $(date -u +%FT%TZ) build nx_default -march=$BASE"
  bazel build -c opt --cxxopt=-O3 --copt=-march=$BASE --repo_env=CC=icx --repo_env=CXX=icpx "--per_file_copt=.*training\\.cc@-DBIN_NO_VARIANT" $T > $L/build_nx_default.log 2>&1; rc=$?; echo "    rc=$rc"
  [ $rc -eq 0 ] && cp -f bazel-bin/examples/train_oblique_forest $OUT/nx_default && chmod u+w $OUT/nx_default
fi
restore_src && echo "source restored"; git status --short
cd $V
echo "BASELINE=$BASE"
[ -x $OUT/nx_hwy512s ] && [ -x $OUT/nx_default ] || { echo V6B_STOPPED_AT build; exit 1; }
echo "KERNELS $(nm $OUT/nx_hwy512s | grep EqualWidthBinIndex | grep -oE 'N_[A-Z0-9_]+[0-9]' | sed 's/[0-9]*$//' | sort -u | tr '\n' ' ')"
grep -c -E "avx512|zmm" <(objdump -d --no-show-raw-insn $OUT/nx_default | head -200000) | sed 's/^/NX_DEFAULT zmm lines in first 200k: /'
source <(sed -n '/^V=/,/^PSTAT=/p' x86_run_tests_v3_minmax.sh)
binpath() { case $1 in default) echo $REC;; fine_ep_*|ew_v*|scalar) echo $OB/$1;; nx_*|nn_*|hwy*|up*|blk*|f_blk*) echo $NB/$1;; *) echo $PB/$1;; esac; }
: > $V/model_nodes_md5_v6b.txt
for cell in "trunk32 8" "GMSC 10" "trunk512 10"; do set -- $cell
  for arm in nx_default:EW nx_hwy512s:EW; do n=$1_d$2_${arm/:/_}; rm -rf $V/ident/m_$n
    EXTRA="--model_out_dir $V/ident/m_$n" run $arm $1 $2 64 48 48 $V/ident/$n.log > /dev/null
    echo "$(find $V/ident/m_$n -type f -name 'nodes*' | sort | xargs cat | md5sum | cut -d' ' -f1)  $n  $(grep -m1 -o 'EW_HWY target=[A-Z0-9_]*' $V/ident/$n.log)"; rm -rf $V/ident/m_$n
  done | tee -a $V/model_nodes_md5_v6b.txt
  a=$(grep " $1_d$2_nx_default_EW " $V/model_nodes_md5_v6b.txt | cut -d' ' -f1); b=$(grep " $1_d$2_nx_hwy512s_EW " $V/model_nodes_md5_v6b.txt | cut -d' ' -f1)
  [ -n "$a" ] && [ "$a" = "$b" ] && echo "IDENT same $1 d$2 nx_hwy512s vs nx_default" || echo "IDENT DIFF $1 d$2 nx_hwy512s vs nx_default"; done
C=$V/v6b_timing.csv; [ -f $C ] || echo "dataset,max_depth,bins,arm,rep,train_s" > $C
mkdir -p $V/v6b_timing_logs
for rep in 1 2 3; do for arm in default:R default:EW hwy512s:EW nx_default:R nx_default:EW nx_hwy512s:EW; do
  s=$(run $arm trunk512 10 64 240 48 $V/v6b_timing_logs/trunk512_d10_${arm/:/_}_r$rep.log)
  echo "trunk512,10,64,$arm,$rep,$s" | tee -a $C; done; done
echo "V6B_ALL_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a $V/run_v6b.log
