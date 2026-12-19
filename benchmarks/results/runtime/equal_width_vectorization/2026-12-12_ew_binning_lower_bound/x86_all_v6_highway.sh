#!/usr/bin/env bash
# ariel-spaa-ew-5 (ew-2 was busy): EW lookup written with Highway (BIN_HWY, dynamic dispatch, upstream arithmetic).
# hwy512s / hwy512        = 512-sample blocks, stock update / one-counter update, compiler default fp.
# hwystrict512s / hwystrict512 = same, histogram_ew_hwy.cc compiled with -ffp-model=precise -ffp-contract=off.
# nn_default / nn_hwy512s = built WITHOUT -march=native (dispatch must still pick AVX-512).
# Self-test -> build -> kernel asm -> model md5 (recorded, not gated) -> timing -> restore. Log ~/ew_lb/run_v6.log.
set -uo pipefail
V=~/ew_lb; cd $V
{
echo "V6_START $(date -u +%FT%TZ) $(uptime)"
cd ~/yggdrasil-oblique-forests
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
OUT=$V/bin; L=$V/logs; mkdir -p $OUT $L $V/micro
T=//examples:train_oblique_forest
DD=yggdrasil_decision_forests/learner/decision_tree
TR=$DD/training.cc; BD=$DD/BUILD
NATIVE=(bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx)
PLAIN=(bazel build -c opt --cxxopt=-O3 --repo_env=CC=icx --repo_env=CXX=icpx)
STRICT="--per_file_copt=.*histogram_ew_hwy\\.cc@-ffp-model=precise,-ffp-contract=off"
build() { local name="$1" defs="$2" kind="$3"; shift 3; [ -x $OUT/$name ] && { echo "=== $name exists"; return; }
  local -a B=("${NATIVE[@]}"); [ "$kind" = plain ] && B=("${PLAIN[@]}")
  echo "=== $(date -u +%FT%TZ) build $name ($kind) $defs $*"
  "${B[@]}" "$@" "--per_file_copt=.*training\\.cc@$defs" $T > $L/build_$name.log 2>&1; local rc=$?; echo "    rc=$rc"
  if [ $rc -eq 0 ]; then cp -f bazel-bin/examples/train_oblique_forest $OUT/$name && chmod u+w $OUT/$name; else grep -E "error|Error" $L/build_$name.log | head -20; fi; }
restore_src() { git checkout -- $TR $BD; rm -f $DD/histogram_ew_hwy.h $DD/histogram_ew_hwy.cc; }
git log -1 --format=%h
git diff --quiet -- $TR $BD || { echo "source already modified"; exit 1; }
git apply $V/bin_loop_variants_v5_upstream_math_measurement_only.patch || { echo PATCH_FAILED; exit 1; }
python3 $V/make_v6_highway_patch.py $TR $BD || { restore_src; echo V6_EDIT_FAILED; exit 1; }
cp $V/histogram_ew_hwy.h $V/histogram_ew_hwy.cc $DD/
git add -N $DD/histogram_ew_hwy.h $DD/histogram_ew_hwy.cc
git diff -- $TR $BD $DD/histogram_ew_hwy.h $DD/histogram_ew_hwy.cc > $V/bin_loop_variants_v6_highway_measurement_only.patch
git reset -q -- $DD/histogram_ew_hwy.h $DD/histogram_ew_hwy.cc
H=-DBIN_FORCE_INLINE,-DBIN_HWY,-DBIN_BLK=512
build hwy512s "$H,-DBIN_BLK_STRUCT" native
# ---- self-test vs the scalar reference, AVX-512 target, both fp modes (needs the fetched Highway sources) ----
HW=$(dirname $(dirname $(find $(bazel info output_base 2>/dev/null)/external -maxdepth 3 -path '*hwy/highway.h' | head -1)))
echo "highway at $HW: $(grep -E 'define HWY_(MAJOR|MINOR|PATCH)' $HW/hwy/base.h | awk '{print $3}' | tr '\n' '.')"
for fl in "default:" "strict:-ffp-model=precise -ffp-contract=off"; do n=${fl%%:*}; f=${fl#*:}
  icpx -std=c++17 -O3 -march=native $f -I$HW -I. $V/histogram_ew_hwy_selftest.cc $DD/histogram_ew_hwy.cc $HW/hwy/targets.cc $HW/hwy/abort.cc \
    -o $V/micro/hwy_selftest_$n > $V/micro/hwy_selftest_$n.build.log 2>&1 && { $V/micro/hwy_selftest_$n > $V/micro/hwy_selftest_$n.txt 2>&1; echo "SELFTEST $n rc=$? $(tr '\n' ' ' < $V/micro/hwy_selftest_$n.txt | cut -c1-300)"; } || echo "SELFTEST $n build failed: $(head -3 $V/micro/hwy_selftest_$n.build.log)"
done
# Comparison binaries, rebuilt if this box lacks them (same patched source, other macros).
I=-DBIN_FORCE_INLINE,-DEW_VARIANT=2; U=-DBIN_FORCE_INLINE,-DBIN_UPMATH
build blk512s "$I,-DBIN_BLK=512,-DBIN_BLK_STRUCT" native
build blk512 "$I,-DBIN_BLK=512" native
build up512s "$U,-DBIN_BLK=512,-DBIN_BLK_STRUCT" native
build upstrict512s "$U,-DBIN_UPMATH_STRICT,-DBIN_BLK=512,-DBIN_BLK_STRUCT" native
build up512 "$U,-DBIN_BLK=512" native
build upstrict512 "$U,-DBIN_UPMATH_STRICT,-DBIN_BLK=512" native
build hwy512 "$H" native
build hwystrict512s "$H,-DBIN_BLK_STRUCT" native "$STRICT"
build hwystrict512 "$H" native "$STRICT"
build nn_hwy512s "$H,-DBIN_BLK_STRUCT" plain
build nn_default "-DBIN_NO_VARIANT" plain
restore_src && echo "source restored"; git status --short
cd $V
NEW=""; for b in hwy512s hwy512 hwystrict512s hwystrict512; do [ -x $OUT/$b ] && NEW="$NEW $b:EW"; done
CMP=""; for b in blk512s blk512 up512s upstrict512s up512 upstrict512; do [ -x $OUT/$b ] && CMP="$CMP $b:EW"; done
NN=""; [ -x $OUT/nn_default ] && [ -x $OUT/nn_hwy512s ] && NN="nn_default:R nn_default:EW nn_hwy512s:EW"
echo "BUILT:$NEW | $NN"; [ -n "$NEW" ] || { echo V6_STOPPED_AT build; exit 1; }
# ---- which per-target kernels exist, and their float ops ----
for b in hwy512s hwystrict512s nn_hwy512s; do [ -x $OUT/$b ] || continue
  nm $OUT/$b | grep -E "EqualWidthBinIndex" | grep -v Hwy | while read -r addr ty sym; do
    objdump -d --no-show-raw-insn --disassemble="$sym" $OUT/$b > $L/kernel_${b}_tmp.asm
    tgt=$(echo "$sym" | grep -oE "N_[A-Z0-9_]+" | head -1)
    cp $L/kernel_${b}_tmp.asm $L/kernel_${b}_$tgt.asm
    echo "ASM $b $tgt lines=$(wc -l < $L/kernel_${b}_tmp.asm) zmm=$(grep -c zmm $L/kernel_${b}_tmp.asm) ymm=$(grep -c ymm $L/kernel_${b}_tmp.asm) vdivps=$(grep -c vdivps $L/kernel_${b}_tmp.asm) divps=$(grep -cw divps $L/kernel_${b}_tmp.asm) fma=$(grep -cE 'vfm|vfnm' $L/kernel_${b}_tmp.asm)"
  done; rm -f $L/kernel_${b}_tmp.asm
done | tee $V/v6_kernel_asm_counts.txt
source <(sed -n '/^V=/,/^PSTAT=/p' x86_run_tests_v3_minmax.sh)
binpath() { case $1 in default) echo $REC;; fine_ep_*|ew_v*|scalar) echo $OB/$1;; nn_*|hwy*|up*|blk*|f_blk*|inl_v2_mm|f_inl_v2_mm) echo $NB/$1;; *) echo $PB/$1;; esac; }
# ---- model md5. Native Highway arms vs upstream EW. Non-native Highway vs non-native stock. Recorded, not gated. ----
: > $V/model_nodes_md5_v6.txt
for cell in "trunk32 8" "GMSC 10" "trunk512 10"; do set -- $cell
  for arm in default:EW $CMP $NEW ${NN#nn_default:R }; do n=$1_d$2_${arm/:/_}; rm -rf $V/ident/m_$n
    EXTRA="--model_out_dir $V/ident/m_$n" run $arm $1 $2 64 48 48 $V/ident/$n.log > /dev/null
    echo "$(find $V/ident/m_$n -type f -name 'nodes*' | sort | xargs cat | md5sum | cut -d' ' -f1)  $n  $(grep -m1 -o 'EW_HWY target=[A-Z0-9_]*' $V/ident/$n.log)"; rm -rf $V/ident/m_$n
  done | tee -a $V/model_nodes_md5_v6.txt
  md() { grep " $1_d$2_$3 " $V/model_nodes_md5_v6.txt | tail -1 | cut -d' ' -f1; }
  ref=$(md $1 $2 default_EW); nref=$(md $1 $2 nn_default_EW)
  for arm in $CMP $NEW; do [ "$(md $1 $2 ${arm/:/_})" = "$ref" ] && echo "IDENT same $1 d$2 $arm vs upstream EW" || echo "IDENT DIFF $1 d$2 $arm vs upstream EW"; done
  [ -n "$NN" ] && { [ "$(md $1 $2 nn_hwy512s_EW)" = "$nref" ] && echo "IDENT same $1 d$2 nn_hwy512s vs nn_default" || echo "IDENT DIFF $1 d$2 nn_hwy512s vs nn_default"
    [ "$nref" = "$ref" ] && echo "INFO $1 d$2 nn_default == native default" || echo "INFO $1 d$2 nn_default != native default"; }
done
# ---- timing: 240 trees, 48 threads, interleaved ----
C=$V/v6_timing.csv; [ -f $C ] || echo "dataset,max_depth,bins,arm,rep,train_s" > $C
mkdir -p $V/v6_timing_logs
MAIN="default:R default:EW $CMP $NEW"
timing() { for rep in $(seq 1 $4); do for arm in $ARMS; do
    s=$(run $arm $1 $2 $3 240 48 $V/v6_timing_logs/$1_d$2_${arm/:/_}_r$rep.log)
    echo "$1,$2,$3,$arm,$rep,$s" | tee -a $C; done; done; }
ARMS="$MAIN $NN"; timing trunk512 10 64 3; timing trunk32 6 64 5
ARMS="$MAIN"; timing GMSC 6 64 5; timing trunk32 -1 64 3
echo "V6_TIMING_DONE $(date -u +%FT%TZ)"
# ---- put bazel-bin back to the recorded native default ----
cd ~/yggdrasil-oblique-forests
"${NATIVE[@]}" $T > $L/build_default_restore_v6.log 2>&1
cmp bazel-bin/examples/train_oblique_forest ~/spo_vs_gbt/bin_head_revert_fma/default && echo "bazel-bin restored == recorded default"
bazel shutdown > /dev/null 2>&1
echo "V6_ALL_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a $V/run_v6.log
