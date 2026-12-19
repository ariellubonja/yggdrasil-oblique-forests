#!/usr/bin/env bash
# ariel-spaa-ew-2: 16-lane EW kernel with UPSTREAM arithmetic (BIN_UPMATH), three loop shapes, two fp flavors.
# up*      = compiler default fp (icx fast).  upstrict* = float ops pinned as written (real divisions).
# *0s = two passes over the node, stock update. *512s = 512-sample blocks, stock update. *512 = blocks, one-counter update.
# Build -> divisions in the kernel asm -> model md5 vs upstream EW (recorded, not gated) -> timing. Log ~/ew_lb/run_v5.log.
set -uo pipefail
V=~/ew_lb; cd $V
{
echo "V5_START $(date -u +%FT%TZ) $(uptime)"
cd ~/yggdrasil-oblique-forests
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
OUT=$V/bin; L=$V/logs; mkdir -p $OUT $L
B=(bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx)
T=//examples:train_oblique_forest
TR=yggdrasil_decision_forests/learner/decision_tree/training.cc
build() { local name="$1" defs="$2"; shift 2; [ -x $OUT/$name ] && { echo "=== $name exists"; return; }
  echo "=== $(date -u +%FT%TZ) build $name $defs $*"
  "${B[@]}" "$@" "--per_file_copt=.*training\\.cc@$defs" $T > $L/build_$name.log 2>&1; local rc=$?; echo "    rc=$rc"
  if [ $rc -eq 0 ]; then cp -f bazel-bin/examples/train_oblique_forest $OUT/$name && chmod u+w $OUT/$name; else grep -E "error|Error" $L/build_$name.log | head -20; fi; }
git log -1 --format=%h
git diff --quiet -- $TR || { echo "training.cc already modified"; exit 1; }
git apply $V/bin_loop_variants_v4_lookup_only_measurement_only.patch || { echo PATCH_FAILED; exit 1; }
python3 $V/make_v5_upstream_math_patch.py $TR || { git checkout -- $TR; echo V5_EDIT_FAILED; exit 1; }
git diff -- $TR > $V/bin_loop_variants_v5_upstream_math_measurement_only.patch
U=-DBIN_FORCE_INLINE,-DBIN_UPMATH
for fl in "up:$U" "upstrict:$U,-DBIN_UPMATH_STRICT"; do n=${fl%%:*}; d=${fl#*:}
  build ${n}0s "$d,-DBIN_BLK=0,-DBIN_BLK_STRUCT"
  build ${n}512s "$d,-DBIN_BLK=512,-DBIN_BLK_STRUCT"
  build ${n}512 "$d,-DBIN_BLK=512"
done
git checkout -- $TR && echo "training.cc restored"; git status --short
"${B[@]}" $T > $L/build_default_restore_v5.log 2>&1
cmp bazel-bin/examples/train_oblique_forest ~/spo_vs_gbt/bin_head_revert_fma/default && echo "bazel-bin restored == recorded default"
bazel shutdown > /dev/null 2>&1
cd $V
NEW=""; for b in up0s up512s up512 upstrict0s upstrict512s upstrict512; do [ -x $OUT/$b ] && NEW="$NEW $b:EW"; done
echo "BUILT:$NEW"; [ -n "$NEW" ] || { echo V5_STOPPED_AT build; exit 1; }
# ---- divisions and multiplies inside the 16-lane kernel ----
for a in $NEW; do b=${a%%:*}
  objdump -d --no-show-raw-insn $OUT/$b | awk '/SimdEqualWidthSlots64/ && />:$/ {on=1} on {print} on && /\tret/ {exit}' > $V/logs/kernel_$b.asm
  echo "ASM $b lines=$(wc -l < $V/logs/kernel_$b.asm) vdivps=$(grep -c vdivps $V/logs/kernel_$b.asm) vdivss=$(grep -c vdivss $V/logs/kernel_$b.asm) vmulps=$(grep -c vmulps $V/logs/kernel_$b.asm) fma=$(grep -c 'vfm\|vfnm' $V/logs/kernel_$b.asm)"
done | tee $V/v5_kernel_asm_counts.txt
source <(sed -n '/^V=/,/^PSTAT=/p' x86_run_tests_v3_minmax.sh)
binpath() { case $1 in default) echo $REC;; fine_ep_*|ew_v*|scalar) echo $OB/$1;; up*|blk*|f_blk*|inl_v2_mm|f_inl_v2_mm) echo $NB/$1;; *) echo $PB/$1;; esac; }
# ---- model md5 vs upstream EW (paper binary). Recorded, not gated. ----
: > $V/model_nodes_md5_v5.txt
for cell in "trunk32 8" "GMSC 10" "trunk512 10"; do set -- $cell
  for arm in default:EW $NEW; do n=$1_d$2_${arm/:/_}; rm -rf $V/ident/m_$n
    EXTRA="--model_out_dir $V/ident/m_$n" run $arm $1 $2 64 48 48 $V/ident/$n.log > /dev/null
    echo "$(find $V/ident/m_$n -type f -name 'nodes*' | sort | xargs cat | md5sum | cut -d' ' -f1)  $n"; rm -rf $V/ident/m_$n
  done | tee -a $V/model_nodes_md5_v5.txt
  ref=$(grep " $1_d$2_default_EW$" $V/model_nodes_md5_v5.txt | cut -d' ' -f1)
  for arm in $NEW; do m=$(grep " $1_d$2_${arm/:/_}$" $V/model_nodes_md5_v5.txt | cut -d' ' -f1)
    [ "$m" = "$ref" ] && echo "IDENT same $1 d$2 $arm" || echo "IDENT DIFF $1 d$2 $arm"; done; done
# ---- timing: 240 trees, 48 threads, interleaved ----
C=$V/v5_timing.csv; [ -f $C ] || echo "dataset,max_depth,bins,arm,rep,train_s" > $C
mkdir -p $V/v5_timing_logs
ARMS="default:R default:EW scalar:EW simd2p_v2:EW blk512s:EW blk512:EW $NEW"
timing() { for rep in $(seq 1 $4); do for arm in $ARMS; do
    s=$(run $arm $1 $2 $3 240 48 $V/v5_timing_logs/$1_d$2_${arm/:/_}_r$rep.log)
    echo "$1,$2,$3,$arm,$rep,$s" | tee -a $C; done; done; }
timing trunk512 10 64 3; timing trunk32 6 64 5; timing GMSC 6 64 5; timing trunk32 -1 64 3
echo "V5_ALL_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a $V/run_v5.log
