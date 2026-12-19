#!/usr/bin/env bash
# ariel-spaa-ew-2: lookup-only comparison. Same blocked two-pass loop and stock struct update for vec Random and EW,
# only the lookup differs (BIN_BLK_STRUCT). Build -> model identity -> chrono -> timing, each gated. Log ~/ew_lb/run_v4.log.
set -uo pipefail
V=~/ew_lb; cd $V
{
echo "V4_START $(date -u +%FT%TZ) $(uptime)"
# ---- build (source restored at the end) ----
cd ~/yggdrasil-oblique-forests
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
OUT=$V/bin; L=$V/logs; mkdir -p $OUT $L
B=(bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx)
T=//examples:train_oblique_forest
TR=yggdrasil_decision_forests/learner/decision_tree/training.cc
FAIL=0
build() { local name="$1" defs="$2"; shift 2; [ -x $OUT/$name ] && { echo "=== $name exists"; return; }
  echo "=== $(date -u +%FT%TZ) build $name $defs $*"
  "${B[@]}" "$@" "--per_file_copt=.*training\\.cc@$defs" $T > $L/build_$name.log 2>&1; local rc=$?; echo "    rc=$rc"
  if [ $rc -eq 0 ]; then cp -f bazel-bin/examples/train_oblique_forest $OUT/$name && chmod u+w $OUT/$name; else FAIL=1; grep -E "error|Error" $L/build_$name.log | head -20; fi; }
git status --short; git log -1 --format=%h
git diff --quiet -- $TR || { echo "training.cc already modified"; exit 1; }
git apply $V/bin_loop_variants_v3_measurement_only.patch || { echo PATCH_FAILED; exit 1; }
python3 $V/make_v4_lookup_only_patch.py $TR || { git checkout -- $TR; echo V4_EDIT_FAILED; exit 1; }
git diff -- $TR > $V/bin_loop_variants_v4_lookup_only_measurement_only.patch
I=-DBIN_FORCE_INLINE,-DEW_VARIANT=2
FC=--config=fine_chrono_evaluateprojection
build blk512s "$I,-DBIN_BLK=512,-DBIN_BLK_STRUCT"
if [ $FAIL -eq 0 ]; then
build f_blk512s "$I,-DBIN_BLK=512,-DBIN_BLK_STRUCT" $FC
build f_blk0s "$I,-DBIN_BLK=0,-DBIN_BLK_STRUCT" $FC
fi
git checkout -- $TR && echo "training.cc restored"; git status --short
"${B[@]}" $T > $L/build_default_restore_v4.log 2>&1
cmp bazel-bin/examples/train_oblique_forest ~/spo_vs_gbt/bin_head_revert_fma/default && echo "bazel-bin restored == recorded default"
bazel shutdown > /dev/null 2>&1
[ $FAIL -eq 0 ] || { echo V4_STOPPED_AT build; exit 1; }
cd $V
source <(sed -n '/^V=/,/^PSTAT=/p' x86_run_tests_v3_minmax.sh)
binpath() { case $1 in default) echo $REC;; fine_ep_*|ew_v*|scalar) echo $OB/$1;; blk*|f_blk*|inl_v2_mm|f_inl_v2_mm) echo $NB/$1;; *) echo $PB/$1;; esac; }
# ---- model identity: struct variants must equal the paper binary of the same split type ----
: > $V/model_nodes_md5_v4.txt; bad=0
for cell in "trunk32 8" "GMSC 10" "trunk512 10"; do set -- $cell
  for arm in default:R default:EW blk512s:R blk512s:EW; do n=$1_d$2_${arm/:/_}; rm -rf $V/ident/m_$n
    EXTRA="--model_out_dir $V/ident/m_$n" run $arm $1 $2 64 48 48 $V/ident/$n.log > /dev/null
    echo "$(find $V/ident/m_$n -type f -name 'nodes*' | sort | xargs cat | md5sum | cut -d' ' -f1)  $n"; rm -rf $V/ident/m_$n
  done | tee -a $V/model_nodes_md5_v4.txt
  for t in R EW; do
    a=$(grep " $1_d$2_default_$t$" $V/model_nodes_md5_v4.txt | cut -d' ' -f1); b=$(grep " $1_d$2_blk512s_$t$" $V/model_nodes_md5_v4.txt | cut -d' ' -f1)
    [ -n "$a" ] && [ "$a" = "$b" ] || { echo "IDENT MISMATCH $1 d$2 $t"; bad=1; }; done; done
[ $bad -eq 0 ] && echo IDENT_OK || { echo V4_STOPPED_AT ident; exit 1; }
# ---- chrono: 48 trees, 48 threads, 3 interleaved reps ----
for rep in 1 2 3; do D=$V/v4_chrono/r$rep; mkdir -p $D
  for cell in "trunk512 10" "trunk32 6" "trunk32 -1"; do set -- $cell
    for arm in f_inl_v2:R f_inl_v2:EW f_blk512s:R f_blk512s:EW f_blk0s:R f_blk0s:EW f_blk512:EW; do n=$1_d$2_b64_t48_${arm/:/_}
      s=$(WRAP="sudo perf stat -e $PSTAT -o $D/$n.perf" run $arm $1 $2 64 48 48 $D/$n.log)
      echo "chrono rep=$rep $n train_s=$s"; done; done; done
# ---- timing: 240 trees, 48 threads, interleaved ----
C=$V/v4_timing.csv; [ -f $C ] || echo "dataset,max_depth,bins,arm,rep,train_s" > $C
mkdir -p $V/v4_timing_logs
timing() { for rep in $(seq 1 $4); do for arm in default:R inl_v2:EW blk512s:R blk512s:EW blk512:EW; do
    s=$(run $arm $1 $2 $3 240 48 $V/v4_timing_logs/$1_d$2_${arm/:/_}_r$rep.log)
    echo "$1,$2,$3,$arm,$rep,$s" | tee -a $C; done; done; }
timing trunk512 10 64 5; timing trunk32 6 64 5; timing GMSC 6 64 5; timing trunk32 -1 64 5
echo "V4_ALL_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a $V/run_v4.log
