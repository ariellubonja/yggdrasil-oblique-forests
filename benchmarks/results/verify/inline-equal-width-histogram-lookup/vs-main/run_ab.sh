#!/usr/bin/env bash
# ariel-spaa-ew-5: A/B of the inlined equal-width lookup on main. A = origin/main, B = origin/main + inline_equal_width_index_main.patch.
# icx, -march=native. Model md5 (RF and GBT, EW and Random) and train time. Log ~/inline_ew_noinline_search/run.log.
set -uo pipefail
V=~/inline_ew_noinline_search; mkdir -p $V/bin $V/logs $V/ident $V/timing_logs
{
echo "AB_START $(date -u +%FT%TZ) $(uptime)"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
cd ~/yggdrasil-oblique-forests && git fetch -q origin || { echo FETCH_FAILED; exit 1; }
W=~/wt_inline_ew
[ -d $W ] || git worktree add -q --detach $W origin/main || { echo WORKTREE_FAILED; exit 1; }
cd $W && git checkout -q --detach origin/main && git log -1 --format='A = origin/main %h %s' | cut -c1-120
TR=yggdrasil_decision_forests/learner/decision_tree/training.cc
git diff --quiet -- $TR || git checkout -- $TR
B=(bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx //examples:train_oblique_forest)
echo "=== $(date -u +%FT%TZ) build A"; "${B[@]}" > $V/logs/build_A.log 2>&1; echo "    rc=$?"; cp -f bazel-bin/examples/train_oblique_forest $V/bin/A || { tail -5 $V/logs/build_A.log; echo AB_STOPPED_AT buildA; exit 1; }
git apply $V/inline_equal_width_index_main.patch || { echo PATCH_FAILED; exit 1; }
echo "=== $(date -u +%FT%TZ) build B"; "${B[@]}" > $V/logs/build_B.log 2>&1; echo "    rc=$?"; cp -f bazel-bin/examples/train_oblique_forest $V/bin/B || { tail -5 $V/logs/build_B.log; git checkout -- $TR; echo AB_STOPPED_AT buildB; exit 1; }
git checkout -- $TR; chmod u+w $V/bin/A $V/bin/B; md5sum $V/bin/A $V/bin/B
for b in A B; do echo "SYMS $b Index=$(nm -C $V/bin/$b | grep -c 'HistogramBinner::Index') SearchIndex=$(nm -C $V/bin/$b | grep -c 'HistogramBinner::SearchIndex') EqualWidthThresholdIndex=$(nm -C $V/bin/$b | grep -c 'EqualWidthThresholdIndex')"; done
GMSC=/home/ubuntu/yggdrasil-oblique-forests/benchmarks/data/tabarena_binary_csv/GiveMeSomeCredit/train.csv
PINS="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
dsargs() { case $1 in
  GMSC) echo "--input_mode csv --train_csv $GMSC --label_col label";;
  trunk32) echo "--input_mode trunk --rows=1000000 --cols=32";;
  trunk512) echo "--input_mode trunk --rows=1000000 --cols=512";;
  trunkwide) echo "--input_mode trunk --rows=15000 --cols=400000";; esac; }
split() { case $1 in
  ew64) echo "--numerical_split_type|Equal Width|--histogram_num_bins|64";;
  ew256) echo "--numerical_split_type|Equal Width|--histogram_num_bins|256";;
  rand64) echo "--numerical_split_type|Random|--histogram_num_bins|64";;
  dyn64) echo "--numerical_split_type|Dynamic Random Histogram|--histogram_num_bins|64|--dynamic_split_threshold|250";; esac; }
run() { # bin split ds depth trees log [EXTRA]
  local -a S; IFS='|' read -r -a S <<< "$(split $2)"
  $V/bin/$1 $(dsargs $3) --num_trees=$5 --num_threads=48 --seed=1 --feature_split_type Oblique "${S[@]}" --tree_depth=$4 \
    --min_examples=1 --compute_oob_performances=false $PINS ${EXTRA:-} > $6 2>&1
  grep -o "Training block took: [0-9.e+-]*" $6 | awk '{print $4}'; }
s=$(run A ew64 trunk32 6 48 $V/logs/preflight.log); echo "PREFLIGHT train_s=$s"; [ -n "$s" ] || { tail -8 $V/logs/preflight.log; echo AB_STOPPED_AT preflight; exit 1; }
# ---- model md5, A vs B ----
: > $V/model_md5.txt
md5m() { find $1 -type f -name 'nodes*' | sort | xargs cat | md5sum | cut -d' ' -f1; }
for cell in "trunk32 8" "GMSC 10" "trunk512 10"; do set -- $cell
  for sp in ew64 ew256 rand64 dyn64; do for b in A B; do n=rf_$1_d$2_${sp}_$b; rm -rf $V/ident/m_$n
    EXTRA="--model_out_dir $V/ident/m_$n" run $b $sp $1 $2 48 $V/ident/$n.log > /dev/null
    echo "$(md5m $V/ident/m_$n)  $n" >> $V/model_md5.txt; rm -rf $V/ident/m_$n; done
    a=$(grep "  rf_$1_d$2_${sp}_A$" $V/model_md5.txt | cut -d' ' -f1); bb=$(grep "  rf_$1_d$2_${sp}_B$" $V/model_md5.txt | cut -d' ' -f1)
    [ -n "$a" ] && [ "$a" != d41d8cd98f00b204e9800998ecf8427e ] && [ "$a" = "$bb" ] && echo "IDENT same rf $1 d$2 $sp" || echo "IDENT DIFF rf $1 d$2 $sp ($a vs $bb)"; done; done
for cell in "trunk32 6" "GMSC 6"; do set -- $cell
  for sp in ew64 ew256 rand64; do for b in A B; do n=gbt_$1_d$2_${sp}_$b; rm -rf $V/ident/m_$n
    EXTRA="--ensemble_method Boosting --model_out_dir $V/ident/m_$n" run $b $sp $1 $2 20 $V/ident/$n.log > /dev/null
    echo "$(md5m $V/ident/m_$n)  $n" >> $V/model_md5.txt; rm -rf $V/ident/m_$n; done
    a=$(grep "  gbt_$1_d$2_${sp}_A$" $V/model_md5.txt | cut -d' ' -f1); bb=$(grep "  gbt_$1_d$2_${sp}_B$" $V/model_md5.txt | cut -d' ' -f1)
    [ -n "$a" ] && [ "$a" != d41d8cd98f00b204e9800998ecf8427e ] && [ "$a" = "$bb" ] && echo "IDENT same gbt $1 d$2 $sp" || echo "IDENT DIFF gbt $1 d$2 $sp ($a vs $bb)"; done; done
# ---- timing, interleaved A/B ----
C=$V/timing.csv; [ -f $C ] || echo "dataset,max_depth,split,bin,rep,train_s" > $C
timing() { # ds depth trees reps
  for rep in $(seq 1 $4); do for sp in ew64 ew256 rand64 dyn64; do for b in A B; do
    s=$(run $b $sp $1 $2 $3 $V/timing_logs/$1_d$2_${sp}_${b}_r$rep.log); echo "$1,$2,$sp,$b,$rep,$s" | tee -a $C; done; done; done; }
timing trunk512 10 240 3; timing trunk32 6 240 5; timing GMSC 6 240 5; timing trunkwide -1 24 3; timing trunk32 -1 240 3
echo "AB_ALL_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a $V/run.log
