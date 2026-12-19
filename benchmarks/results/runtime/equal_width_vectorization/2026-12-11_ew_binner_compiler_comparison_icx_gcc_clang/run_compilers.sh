#!/usr/bin/env bash
# Is the slow Equal Width binner icx-specific? ariel-spaa-ew-2 (m7i.metal-24xl, 48 cores, SMT off, turbo on).
# Same source (025a72b3 + revert 5e42cd20, ~/yggdrasil-oblique-forests) built with gcc and clang, `default` and `scalar`
# (--config=disable_std_upper_bound_vectorization) configs. icx binaries come from the earlier runs on this box.
# Then: assembly check of the EW binner, and timing of rand_scalar / rand_vec / ew / ew_sb, reps outer, arms inner.
set -uo pipefail
V=~/ew_compilers; BIN=$V/bin; L=$V/logs; mkdir -p $BIN $L $V/asm $V/timing_logs
cd ~/yggdrasil-oblique-forests
git status --short | head; git log -1 --format=%h
command -v clang++ >/dev/null || sudo apt-get install -y -q clang > $L/apt_clang.log 2>&1
gcc --version | head -1; clang++ --version | head -1
T=//examples:train_oblique_forest
build() { local name=$1 cc=$2 cxx=$3; shift 3; [ -x $BIN/$name ] && { echo "=== $name exists, skip"; return; }; echo "=== $(date -u +%FT%TZ) build $name"
  bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=$cc --repo_env=CXX=$cxx "$@" $T > $L/build_$name.log 2>&1
  local rc=$?; echo "    rc=$rc"; [ $rc -eq 0 ] && cp -f bazel-bin/examples/train_oblique_forest $BIN/$name && chmod u+w $BIN/$name
  readelf -p .comment $BIN/$name 2>/dev/null | grep -o -i "Intel.*Compiler [0-9.]*\|clang version [0-9.]*\|GCC: [^)]*)" | sort -u; }
build gcc_default gcc g++
build gcc_scalar gcc g++ --config=disable_std_upper_bound_vectorization
build clang_default clang clang++
build clang_scalar clang clang++ --config=disable_std_upper_bound_vectorization
cp -f ~/spo_vs_gbt/bin_head_revert_fma/default $BIN/icx_default; cp -f ~/ew_verify/bin/scalar $BIN/icx_scalar
# restore the icx build in bazel-bin for later users of this checkout
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
[ -f $V/timing.csv ] || bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx $T > $L/build_icx_restore.log 2>&1
cmp bazel-bin/examples/train_oblique_forest $BIN/icx_default && echo "icx rebuild == icx_default"
# assembly: is HistogramBinner::Index out of line, and how many divisions in the histogram finder
for b in $BIN/*; do n=$(basename $b)
  objdump -d --no-show-raw-insn -C $b > $V/asm/$n.s
  echo "$n: Index_out_of_line=$(grep -c '<yggdrasil_decision_forests::model::decision_tree::.*HistogramBinner::Index(float) const>:' $V/asm/$n.s)" \
    "EqualWidthThresholdIndex_symbol=$(grep -c 'EqualWidthThresholdIndex.*>:' $V/asm/$n.s)" \
    "divss_in_FindSplitHist=$(awk '/<.*FindSplitLabelClassificationFeatureNumericalHistogram.*>:/{f=1;next} /^[0-9a-f]+ <.*>:/{f=0} f' $V/asm/$n.s | grep -c 'divss')" \
    "divss_in_Index=$(awk '/HistogramBinner::Index\(float\) const>:/{f=1;next} /^[0-9a-f]+ <.*>:/{f=0} f' $V/asm/$n.s | grep -c 'divss')"
done | tee $V/asm_summary.txt
# timing
PINS="--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
GMSC=/home/ubuntu/yggdrasil-oblique-forests/benchmarks/data/tabarena_binary_csv/GiveMeSomeCredit/train.csv
dsargs() { case $1 in GMSC) echo "--input_mode csv --train_csv $GMSC --label_col label";;
  trunk32) echo "--input_mode trunk --rows=1000000 --cols=32";; trunk512) echo "--input_mode trunk --rows=1000000 --cols=512";; esac; }
echo "compiler,dataset,max_depth,bins,arm,rep,train_s" > $V/timing.csv
run() { local c=$1 ds=$2 d=$3 bins=$4 arm=$5 rep=$6 b t
  case $arm in rand_scalar) b=${c}_scalar; t=Random;; rand_vec) b=${c}_default; t=Random;; ew) b=${c}_default; t="Equal Width";; ew_sb) b=${c}_scalar; t="Equal Width";; esac
  local log=$V/timing_logs/${c}_${ds}_d${d}_b${bins}_${arm}_r$rep.log
  $BIN/$b $(dsargs $ds) --num_trees=240 --num_threads=48 --seed=1 --feature_split_type Oblique --numerical_split_type "$t" \
    --histogram_num_bins $bins --tree_depth=$d --min_examples=1 --compute_oob_performances=false $PINS > $log 2>&1
  echo "$c,$ds,$d,$bins,$arm,$rep,$(grep -o 'Training block took: [0-9.e+-]*' $log | awk '{print $4}')" | tee -a $V/timing.csv; }
cell() { for rep in $(seq 1 $4); do for c in icx gcc clang; do for arm in rand_scalar rand_vec ew ew_sb; do run $c $1 $2 $3 $arm $rep; done; done; done; }
cell GMSC 6 64 5
cell trunk512 10 64 3
cell trunk32 -1 64 3
cell trunk512 10 256 2
echo ALL_DONE $(date -u +%FT%TZ)
