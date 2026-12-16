#!/usr/bin/env bash
# Advisor roofline (no cache sim, L1 CARM) of the SPAA code versions on Epsilon 400k x 2000.
# Usage: run_spaa_versions.sh <out_dir> <model>:<arm>...   model rf|gbt (SPO)|aagbt (axis-aligned GBT), arm see case below.
# SPAA projection params pinned: RF P = ceil(sqrt F), GBT P = F; max 1000, density 1.5. INTERVAL=100 for May-2025 (README).
OUT=$1; shift
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
set -uo pipefail
DATA="--input_mode csv --train_csv /home/ubuntu/yggdrasil-oblique-forests/benchmarks/data/epsilon_normalized_train.csv --label_col label"
SPO="--feature_split_type Oblique --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5"
# SPO-GBT uses P = F (exponent 1, as in the paper), never sqrt(F)
SPO_GBT="--feature_split_type Oblique --num_projections_exponent 1 --max_num_projections 1000 --projection_density_factor 1.5"
COMMON="--num_threads=48 --seed=1"
RF_TREES=${RF_TREES:-48}; GBT_TREES=${GBT_TREES:-30}; RF_DEPTH=${RF_DEPTH:--1}
DTAG=""; [[ $RF_DEPTH != -1 ]] && DTAG="_d$RF_DEPTH"   # depth-limited RF runs get their own file names
# TC_RESUME_S=<s>: run survey and tripcounts separately, the FLOP pass paused for its first <s> seconds (skips the
# instrumented CSV load, ~70 min on May-based binaries). Same sub-commands --collect=roofline runs.
# STACKS=1: collect call stacks (--stacks) so the roofline report can collapse functions (--with-stack)
STK=""; WSTK=""; [[ ${STACKS:-0} == 1 ]] && { STK="--stacks"; WSTK="--with-stack"; }
cd $OUT
for cell in "$@"; do
  model=${cell%%:*}; arm=${cell#*:}
  case $model in
    rf)  M="--num_trees=$RF_TREES --tree_depth=$RF_DEPTH" ;;
    gbt) M="--ensemble_method Boosting --num_trees=$GBT_TREES --tree_depth=6" ;;
    aagbt) M="--ensemble_method Boosting --num_trees=$GBT_TREES --tree_depth=6 --feature_split_type 'Axis Aligned'" ;;
    *) echo "bad model $model"; exit 2 ;;
  esac
  FORKGBT=""; [[ $model == *gbt ]] && FORKGBT="--validation_set_ratio 0 --early_stopping NONE"
  case $arm in
    may2025|may2025_hwy|ourprs) BIN=$OUT/bin/$arm; ARGS="--numerical_split_type Exact"; IV=${INTERVAL:-100} ;;
    # May-2025-based binaries need the PR #245 backport (roofline/* branches >= b4223dab) for histogram oblique splits
    may2025_rand256|may2025_hwy_rand256|ourprs_rand256)
                 BIN=$OUT/bin/${arm%_rand256}; ARGS="--numerical_split_type Random --histogram_num_bins 256"; IV=${INTERVAL:-100} ;;
    fork_scalar_rand256) BIN=$OUT/bin/fork_scalar; ARGS="--numerical_split_type Random --histogram_num_bins 256 $FORKGBT"; IV=${INTERVAL:-20} ;;
    fork_rand256) BIN=$OUT/bin/fork; ARGS="--numerical_split_type Random --histogram_num_bins 256 $FORKGBT"; IV=${INTERVAL:-20} ;;
    fork_dyn256) BIN=$OUT/bin/fork; ARGS="--numerical_split_type 'Dynamic Random Histogram' --histogram_num_bins 256 --dynamic_split_threshold 1000 $FORKGBT"; IV=${INTERVAL:-20} ;;
    fork_exact)  BIN=$OUT/bin/fork; ARGS="--numerical_split_type Exact $FORKGBT"; IV=${INTERVAL:-20} ;;
    fork_dyn64)  BIN=$OUT/bin/fork; ARGS="--numerical_split_type 'Dynamic Random Histogram' --histogram_num_bins 64 --dynamic_split_threshold 250 $FORKGBT"; IV=${INTERVAL:-20} ;;
    fork_rand64) BIN=$OUT/bin/fork; ARGS="--numerical_split_type Random --histogram_num_bins 64 $FORKGBT"; IV=${INTERVAL:-20} ;;
    *) echo "bad arm $arm"; exit 2 ;;
  esac
  S=$SPO; [[ $model == gbt ]] && S=$SPO_GBT; [[ $model == aagbt ]] && S=""   # SPO-only flags are a hard error with axis-aligned
  P=$OUT/adv_${model}${DTAG}_${arm}
  rm -rf "$P"
  echo "=== $(date -u +%FT%TZ) START $model$DTAG $arm $(cat $BIN.gitsha | cut -c1-8)" | tee -a $OUT/run.log
  if [[ -n ${TC_RESUME_S:-} ]]; then
    ADV="--interval=${IV} --no-stack-stitching --search-dir src:r=/home/ubuntu/wt --project-dir=$P"
    { eval advisor --collect=survey $ADV -- $BIN $DATA $COMMON $S $M $ARGS &&
      eval advisor --collect=tripcounts $ADV --flop --no-trip-counts ${STK} --resume-after=$TC_RESUME_S \
        -- $BIN $DATA $COMMON $S $M $ARGS; } > $P.log 2>&1
  else
    eval advisor --collect=roofline ${STK} --interval=${IV} --no-stack-stitching \
     --search-dir src:r=/home/ubuntu/wt --project-dir=$P \
     -- $BIN $DATA $COMMON $S $M $ARGS > $P.log 2>&1
  fi
  rc=$?
  grep -E "Training block took|Loading/Init|Elapsed|GFLOPS|GINTOPS" $P.log | tee -a $OUT/run.log
  echo "=== $(date -u +%FT%TZ) END $model$DTAG $arm rc=$rc" | tee -a $OUT/run.log
  timeout 3600 advisor --report=survey --project-dir=$P --format=csv --show-all-columns --report-output=$P.survey.csv >/dev/null 2>&1
  timeout 3600 advisor --report=survey --show-functions --project-dir=$P --format=csv --show-all-columns --report-output=$P.functions.csv >/dev/null 2>&1
  timeout 3600 advisor --report=top-down --project-dir=$P --format=csv --show-all-columns --report-output=$P.topdown.csv >/dev/null 2>&1
  timeout 600 advisor --report=roofs --project-dir=$P --format=csv --report-output=$P.roofs.csv >/dev/null 2>&1
  timeout 1800 advisor --report=roofline --project-dir=$P --data-type=float ${WSTK} --report-output=$P.roofline_float.html >/dev/null 2>&1
  timeout 1800 advisor --report=roofline --project-dir=$P --data-type=mixed ${WSTK} --report-output=$P.roofline_mixed.html >/dev/null 2>&1
  echo "=== $(date -u +%FT%TZ) REPORTS $model$DTAG $arm" | tee -a $OUT/run.log
done
echo "ALL_DONE $(date -u +%FT%TZ)" | tee -a $OUT/run.log
