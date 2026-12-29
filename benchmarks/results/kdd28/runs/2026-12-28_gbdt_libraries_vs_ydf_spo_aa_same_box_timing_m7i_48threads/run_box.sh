#!/bin/bash
# 48-thread same-box timing, fold 0 seed 1, one cell at a time. Usage: run_box.sh <box> setup | small | big
# small: 7 arms x 3 repeats. big: 5 Table 1 arms x 1 repeat. Datasets outer, repeats then arms inner.
set -u
BOX=$1; PHASE=$2; REPS=${3:-}
N=2026-12-28_gbdt_libraries_vs_ydf_spo_aa_timing_48threads; R=$HOME/results/$N; W=$HOME/wt/timing-48t; WO=$HOME/wt/timing-48t-opt
PY=$HOME/prep_venv/bin/python; [ -x $HOME/replicate_venv/bin/python ] && PY=$HOME/replicate_venv/bin/python
GV=$HOME/gbdt_venv/bin/python; D=benchmarks/src/distributed_spo_gbt
DRV=$W/$D/accuracy_multi_thread/run_kdd28_ydf_ec2.py; LIB=$W/$D/gbdt_defaults/run_gbdt_defaults.py
mkdir -p $R/{logs,ydf,raw,bin_main,bin_opt}; log() { echo "$(date -u +%FT%TZ) $*" >> $R/logs/progress.log; }
if [ $PHASE = setup ]; then
  sudo -n systemctl mask --now apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1
  echo off | sudo -n tee /sys/devices/system/cpu/smt/control >/dev/null
  REPO=$(ls -d $HOME/yggdrasil-oblique-forests/.git $HOME/wt/cat-aa-cat 2>/dev/null | head -1); REPO=${REPO%/.git}
  git -C $REPO fetch -q origin; SHA=0b540b48b
  for w in $W $WO; do [ -d $w ] || git -C $REPO worktree add -q --detach $w $SHA; done
  # W: origin/main code, harness options only (driver, params). WO: + optimized AA code. Both uncommitted patches.
  git -C $W diff --quiet && git -C $W apply $R/harness_only.patch; git -C $WO diff --quiet && git -C $WO apply $R/optimized_aa_and_harness.patch
  log "code $(git -C $W rev-parse --short=8 HEAD) smt=$(cat /sys/devices/system/cpu/smt/control) nproc=$(nproc) libs $($GV -c 'import xgboost,lightgbm,catboost;print(xgboost.__version__,lightgbm.__version__,catboost.__version__)')"
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
  for p in "$W bin_main" "$WO bin_opt"; do set -- $p
    (cd $1 && bazel build -c opt //examples:train_oblique_forest > $R/logs/build_$2.log 2>&1 && cp -f bazel-bin/examples/train_oblique_forest $R/$2/ && bazel shutdown) \
      && log "built $2 $(md5sum $R/$2/train_oblique_forest | cut -c1-12)" || log "BUILD FAILED $2"; done
  [ $BOX = C ] && [ ! -d $R/data/cc18 ] && mkdir -p $R/data/cc18 && tar --zstd -xf $HOME/results/2026-12-19_gbdt_libraries_vs_ydf_spo_aa_same_box_timing_m7i_4threads/cc18_all.tar.zst -C $R/data/cc18
  $PY $R/resolve.py $BOX > $R/logs/resolve.log 2>&1; $PY $R/make_roots.py $R $BOX >> $R/logs/resolve.log 2>&1
  log "setup done: $(tr '\n' ' ' < $R/logs/resolve.log | cut -c1-300)"; exit
fi
GIT=$(git -C $W rev-parse --short=8 HEAD); M="m7i.metal-24xl smt-off turbo, 48 threads, one cell at a time"
[ -n "$REPS" ] || { [ $PHASE = small ] && REPS="1 2 3" || REPS=1; }
ARMS="spo aa"; [ $PHASE = small ] && ARMS="spo aa aa_opt aa_opt_bin"
sudo shutdown -c 2>/dev/null
log "$PHASE start reps=$REPS"
for g in $(ls -Sd $R/roots/$PHASE/* | grep -E "${ONLY:-.}"); do for rep in $REPS; do for root in $g/*; do
  n=$(basename $root); suite=${n%_*}; task=${n##*_}; G=$(basename $g)
  for arm in $ARMS; do
    case $arm in spo) prof=kdd28_hao; ax=SPO; bin=bin_main; x="";; aa) prof=kdd28_ydf; ax=AA; bin=bin_main; x="";;
      aa_opt) prof=kdd28_ydf; ax=AA; bin=bin_opt; x="";; aa_opt_bin) prof=kdd28_ydf; ax=AA; bin=bin_opt; x="--aa_prebinned";; esac
    if [ $suite = kdd28_cc18_10fold ]; then src="--tables cc18 --cc18_10fold $root --cc18_folds 0 --cc18_arms cc18_$(echo $ax | tr A-Z a-z)"
    elif [ $task = reg ]; then src="--tables reg --tab_folds $root --reg_arms $ax"; else src="--tables distacc --tab_folds $root --single_axes $ax"; fi
    o=$R/ydf/$arm/rep$rep/$G; mkdir -p $o; c=$R/ydf/sha_cache_$G.json; [ -f $c ] && cp $c $o/eval_sha_cache.json
    $PY $DRV --out $o --bin_dir $R/$bin $src --dist_axes "" --cpus 48 --single_threads 48 --profile $prof $x --seed 1 \
      --eval_suite $suite --git $GIT --machine "$M" > $R/logs/ydf_${arm}_rep${rep}_$G.log 2>&1; rc=$?
    [ -f $o/eval_sha_cache.json ] && cp $o/eval_sha_cache.json $c
    log "$PHASE $G rep$rep $arm rc=$rc"; find $o -type d -name models -prune -exec rm -r {} +
  done
  ONLYDS=$(ls $root | sed "s#^#$suite/#" | paste -sd,)
  $GV $LIB --datasets $R/datasets.csv --resolved $R/resolved_folds.tsv --expected $R/expected_sha.tsv --out $R/raw/libs_rep${rep}_$G.csv \
    --n_trees 300 --threads 48 --seeds 1 --only "$ONLYDS" > $R/logs/libs_rep${rep}_$G.log 2>&1; log "$PHASE $G rep$rep libs rc=$?"
done; done; done
log "$PHASE DONE"; [ -z "${NO_STOP:-}" ] && sudo shutdown -h +${STOP_MIN:-40} "timing done"
