#!/usr/bin/env bash
# queue.sh <dataset...>: datasets outer, depth, then Exact and both binners through dynamic_histogram_threshold_sweep.sh.
set -uo pipefail
RD=~/tau_depth; WT=~/wt/tau_depth; source $RD/cells.sh; cd $WT
mkdir -p ~/spo_vs_gbt; exec 9>~/spo_vs_gbt/run_all.lock || exit 1; flock 9; echo "lock $(date -u +%FT%TZ)"
OUT=benchmarks/results/runtime/dynamic_histogram_breakeven; mkdir -p $OUT
for ds in "$@"; do for d in $DEPTHS; do
  e=$OUT/dynamic_threshold_sweep_natural_${ds}_exact_depth$d
  if ! grep -q '^"' $e.csv 2>/dev/null; then
    cmd="$BIN --input_mode csv --train_csv ${CSV[$ds]} --label_col ${LABEL[$ds]} --num_trees=240 --tree_depth $d $SPAA --numerical_split_type Exact"
    { echo "$cmd"; $cmd; } > $e.log 2>&1
    s=$(grep -o 'Training block took: [0-9.e+]*' $e.log | tail -1 | awk '{print $4}')
    [ -n "$s" ] && printf 'dataset,depth,split,num_trees,train_s\n"%s",%s,Exact,240,%s\n' "$(basename ${CSV[$ds]} .csv)" $d $s > $e.csv || echo "CELL_FAIL $ds depth $d Exact"
    echo "$(date -u +%FT%TZ) $ds d$d Exact ${s:-FAIL}"
  fi
  for b in 64:avx2 256:avx512; do
    sfx=natural_${ds}_${b#*:}_${b%:*}_depth$d; c=$OUT/dynamic_threshold_sweep_$sfx.csv
    # Only thresholds without a timed 240-tree row in any earlier part are run. A resumed part gets its own file.
    M=$(for t in $TAUS; do grep -qsE "^\"[^\"]*\",$t,240,[0-9.]+," $OUT/dynamic_threshold_sweep_$sfx.csv $OUT/dynamic_threshold_sweep_${sfx}_resume*.csv || echo $t; done); M=$(echo $M)
    [ -z "$M" ] && continue
    [ -e $c ] && { sfx+=_resume$(date +%s); c=$OUT/dynamic_threshold_sweep_$sfx.csv; }
    EXTRA_TRAIN_ARGS="--tree_depth $d $SPAA --numerical_split_type \"Dynamic Random Histogram\" --histogram_num_bins ${b%:*}" \
    DYNAMIC_SPLIT_THRESHOLDS_OVERRIDE="$M" CSV_DATASETS_OVERRIDE="${CSV[$ds]}|${LABEL[$ds]}" TRUNK_DATASETS_OVERRIDE="" \
      bash benchmarks/src/dynamic_histogram_threshold_sweep.sh $sfx > $RD/$sfx.out 2>&1
    echo "$(date -u +%FT%TZ) $ds d$d ${b#*:} rows $(grep -c '^"' $c) of $(wc -w <<<"$M") bad $(grep '^"' $c | grep -c 'N/A,N/A')"
  done
done; done
echo "QUEUE_DONE $(date -u +%FT%TZ)"
sudo shutdown -h +30   # stops the box, results stay on its disk
