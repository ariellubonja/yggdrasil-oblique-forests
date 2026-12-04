#!/bin/bash
# Peak-RAM probe for maps_routing_full before the r8i.24xlarge phase (+3 h review, 2026-12-03 22:30 UTC).
# Runs the mean_label SPO and AA cells' argv, samples VmHWM every 20 s, kills each once tree 1 is trained.
# Measurement only: no row, model kept in probe/ and deleted.
O=~/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao; P=$O/probe_maps_ram; mkdir -p $P; cd ~/wt/cat-aa-cat
D=/mnt/derived_tmp/kdd28_wide_tall_candidates/mean_label/maps_routing_full
C="bazel-bin/examples/train_oblique_forest --input_mode csv --train_csv $D/fold0_train.csv --test_csv $D/fold0_test.csv --label_col label --ensemble_method Boosting"
probe() {  # probe <name> <split args...>
  n=$1; shift
  $C "$@" --task regression --validation_set_ratio 0 --early_stopping NONE --num_threads 4 --seed 1 --model_out_dir $P/model_$n > $P/$n.log 2>&1 &
  pid=$!; t0=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    echo "$(( $(date +%s) - t0 )) $(grep -E "VmHWM|VmRSS" /proc/$pid/status 2>/dev/null | awk '{printf "%s %d GB ", $1, $2/1048576}')" >> $P/$n.mem
    grep -q "Train tree 1/" $P/$n.log && { sleep 20; grep VmHWM /proc/$pid/status >> $P/$n.mem; kill $pid; break; }
    sleep 20
  done
  echo "$n done: $(tail -1 $P/$n.mem)"
}
probe spo --feature_split_type=Oblique --num_trees 300 --numerical_split_type=Exact --num_projections_exponent 1 \
  --max_num_projections 1000 --projection_density_factor 1.5 &
probe aa --ydf_defaults "--feature_split_type=Axis Aligned" &
wait; rm -rf $P/model_*; echo PROBE_DONE
