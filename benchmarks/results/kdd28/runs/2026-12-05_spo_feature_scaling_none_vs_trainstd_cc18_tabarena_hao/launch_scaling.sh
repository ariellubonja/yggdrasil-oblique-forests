#!/bin/bash
# ariel-ydf-1 2026-12-05: tab:spo-ordinal-feature-scaling rerun on current folds (categorical NaN = mode) through the
# harness: cathandling arms spo_ordinal (unscaled) and spo_trainstd (transforms.py train_std_scale), profile kdd28_hao,
# seed 1, 4 threads. Datasets = the 2026-11-21 probe's (34 CC18, 22 TabArena/TabReD), flat --cat_columns lists.
# Starts once the catfix SPAA and CC18 lanes are done (pre-launch review: they finish ~3 h, the box is free after).
set -u
O=~/results/2026-12-05_spo_feature_scaling_none_vs_trainstd_cc18_tabarena_hao; cd ~/wt/main-20261205; mkdir -p $O/logs
# started early (1-h review: box idle) # until [ "$(pgrep -fc '^python3 benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out /home/ubuntu/results/2026-12-05_categorical_nan_mode_fix_reruns/(spaa|cc18)/')" = 0 ]; do sleep 120; done
echo "START $(date -u +%FT%TZ)" >> $O/logs/queue.log
T=benchmarks/src/distributed_spo_gbt/params/transforms.py; D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
CF=$HOME/results/2026-11-03_ydf_defaults_rerun/data/cc18_10fold; TF=$HOME/spo_vs_gbt/folds
for x in "kdd28_cc18_10fold $CF $O/scale_cc18.json $O/derived/kdd28_cc18_10fold" "kdd28_tabarena33 $TF $O/scale_tabarena.json $O/derived_tabarena"; do
  set -- $x
  python3 $T check-codes --suite $1 --folds $2 --cat_columns $3 --out $4 > $O/logs/codes_$1.log 2>&1 || { echo "STOP codes $1" >> $O/logs/queue.log; exit 1; }
  python3 $T apply train_std_scale --suite $1 --folds $2 --cat_columns $3 --out $4 --jobs 32 > $O/logs/apply_$1.log 2>&1 || { echo "STOP apply $1" >> $O/logs/queue.log; exit 1; }
done
C="--profile kdd28_hao --seed 1 --single_threads 4 --cat_arms spo_ordinal,spo_trainstd --bin_dir bazel-bin/examples --git 02f477e5+params+transforms --machine c8i.96xlarge-ariel-ydf-1"
python3 $D --out $O/run --tables cathandling_cc18 --cat_folds cathandling_cc18=$CF --cat_columns $O/scale_cc18.json \
  --derived_root $O/derived --cpus 120 $C > $O/logs/driver_cc18.log 2>&1 &
python3 $D --out $O/run --tables cathandling --tab_folds $TF --cat_columns $O/scale_tabarena.json \
  --derived_root $O/derived_tabarena --cpus 120 $C > $O/logs/driver_tabarena.log 2>&1 &
wait
echo "ALL_DONE $(date -u +%FT%TZ)" >> $O/logs/queue.log
