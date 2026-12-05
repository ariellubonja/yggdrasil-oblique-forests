#!/bin/bash
# ariel-ydf-1 2026-12-05: cylinder-bands reruns after caliper became categorical (ordinal codes, NaN -> train mode, user
# decision 2026-12-05). Same argv as launch_catfix.sh (cc18 lane, cathandling) and launch_scaling.sh, --only cylinder-bands.
# Tree ~/wt/main-20261205 @ 02f477e5 (C++ == origin/main a85c0b7d) + the Python/params files of local 85a50988 + manifests.
set -u
O=/dev/shm/caliper; cd ~/wt/main-20261205; mkdir -p $O/logs
D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py; T=benchmarks/src/distributed_spo_gbt/params/transforms.py
G="--git 02f477e5+py85a50988 --machine c8i.96xlarge-ariel-ydf-1"
CF=$HOME/results/2026-11-03_ydf_defaults_rerun/data/cc18_10fold; S=$HOME/results/2026-12-05_caliper_inputs
C="--bin_dir bazel-bin/examples --single_threads 4 --worker_threads 2 --max_weight 16 $G"
for p in kdd28_ydf kdd28_hao; do for s in 1 2 3 4 5; do
  python3 $D --out $O/cc18/$p/seed$s --profile $p --seed $s --tables cc18 --cc18_10fold $CF --only cylinder-bands \
    --work_root /dev/shm/cw/cc18_${p}_$s --cpus 16 $C >> $O/logs/cc18_${p}_seed$s.log 2>&1 &
done; done
( python3 $T check-codes --suite kdd28_cc18_10fold --folds $CF --only cylinder-bands --out $O/derived/kdd28_cc18_10fold > $O/logs/codes.log 2>&1 || { echo "STOP codes" >> $O/logs/queue.log; exit 1; }
  for t in drop_categoricals mean_label mean_label_oof; do
    python3 $T apply $t --suite kdd28_cc18_10fold --folds $CF --only cylinder-bands --out $O/derived/kdd28_cc18_10fold --jobs 8 > $O/logs/apply_$t.log 2>&1 || { echo "STOP apply $t" >> $O/logs/queue.log; exit 1; }
  done
  python3 $D --out $O/cathandling --tables cathandling_cc18 --cat_folds cathandling_cc18=$CF --derived_root $O/derived --profile kdd28_hao \
    --cat_arms aa_dropped,aa_ordinal,aa_meanlabel,aa_meanlabel_oof,spo_dropped,spo_ordinal,spo_meanlabel,spo_meanlabel_oof,aa_native,spo_native_cat \
    --only cylinder-bands --cpus 40 --single_threads 4 --bin_dir bazel-bin/examples $G >> $O/logs/cathandling.log 2>&1 ) &
( python3 $T check-codes --suite kdd28_cc18_10fold --folds $CF --cat_columns $S/scale_cc18.json --only cylinder-bands --out $O/sderived/kdd28_cc18_10fold > $O/logs/scodes.log 2>&1 || { echo "STOP scodes" >> $O/logs/queue.log; exit 1; }
  python3 $T apply train_std_scale --suite kdd28_cc18_10fold --folds $CF --cat_columns $S/scale_cc18.json --only cylinder-bands --out $O/sderived/kdd28_cc18_10fold --jobs 8 > $O/logs/sapply.log 2>&1 || { echo "STOP sapply" >> $O/logs/queue.log; exit 1; }
  python3 $D --out $O/scaling --tables cathandling_cc18 --cat_folds cathandling_cc18=$CF --cat_columns $S/scale_cc18.json --derived_root $O/sderived \
    --only cylinder-bands --cpus 40 --profile kdd28_hao --seed 1 --single_threads 4 --cat_arms spo_ordinal,spo_trainstd --bin_dir bazel-bin/examples $G \
    >> $O/logs/scaling.log 2>&1 ) &
wait
echo "ALL_DONE $(date -u +%FT%TZ)" >> $O/logs/queue.log
