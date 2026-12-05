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
( python3 $T check-codes --suite kdd28_cc18_10fold --folds $CF --cat_columns $S/scale_cc18.json --only cylinder-bands --out $O/sderived/kdd28_cc18_10fold > $O/logs/scodes.log 2>&1 || { echo "STOP scodes" >> $O/logs/queue.log; exit 1; }
  python3 $T apply train_std_scale --suite kdd28_cc18_10fold --folds $CF --cat_columns $S/scale_cc18.json --only cylinder-bands --out $O/sderived/kdd28_cc18_10fold --jobs 8 > $O/logs/sapply.log 2>&1 || { echo "STOP sapply" >> $O/logs/queue.log; exit 1; }
  python3 $D --out $O/scaling --tables cathandling_cc18 --cat_folds cathandling_cc18=$CF --cat_columns $S/scale_cc18.json --derived_root $O/sderived \
    --only cylinder-bands --cpus 40 --profile kdd28_hao --seed 1 --single_threads 4 --cat_arms spo_ordinal,spo_trainstd --bin_dir bazel-bin/examples $G \
    >> $O/logs/scaling.log 2>&1 )
echo "ALL_DONE $(date -u +%FT%TZ)" >> $O/logs/queue.log
