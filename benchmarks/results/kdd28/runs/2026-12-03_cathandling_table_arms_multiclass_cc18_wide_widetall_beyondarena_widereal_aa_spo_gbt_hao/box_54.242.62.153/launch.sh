#!/bin/bash
# ariel-ydf-1, 2026-12-03: all missing tab:ordinal-vs-native cells (no spo_native_cat), ~/wt/cat-aa-cat @ origin/main 97699933
# A: SPAA eval, new arm only (the other 10 arms exist: runs/2026-11-29_categorical_handling_*). B: CC18, wide, multiclass, regression, 10 arms.
# Excluded (codes_check: non-integer categorical codes on their older folds): adult, credit-approval, cylinder-bands, dresses-sales, hcdr_main
O=/home/ubuntu/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao; cd ~/wt/cat-aa-cat; D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
until grep -q APPLY_DONE $O/apply_transforms.log; do sleep 30; done
grep -q "rc=[1-9]" $O/apply_transforms.log && { echo "STOP: a transform failed"; exit 1; }
ARMS=aa_dropped,aa_ordinal,aa_meanlabel,aa_meanlabel_oof,spo_dropped,spo_ordinal,spo_meanlabel,spo_meanlabel_oof,aa_native,spo_ordinal_aa_cat
python3 $D --out $O/run --bin_dir bazel-bin/examples --tables cathandling --tab_folds $HOME/spo_vs_gbt/folds --derived_root $O/derived \
  --profile kdd28_hao --git 97699933 --machine "c8i.96xlarge ariel-ydf-1" --cat_arms spo_ordinal_aa_cat --cpus 64 --single_threads 4 > $O/driver_spaa_eval_new_arm.log 2>&1 &
python3 $D --out $O/run --bin_dir bazel-bin/examples --tables cathandling_cc18,cathandling_wide,cathandling_multiclass,cathandling_reg \
  --cat_folds cathandling_cc18=$HOME/results/2026-11-03_ydf_defaults_rerun/data/cc18_10fold,cathandling_wide=$HOME/spo_vs_gbt/wide_folds,cathandling_multiclass=$HOME/results/2026-11-20_extra_datasets/folds,cathandling_reg=$HOME/results/2026-11-20_extra_datasets/folds \
  --derived_root $O/derived --profile kdd28_hao --git 97699933 --machine "c8i.96xlarge ariel-ydf-1" --cat_arms $ARMS --exclude adult,credit-approval,cylinder-bands,dresses-sales,hcdr_main \
  --cpus 320 --single_threads 4 > $O/driver_cc18_wide_multiclass_reg.log 2>&1 &
wait; echo ALL_DONE
