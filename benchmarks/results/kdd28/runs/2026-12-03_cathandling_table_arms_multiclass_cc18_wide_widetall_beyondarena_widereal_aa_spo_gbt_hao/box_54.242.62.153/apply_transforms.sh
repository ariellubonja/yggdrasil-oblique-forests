#!/bin/bash
# transforms.py apply per suite and transform on ariel-ydf-1 (2026-12-03, ~/wt/cat-aa-cat @ 97699933)
cd ~/wt/cat-aa-cat; T=benchmarks/src/distributed_spo_gbt/params/transforms.py; D=/home/ubuntu/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao/derived
for p in kdd28_cc18_10fold=$HOME/results/2026-11-03_ydf_defaults_rerun/data/cc18_10fold kdd28_wide_datasets=$HOME/spo_vs_gbt/wide_folds kdd28_tabarena_multiclass=$HOME/results/2026-11-20_extra_datasets/folds kdd28_regression=$HOME/results/2026-11-20_extra_datasets/folds; do
  s=${p%%=*}; r=${p#*=}
  for t in drop_categoricals mean_label mean_label_oof; do
    python3 $T apply $t --suite $s --folds $r --out $D/$s --jobs 32 > /home/ubuntu/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao/apply_${s}_$t.log 2>&1; echo "$s $t rc=$?"
  done
done
echo APPLY_DONE
