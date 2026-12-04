#!/bin/bash
# check-codes per suite on ariel-ydf-1 (run 2026-12-03, repo ~/wt/cat-aa-cat @ origin/main 97699933)
cd ~/wt/cat-aa-cat; T=benchmarks/src/distributed_spo_gbt/params/transforms.py; D=/home/ubuntu/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao/derived
python3 $T check-codes --suite kdd28_tabarena33 --folds ~/spo_vs_gbt/folds --out $D > /home/ubuntu/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao/codes_kdd28_tabarena33.log 2>&1; echo kdd28_tabarena33 rc=$?
for p in kdd28_cc18_10fold=$HOME/results/2026-11-03_ydf_defaults_rerun/data/cc18_10fold kdd28_wide_datasets=$HOME/spo_vs_gbt/wide_folds kdd28_tabarena_multiclass=$HOME/results/2026-11-20_extra_datasets/folds kdd28_regression=$HOME/results/2026-11-20_extra_datasets/folds; do
  s=${p%%=*}; r=${p#*=}; python3 $T check-codes --suite $s --folds $r --out $D/$s > /home/ubuntu/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao/codes_$s.log 2>&1; echo $s rc=$?
done
