#!/bin/bash
# Driver B (4 mean-label arms, 9 quick wide-tall sets) at --cpus 96, after the +1 h efficiency review (19:35 UTC):
# replaces wide_tall_quick_split.sh step B (64 slots), whose waiter is blocked by two extra status lines.
O=/home/ubuntu/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao; DR=/mnt/derived_tmp; F="$HOME/results/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/data/build/{dataset}/folds"
QUICK=allstate_claims,amex_last_statement,bnp_paribas,bosch,college_scorecard,ieee_cis_fraud,kdd98,loan_default,springleaf
until grep -qE "^quick mean_label_oof rc=" $O/apply_wt.status; do sleep 30; done
grep -qE "^quick mean_label_oof rc=0$" $O/apply_wt.status || { echo "STOP: quick mean_label_oof failed"; exit 1; }
cd ~/wt/cat-aa-cat; python3 benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out $O/run --bin_dir bazel-bin/examples   --tables cathandling_wide_tall,cathandling_wide_tall_reg --cat_folds "cathandling_wide_tall=$F,cathandling_wide_tall_reg=$F" --derived_root $DR   --profile kdd28_hao --git 5cd30470 --machine "r8i.48xlarge ariel-ydf-big-disc" --cat_arms aa_meanlabel,spo_meanlabel,aa_meanlabel_oof,spo_meanlabel_oof   --only $QUICK --cpus 96 --single_threads 4 > $O/driver_wide_tall_quick_B.log 2>&1
echo "B rc=$?"
