#!/bin/bash
# Wide-tall phase 1 on ariel-ydf-big-disc (r8i.48xlarge), 2026-12-03, repo ~/wt/cat-aa-cat @ origin/main 5cd30470.
# Transforms (one process per transform: quick sets, then the 3 _full sets) into the temp volume /mnt/derived_tmp,
# then the 9 quick sets x 10 arms. The 3 _full sets run in phase 2 on r8i.24xlarge. Not run: newsgroups_drift
# (invalid data), pascal_dna (on hold), as in runs/2026-11-23_wide_tall_candidates_spo_vs_aa_hao.
set -u
O=~/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao; DR=/mnt/derived_tmp; S=kdd28_wide_tall_candidates
F="$HOME/results/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/data/build/{dataset}/folds"
QUICK=allstate_claims,amex_last_statement,bnp_paribas,bosch,college_scorecard,ieee_cis_fraud,kdd98,loan_default,springleaf
FULL=cooking_time_full,delivery_eta_full,maps_routing_full
cd ~/wt/cat-aa-cat; T=benchmarks/src/distributed_spo_gbt/params/transforms.py
mkdir -p $DR/$S; cp $O/derived/$S/codes_check.json $DR/$S/
for t in drop_categoricals mean_label mean_label_oof; do
  ( python3 $T apply $t --suite $S --folds "$F" --out $DR/$S --only $QUICK --jobs 24 > $O/apply_wt_quick_$t.log 2>&1
    echo "quick $t rc=$?" >> $O/apply_wt.status
    python3 $T apply $t --suite $S --folds "$F" --out $DR/$S --only $FULL --jobs 3 > $O/apply_wt_full_$t.log 2>&1
    echo "full $t rc=$?" >> $O/apply_wt.status ) &
done
until [ "$(grep -c '^quick' $O/apply_wt.status 2>/dev/null)" = 3 ]; do sleep 30; done
grep -q '^quick.*rc=[1-9]' $O/apply_wt.status && { echo "STOP: a quick-set transform failed"; wait; exit 1; }
ARMS=aa_dropped,aa_ordinal,aa_meanlabel,aa_meanlabel_oof,spo_dropped,spo_ordinal,spo_meanlabel,spo_meanlabel_oof,aa_native,spo_ordinal_aa_cat
python3 benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out $O/run --bin_dir bazel-bin/examples \
  --tables cathandling_wide_tall,cathandling_wide_tall_reg --cat_folds "cathandling_wide_tall=$F,cathandling_wide_tall_reg=$F" \
  --derived_root $DR --profile kdd28_hao --git 5cd30470 --machine "r8i.48xlarge ariel-ydf-big-disc" --cat_arms $ARMS \
  --only $QUICK --cpus 184 --single_threads 4 > $O/driver_wide_tall_quick.log 2>&1
echo "QUICK_DONE rc=$?"
wait; echo "PHASE1_DONE"; cat $O/apply_wt.status
