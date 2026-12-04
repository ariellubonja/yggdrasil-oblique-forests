#!/bin/bash
# Wide-tall quick sets, split drivers (2026-12-03 18:55 UTC, after the +20 min efficiency review): phase 1's own
# driver step is disabled (a "quick handover rc=9" line in apply_wt.status makes it exit after its transforms).
# Driver A starts now on the 6 arms that need no pending transform. Driver B runs the 4 mean-label arms once all three
# quick transforms are in. The arm sets are disjoint, so the two drivers never run the same cell.
set -u
O=~/results/2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao; DR=/mnt/derived_tmp
F="$HOME/results/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/data/build/{dataset}/folds"
QUICK=allstate_claims,amex_last_statement,bnp_paribas,bosch,college_scorecard,ieee_cis_fraud,kdd98,loan_default,springleaf
cd ~/wt/cat-aa-cat; D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
run() {  # run <log> <arms> <cpus>
  python3 $D --out $O/run --bin_dir bazel-bin/examples --tables cathandling_wide_tall,cathandling_wide_tall_reg \
    --cat_folds "cathandling_wide_tall=$F,cathandling_wide_tall_reg=$F" --derived_root $DR --profile kdd28_hao --git 5cd30470 \
    --machine "r8i.48xlarge ariel-ydf-big-disc" --cat_arms $2 --only $QUICK --cpus $3 --single_threads 4 > $O/$1 2>&1
  echo "$1 rc=$?"
}
run driver_wide_tall_quick_A.log aa_dropped,spo_dropped,aa_ordinal,spo_ordinal,aa_native,spo_ordinal_aa_cat 120 &
until [ "$(grep -cE '^quick (drop_categoricals|mean_label|mean_label_oof) rc=' $O/apply_wt.status)" = 3 ]; do sleep 30; done
grep -qE '^quick (drop_categoricals|mean_label|mean_label_oof) rc=[1-9]' $O/apply_wt.status && { echo "STOP: a quick transform failed"; wait; exit 1; }
run driver_wide_tall_quick_B.log aa_meanlabel,spo_meanlabel,aa_meanlabel_oof,spo_meanlabel_oof 64 &
wait; echo QUICK_DONE
