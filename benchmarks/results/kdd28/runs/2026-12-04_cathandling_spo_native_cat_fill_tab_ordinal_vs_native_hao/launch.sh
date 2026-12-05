#!/bin/bash
# ariel-ydf-big-disc 2026-12-04: spo_native_cat for tab:ordinal-vs-native (every other arm exists).
# Repo ~/wt/main-20261204 @ origin/main 100a41f3. Excluded: adult, credit-approval, cylinder-bands, dresses-sales,
# hcdr_main (non-integer categorical codes), newsgroups_drift (invalid data), pascal_dna (dropped, user 2026-12-04).
set -u
O=~/results/2026-12-04_cathandling_spo_native_cat_fill_tab_ordinal_vs_native_hao; cd ~/wt/main-20261204
D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
CF="cathandling_multiclass=$HOME/results/2026-11-20_extra_datasets/folds"
CF="$CF,cathandling_cc18=$HOME/results/2026-11-03_ydf_defaults_rerun/data/cc18_10fold"
CF="$CF,cathandling_wide=$HOME/spo_vs_gbt/wide_folds"
CF="$CF,cathandling_wide_tall=$HOME/results/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/data/build/{dataset}/folds"
CF="$CF,cathandling_beyondarena=$HOME/results/2026-11-30_beyondarena_candidates_spo_vs_aa_hao/data/build/{dataset}/folds"
CF="$CF,cathandling_wide_real=$HOME/results/2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao/data/folds"
T=benchmarks/src/distributed_spo_gbt/params/transforms.py
ONLY=(kdd28_tabarena_multiclass=MIC,SDSS17,anneal,hiva_agnostic,splice,students_dropout_and_academic_success,website_phishing
      kdd28_cc18_10fold=electricity,ilpd,Internet-Advertisements,kr-vs-kp,nomao,PhishingWebsites,tic-tac-toe,bank-marketing,churn,credit-g
      kdd28_wide_datasets=christine,dota2
      kdd28_wide_tall_candidates=amex_last_statement,bnp_paribas,bosch,college_scorecard,ieee_cis_fraud,kdd98,springleaf
      kdd28_beyondarena_candidates=anes_voting_2026,consumer_complaints,covertype,home_credit_default_risk,hotel_booking_demand,kick,kickstarter,labour_inspection_compliance,lending_club
      kdd28_wide_real_candidates=jasmine,sylva_agnostic)
declare -A ROOT=([kdd28_tabarena_multiclass]=$HOME/results/2026-11-20_extra_datasets/folds
  [kdd28_cc18_10fold]=$HOME/results/2026-11-03_ydf_defaults_rerun/data/cc18_10fold [kdd28_wide_datasets]=$HOME/spo_vs_gbt/wide_folds
  [kdd28_wide_tall_candidates]="$HOME/results/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/data/build/{dataset}/folds"
  [kdd28_beyondarena_candidates]="$HOME/results/2026-11-30_beyondarena_candidates_spo_vs_aa_hao/data/build/{dataset}/folds"
  [kdd28_wide_real_candidates]=$HOME/results/2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao/data/folds)
for so in "${ONLY[@]}"; do  # code check only on the sets this run trains: spo_native_cat reads the suite folds as they are
  s=${so%%=*}
  python3 $T check-codes --suite $s --folds "${ROOT[$s]}" --only ${so#*=} --out $O/derived/$s > $O/codes_$s.log 2>&1 \
    || { echo "STOP check-codes $s" >> $O/driver.log; exit 1; }
done
python3 $D --out $O/run --bin_dir bazel-bin/examples \
  --tables cathandling_multiclass,cathandling_cc18,cathandling_wide,cathandling_wide_tall,cathandling_beyondarena,cathandling_wide_real \
  --cat_folds "$CF" --derived_root $O/derived --profile kdd28_hao --git 100a41f3 --machine "r8i.24xlarge ariel-ydf-big-disc" --cat_arms spo_native_cat \
  --exclude adult,credit-approval,cylinder-bands,dresses-sales,hcdr_main,newsgroups_drift,pascal_dna \
  --cpus 96 --single_threads 4 > $O/driver.log 2>&1
echo "ALL_DONE rc=$?" >> $O/driver.log
