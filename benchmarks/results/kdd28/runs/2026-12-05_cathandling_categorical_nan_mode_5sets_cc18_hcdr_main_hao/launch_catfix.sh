#!/bin/bash
# ariel-ydf-1 2026-12-05: reruns on the categorical-NaN mode folds (user directive 2026-12-05). Mirrors the original
# scripts: runs/2026-11-20_ydf_seeds (run_ydf_seeds.sh), 2026-11-06_hao_seeds (run_hao_seeds.sh, run_hao_spaa_v3.sh),
# 2026-11-03_distacc + 2026-11-04_distacc_aaspo (seed 1 ydf incl. distacc_exact300), 2026-11-20_cc18_seeds, cathandling.
# Repo ~/wt/main-20261205 @ origin/main 02f477e5 + params files (eval_suites.json, evalsuite.py, params.py, 3 manifests).
set -u
O=~/results/2026-12-05_categorical_nan_mode_fix_reruns; cd ~/wt/main-20261205; mkdir -p $O/logs
D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
C="--bin_dir bazel-bin/examples --single_threads 4 --worker_threads 2 --max_weight 16 --git 02f477e5+params --machine c8i.96xlarge-ariel-ydf-1"
SPAA="--tab_folds $HOME/spo_vs_gbt/folds --only Diabetes130US,HR_Analytics_Job_Change_of_Data_Scientists"
WIDE="--tab_folds $HOME/spo_vs_gbt/wide_folds --eval_suite kdd28_wide_datasets --only hcdr_main"
CC18="--tables cc18 --cc18_10fold $HOME/results/2026-11-03_ydf_defaults_rerun/data/cc18_10fold --only adult,credit-approval,cylinder-bands,dresses-sales"
dist() {  # dist <lane> <profile> <seed> <folds/only flags> <cpus>
  local T="--tables distacc,distacc_aaspo" AX=()
  [ $2 = kdd28_ydf ] && [ $3 = 1 ] && T="--tables distacc,distacc_aaspo,distacc_exact300"
  [ $2 = kdd28_hao ] && [ $3 = 1 ] && AX=(--single_axes "" --dist_axes SPO)  # seed-1 reuse rule of run_hao_seeds.sh
  python3 $D --out $O/$1/$2/seed$3 --profile $2 --seed $3 $T "${AX[@]}" $4 --work_root /dev/shm/catfix/$1_$2_$3 \
    --cpus $5 $C >> $O/logs/$1_$2_seed$3.log 2>&1
}
for p in kdd28_ydf kdd28_hao; do for s in 1 2 3 4 5; do
  dist spaa $p $s "$SPAA" 12 &
  # wide block: kdd28_ydf seed 1 only (as the table), kdd28_hao seeds 1-5. Pre-launch review: ydf seed 1 lane at 200 slots
  if [ $p = kdd28_hao ]; then dist wide $p $s "$WIDE" 18 & elif [ $s = 1 ]; then dist wide $p $s "$WIDE" 200 & fi
  python3 $D --out $O/cc18/$p/seed$s --profile $p --seed $s $CC18 --work_root /dev/shm/catfix/cc18_${p}_$s --cpus 4 $C \
    >> $O/logs/cc18_${p}_seed$s.log 2>&1 &
done; done
# tab:ordinal-vs-native: the 5 sets, 10 arms, kdd28_hao seed 1 (as runs/2026-12-03 + 2026-12-04)
T=benchmarks/src/distributed_spo_gbt/params/transforms.py
CF=$HOME/results/2026-11-03_ydf_defaults_rerun/data/cc18_10fold; WF=$HOME/spo_vs_gbt/wide_folds
( for sfo in kdd28_cc18_10fold=$CF=adult,credit-approval,cylinder-bands,dresses-sales kdd28_wide_datasets=$WF=hcdr_main; do
    s=${sfo%%=*}; r=${sfo#*=}; only=${r#*=}; r=${r%%=*}
    python3 $T check-codes --suite $s --folds $r --only $only --out $O/derived/$s > $O/logs/codes_$s.log 2>&1 || { echo "STOP codes $s" >> $O/logs/cathandling.log; exit 1; }
    for t in drop_categoricals mean_label mean_label_oof; do
      python3 $T apply $t --suite $s --folds $r --only $only --out $O/derived/$s --jobs 8 > $O/logs/apply_${s}_$t.log 2>&1 || { echo "STOP apply $s $t" >> $O/logs/cathandling.log; exit 1; }
    done
  done
  python3 $D --out $O/cathandling --tables cathandling_cc18,cathandling_wide --cat_folds "cathandling_cc18=$CF,cathandling_wide=$WF" \
    --derived_root $O/derived --profile kdd28_hao --cat_arms aa_dropped,aa_ordinal,aa_meanlabel,aa_meanlabel_oof,spo_dropped,spo_ordinal,spo_meanlabel,spo_meanlabel_oof,aa_native,spo_native_cat \
    --only adult,credit-approval,cylinder-bands,dresses-sales,hcdr_main --cpus 40 --single_threads 4 --bin_dir bazel-bin/examples \
    --git 02f477e5+params --machine c8i.96xlarge-ariel-ydf-1 >> $O/logs/cathandling.log 2>&1 ) &
wait
echo "ALL_DONE $(date -u +%FT%TZ)" >> $O/logs/queue.log
