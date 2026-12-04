#!/bin/bash
# Colrep W = 16 baselines on the 9 sets of where_spo_beats_aa_{cls,reg}_w16@1 without them: SPO W = 1 (kdd28_hao distacc_spo) and
# AA W = 4 (kdd28_ydf distacc_aa, AA is W-invariant), seeds 1-5. One driver per group x arm x seed. Resumable.
# RUN_GROUPS=a,b runs only those groups (prostate + wide-real started first, while the other folds were copied in).
# ONLY=ident: seed 1 W = 16 SPO on the wide-real sets, compared to the recorded f171a9eec46b cells (binary identity check).
R=~/results/2026-12-03_colrep_w16_baselines_spo_w1_aa_w4_9sets_seeds1to5_hao; cd $R/code; mkdir -p $R/logs
D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
WR=~/results/2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao/data/folds_cls; F=$R/data/folds
C="--bin_dir $R/bin --worker_threads 2 --single_threads 4 --max_weight 16 --git $(cat $R/GIT) --machine m8i.metal-96xl-ondemand-smt-turbo"
# group: suite table only folds cpus_spo cpus_aa mem_budget mem_per_copy mem_fixed
G=("wr_cls kdd28_wide_real_candidates distacc_stamped fabert,jasmine,madeline,robert $WR 10 40 0 0 0"
   "ba_cls kdd28_beyondarena_candidates distacc_stamped kick $F 2 8 0 0 0"
   "wt_prostate kdd28_wide_tall_candidates distacc_stamped prostate $F 10 40 70 7.5 6"
   "wt_toptag kdd28_wide_tall_candidates distacc_stamped top_tagging $F 2 8 40 20 12"
   "ba_reg kdd28_beyondarena_candidates reg_dist mercedes_benz_greener_manufacturing $F 2 8 0 0 0"
   "wt_reg kdd28_wide_tall_candidates reg_dist loan_default $F 10 40 40 4 3")
run() {  # group arm seed: arm spo_w1 | aa_w4 | ident_w16
  local g=$1 x=$2 s=$3; read -r n suite T only folds cs ca mb mc mf <<< "$4"
  case $x in spo_w1) p="--profile kdd28_hao --dist_axes SPO --workers 1 --cpus $cs";;
             aa_w4)  p="--profile kdd28_ydf --dist_axes AA --workers 4 --cpus $ca";;
             ident_w16) p="--profile kdd28_hao --dist_axes SPO --workers 16 --cpus 64";; esac
  python3 $D --out $R/$g/$x/seed$s --tables $T --single_axes= --eval_suite $suite --only $only --tab_folds $folds --seed $s $p \
    --mem_budget_gb $mb --mem_per_copy_gb $mc --mem_fixed_gb $mf --work_root /dev/shm/w/${g}_${x}_$s $C >> $R/logs/${g}_${x}_seed$s.log 2>&1
  echo "EXIT $g $x seed$s rc=$? $(date -u +%FT%TZ)" >> $R/logs/queue.log; }
if [ "$ONLY" = ident ]; then run wr_cls ident_w16 1 "${G[0]}"; exit; fi
for s in ${SEEDS:-1 2 3 4 5}; do for e in "${G[@]}"; do g=${e%% *}; [ -n "$RUN_GROUPS" ] && [[ ",$RUN_GROUPS," != *",$g,"* ]] && continue; for x in spo_w1 aa_w4; do run $g $x $s "$e" & done; done; done
wait; echo "ALL_EXIT $(date -u +%FT%TZ)" >> $R/logs/queue.log
