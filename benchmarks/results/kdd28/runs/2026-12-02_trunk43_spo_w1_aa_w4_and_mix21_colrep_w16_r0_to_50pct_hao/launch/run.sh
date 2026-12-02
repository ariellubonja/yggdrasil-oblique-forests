#!/bin/bash
# 43 trunks of dataset list trunk_table_selected@1, seeds 1-5, 5 folds: SPO W = 1 (kdd28_hao distacc_spo) and AA W = 4
# (kdd28_ydf distacc_aa, AA test AUC is W-invariant), plus W = 16 random colrep r = 0.01..0.5 (kdd28_hao.colrep_w16_r0_to_50pct)
# on the 21 mixture-screen trunks (the 22 trunk-screen ones have it). One driver per seed x member suite x arm. Resumable.
# ONLY=colrep runs only the colrep drivers (16:12 EST restart at CPUS_C=160: 72 left the 100k cells at ~11 h).
# SEEDS="4 5" ONLY=colrep on ariel-ydf-5 (m8i.96xlarge shard, 2026-12-02 17:45Z): seeds 4-5 moved there with their done cells.
R=~/results/2026-12-02_trunk43_spo_w1_aa_w4_and_mix21_colrep_w16_r0_to_50pct_hao; cd $R/code
D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
declare -A FOLDS=([kdd28_trunk_generator_screen]=$HOME/results/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao/data/folds34
                  [kdd28_trunk_mix_screen]=$HOME/results/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao/data/folds)
declare -A SHORT=([kdd28_trunk_generator_screen]=trunk_screen [kdd28_trunk_mix_screen]=mix_screen)
# Seed 1 also reruns r = 0 (= 16:SPO of the 2026-12-01 run, c8i) on 2 trunks x 5 folds: cross-machine identity check.
R0=([1]="--colrep_r0 $(for d in trunk_mix_n16000_f256_k64_auc90_rho0 trunk_mix_n100000_f512_k64_auc90_rho0; do for k in 0 1 2 3 4; do printf %s:%s, $d $k; done; done | sed 's/,$//')")
C="--dataset_list trunk_table_selected@1 --bin_dir $R/bin --worker_threads 2 --single_threads 4 --max_weight 16 --git $(cat $R/GIT)
 --machine m8i.metal-96xl-ondemand-smt-turbo --mem_budget_gb 1300 --mem_per_copy_gb 0.7 --mem_fixed_gb 3"
for s in ${SEEDS:-1 2 3 4 5}; do for S in kdd28_trunk_generator_screen kdd28_trunk_mix_screen; do
  E="$C --eval_suite $S --tab_folds ${FOLDS[$S]} --seed $s"; O=$R/cells/${SHORT[$S]}
  [ "$ONLY" = colrep ] || python3 $D --out $O/kdd28_hao_w1/seed$s --profile kdd28_hao --tables distacc_stamped --single_axes= --dist_axes SPO --workers 1 --cpus ${CPUS_A:-12} $E >> $R/logs/w1_${SHORT[$S]}_seed$s.log 2>&1 &
  [ "$ONLY" = colrep ] || python3 $D --out $O/kdd28_ydf_aa_w4/seed$s --profile kdd28_ydf --tables distacc_stamped --single_axes= --dist_axes AA --workers 4 --cpus ${CPUS_A:-12} $E >> $R/logs/aa_${SHORT[$S]}_seed$s.log 2>&1 &
  [ $S = kdd28_trunk_mix_screen ] && python3 $D --out $O/kdd28_hao_colrep_w16/seed$s --profile kdd28_hao --tables colrep_distacc_stamped --colrep_grid w16_r0_to_50pct ${R0[$s]} --cpus ${CPUS_C:-72} $E >> $R/logs/colrep_seed$s.log 2>&1 &
done; done; wait; echo "ALL_EXIT $(date -u +%FT%TZ)" >> $R/logs/queue.log
