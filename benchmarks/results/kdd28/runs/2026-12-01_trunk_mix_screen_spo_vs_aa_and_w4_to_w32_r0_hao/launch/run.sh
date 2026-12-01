#!/bin/bash
# PHASE=screen: single SPO (kdd28_hao) vs single AA (kdd28_ydf), 23 mixture trunks x 5 folds x seeds 1-5. Resumable.
# PHASE=dist ONLY=a,b: rule-F passers, SPO W = 4/8/16/32 (arm distacc_spo, = colrep r = 0) into the same kdd28_hao CSVs.
R=~/results/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao; cd $R/code
D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
C="--eval_suite kdd28_trunk_mix_screen --bin_dir $R/bin --tab_folds $R/data/folds --tables distacc_stamped --single_threads 4
 --worker_threads 2 --max_weight 16 --git $(cat $R/GIT) --machine c8i.metal-96xl-ondemand-smt-turbo ${ONLY:+--only $ONLY}"
for s in 1 2 3 4 5; do
  if [ "$PHASE" = screen ]; then
    python3 $D --out $R/cells/kdd28_hao/seed$s --profile kdd28_hao --single_axes SPO --dist_axes= --seed $s --cpus ${CPUS:-40} $C >> $R/logs/screen_hao_seed$s.log 2>&1 &
    python3 $D --out $R/cells/kdd28_ydf/seed$s --profile kdd28_ydf --single_axes AA --dist_axes= --seed $s --cpus ${CPUS:-40} $C >> $R/logs/screen_ydf_seed$s.log 2>&1 &
  else
    python3 $D --out $R/cells/kdd28_hao/seed$s --profile kdd28_hao --single_axes SPO --dist_axes SPO --workers 4,8,16,32 --seed $s --cpus ${CPUS:-90} $C >> $R/logs/dist_seed$s.log 2>&1 &
  fi
done; wait; echo "${PHASE}_EXIT $(date -u +%FT%TZ)" >> $R/logs/queue.log
