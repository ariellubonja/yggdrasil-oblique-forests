#!/bin/bash
# Identity check: new train_distributed_gbt (origin/main) at W = 4/8/16/32, arm distacc_spo, on 2 trunks of the 2026-11-30 run,
# seed 1, 5 folds. Must equal those runs' colrep r = 0 cells (old binary 5fc8f745) in test AUC and logloss.
R=~/results/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao; cd $R/code
python3 benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out $R/identity/seed1 --profile kdd28_hao \
 --eval_suite kdd28_trunk_generator_screen --bin_dir $R/bin --tab_folds ~/results/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao/data/folds34 \
 --tables distacc_stamped --single_axes= --dist_axes SPO --workers 4,8,16,32 --seed 1 --worker_threads 2 --single_threads 4 --max_weight 16 --cpus 60 \
 --only trunk_mix_n16000_f256_k16_auc90_rho0,trunk_shift_n4000_f1024_k64_auc90_rho0 --git $(cat $R/GIT) --machine c8i.metal-96xl-ondemand-smt-turbo \
 > $R/logs/identity.log 2>&1; echo "IDENTITY_EXIT $? $(date -u +%FT%TZ)" >> $R/logs/queue.log
