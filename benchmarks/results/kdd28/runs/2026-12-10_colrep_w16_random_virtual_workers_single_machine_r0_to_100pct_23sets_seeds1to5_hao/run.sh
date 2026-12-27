#!/bin/bash
# Single-machine virtual workers (kdd28_hao.colrep_vw_w16_r0_to_100pct): W = 16, r = 0..1, seeds 1-5, on the 23 W = 16 colrep sets
# of the 2026-12-07 gap run except prostate, top_tagging, loan_default. Reference: the distributed random colrep cells.
# Usage: run.sh <lane: eps|small>. Resumable (drivers skip rc = 0 cells).
set -o pipefail
R=~/results/2026-12-10_colrep_w16_random_virtual_workers_single_machine_r0_to_100pct_23sets_seeds1to5_hao
G=~/results/2026-12-07_colrep_w16_gap_points_r30_40_50_75_100pct_random_and_placement_25sets_no_prostate_seeds1to5_hao/data
WR=~/results/2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao/data/folds_cls
BA=~/results/2026-12-04_spo_w4_w8_w32_and_w1_aa_fill_beyondarena_wide_tall_7sets_seeds1to5_hao/data/folds
cd $R/code; mkdir -p $R/logs
D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py; GIT=$(cat $R/GIT); M=$(cat $R/MACHINE)
q() { echo "$* $(date -u +%FT%TZ)" >> $R/logs/queue.log; }
grp() {  # group -> DA (data args), ONLY, SUITE, T (table)
  case $1 in
    spaa) DA=(--tab_folds $G/spaa_folds); ONLY=credit-g,hazelnut-spread-contaminant-detection,homecredit-default,jm1,Marketing_Campaign,polish_companies_bankruptcy,qsar-biodeg; SUITE=kdd28_tabarena33; T=colrep_vw_distacc ;;
    phil) DA=(--tab_folds $G/wide_folds); ONLY=philippine; SUITE=kdd28_wide_datasets; T=colrep_vw_distacc ;;
    eps)  DA=(--tab_folds $G/wide_folds); ONLY=epsilon; SUITE=kdd28_wide_datasets; T=colrep_vw_distacc ;;
    cc18) DA=(--cc18_10fold $G/cc18_10fold); ONLY=churn,climate-model-simulation-crashes,kc1,madelon,ozone-level-8hr,pc3,pc4; SUITE=kdd28_cc18_10fold; T=colrep_vw_cc18 ;;
    reg)  DA=(--tab_folds ~/results/2026-11-20_extra_datasets/folds_reg); ONLY=superconductivity; SUITE=kdd28_regression; T=colrep_vw_reg ;;
    wr)   DA=(--tab_folds $WR); ONLY=madeline,jasmine,fabert,robert; SUITE=kdd28_wide_real_candidates; T=colrep_vw_distacc ;;
    ba_cls) DA=(--tab_folds $BA); ONLY=kick; SUITE=kdd28_beyondarena_candidates; T=colrep_vw_distacc ;;
    ba_reg) DA=(--tab_folds $BA); ONLY=mercedes_benz_greener_manufacturing; SUITE=kdd28_beyondarena_candidates; T=colrep_vw_reg ;;
  esac
}
vw() {  # group seed cpus
  local g=$1 s=$2 c=$3; grp $g
  python3 $D --out $R/$g/seed$s --tables $T --seed $s "${DA[@]}" --profile kdd28_hao --eval_suite $SUITE --only $ONLY \
    --colrep_grid w16_r0_to_100pct --bin_dir $R/bin --single_threads 4 --git $GIT --machine $M --cpus $c >> $R/logs/${g}_seed$s.log 2>&1
  local rc=$?; q "EXIT $g seed$s rc=$rc"
}
case $1 in
  eps)   for s in 1 2 3 4 5; do vw eps $s 68 & done; wait ;;
  small) for g in wr spaa cc18 phil reg ba_cls ba_reg; do  # 12 slots per seed while > 8 eps cells run, 72 after (+20 min review)
           c=72; [ "$(pgrep -fc 'train_oblique_forest.*/epsilon/')" -gt 8 ] && c=12; q "GROUP_START $g cpus=$c"
           for s in 1 2 3 4 5; do vw $g $s $c & done; wait; q "GROUP_DONE $g"; done ;;
esac
q "PIPELINE_EXIT $1"
