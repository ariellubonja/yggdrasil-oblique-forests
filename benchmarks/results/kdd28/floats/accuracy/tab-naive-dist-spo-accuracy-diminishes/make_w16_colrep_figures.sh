#!/bin/bash
# Bodies of the 6 W = 16 colrep floats (sec:column-replication-w16-r0-to-50pct), from the repo root after the select scripts. W = 1 lines
# since 2026-12-04 (NO_W1=1: 2026-12-03 bodies). Since 2026-12-08 cls / reg / trajectories read derived/hao_*_w16_r0_to_100pct (user grid
# r = 0..1 of 2026-12-07), the trunk floats derived_r0_to_100pct (2026-12-09). File names keep _r0_to_50pct (main.tex inputs them).
# Regression since 2026-12-09: where_spo_beats_aa_reg_w16@2 (no loan_default, float32 overflow divergence).
set -euo pipefail
E=benchmarks/results/kdd28/floats/accuracy/tab-naive-dist-spo-accuracy-diminishes/derived
T=benchmarks/results/kdd28/floats/appendix/fig-column-replication-w16-trunk/derived_r0_to_100pct
G=benchmarks/src/distributed_spo_gbt/paper/figures
w1() { [ -n "${NO_W1:-}" ] || echo "--w1_lines ${1:-}"; }  # mean panels: the w1_means.csv path; trajectories/pair coverage: a flag
C="--merged --profile kdd28_hao --eval_suite none --workers 16"
OVH=$([ -n "${NO_OVERHEAD:-}" ] || echo --overhead_axis)  # aggregate floats: top axis = extra storage (W - 1) r, since 2026-12-10
GAPA=colrep_prior_model_gain_w16_r30_40_50_75_100pct,colrep_column_correlation_w16_r30_40_50_75_100pct,colrep_prior_model_gain_w16_r30_40_50_75pct,colrep_column_correlation_w16_r30_40_50_75pct,colrep_w16_r75_100pct
X="--extra_arms colrep_prior_model_gain_w16_r0_to_25pct,colrep_column_correlation_w16_r0_to_25pct,$GAPA"
A="--r0_arm distacc_spo,colrep_w16_r0_to_25pct --dist_arm colrep_w16_r0_to_25pct,colrep_w16_r0_to_50pct,colrep_w4_to_w32_r0_to_100pct,distacc_spo,colrep_w16_r75_100pct --single_arms distacc_single_spo,cc18_spo"
D=$E/hao_cls_w16_r0_to_100pct
python3 $G/make_column_replication_fig.py $C $OVH --xmax 1 $A --csv $D/colrep.csv --r0_csv $D/r0.csv --single_csv $D/single.csv \
  --aa_means $D/single_means.csv $(w1 $D/w1_means.csv) --metric test_auc --clip 3 --top_ylim=-3,1 --suffix _w16_r0_to_50pct \
  --dataset_list where_spo_beats_aa_cls_w16@1 --extra_csv $D/placement.csv $X --legend_pos south \
  --extra_dataset_list where_spo_beats_aa_cls_placement_w16@3 --extra_seed_subset prostate=1
D=$E/hao_reg_w16_r0_to_100pct
python3 $G/make_column_replication_fig.py $C $OVH --xmax 1 $A --csv $D/colrep.csv --r0_csv $D/r0.csv --single_csv $D/single.csv \
  --aa_means $D/single_means.csv $(w1 $D/w1_means.csv) --metric test_rmse --relative --clip 6 --top_ylim=${REG_YLIM:--2,3} --spo_label_below \
  --suffix _w16_r0_to_50pct_regression --dataset_list where_spo_beats_aa_reg_w16@2 --extra_csv $D/placement.csv $X --legend_pos "north east"
python3 $G/make_column_replication_trajectories_fig.py --rmax 1 --suffix _w16_r0_to_50pct_trajectories --extra $(w1 | cut -d' ' -f1) \
  --dataset_list cls=where_spo_beats_aa_cls_w16@1,reg=where_spo_beats_aa_reg_w16@2 --extra_dataset_list cls=where_spo_beats_aa_cls_placement_w16@3 --extra_seed_subset prostate=1
python3 $G/make_column_replication_pair_coverage_fig.py --suffix _w16_pair_coverage $(w1 | cut -d' ' -f1)
python3 $G/make_column_replication_fig.py $C $OVH --xmax 1 --csv $T/colrep.csv --single_csv $T/single.csv --aa_means $T/single_means.csv \
  $(w1 $T/w1_means.csv) --metric test_auc --clip 3 --top_ylim=-3,2 --suffix _w16_r0_to_50pct_trunk \
  --dist_arm colrep_w16_r0_to_25pct,colrep_distacc_spo,colrep_w16_r0_to_50pct,distacc_spo,colrep_w16_r75_100pct --single_arms distacc_single_spo \
  --dataset_list trunk_table_selected@1 --r0_csv $T/r0.csv --r0_filter "" --r0_arm colrep_distacc_spo,distacc_spo \
  --extra_csv $T/placement.csv.gz --extra_arms colrep_prior_model_gain_w16_r0_to_50pct,colrep_column_correlation_w16_r0_to_50pct,colrep_w16_r75_100pct,colrep_prior_model_gain_w16_r75pct,colrep_column_correlation_w16_r75pct,colrep_prior_model_gain_w16_r75_100pct,colrep_column_correlation_w16_r75_100pct --legend_pos east
python3 $G/make_column_replication_trajectories_fig.py --trunk --rmax 1 --suffix _w16_r0_to_50pct_trunk_trajectories --extra $(w1 | cut -d' ' -f1) \
  --dataset_list cls=trunk_table_selected@1
