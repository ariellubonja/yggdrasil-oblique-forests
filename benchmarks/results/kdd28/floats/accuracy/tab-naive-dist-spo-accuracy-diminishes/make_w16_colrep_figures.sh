#!/bin/bash
# Bodies of the 6 W = 16 colrep floats of sec:column-replication-w16-r0-to-50pct. Run from the repo root, after the select scripts.
# Since 2026-12-04 (user request) each also draws SPO W = 1 and distributed AA lines next to the single-machine ones, from the
# derived w1_means.csv files. NO_W1=1 rebuilds the 2026-12-03 bodies byte-identically.
set -euo pipefail
E=benchmarks/results/kdd28/floats/accuracy/tab-naive-dist-spo-accuracy-diminishes/derived
T=benchmarks/results/kdd28/floats/appendix/fig-column-replication-w16-trunk/derived
G=benchmarks/src/distributed_spo_gbt/paper/figures
w1() { [ -n "${NO_W1:-}" ] || echo "--w1_lines ${1:-}"; }  # mean panels: the w1_means.csv path; trajectories/pair coverage: a flag
C="--merged --profile kdd28_hao --eval_suite none --workers 16 --xmax 0.5"
X="--extra_arms colrep_prior_model_gain_w16_r0_to_25pct,colrep_column_correlation_w16_r0_to_25pct"
A="--r0_arm distacc_spo,colrep_w16_r0_to_25pct --dist_arm colrep_w16_r0_to_25pct,colrep_w16_r0_to_50pct,colrep_w4_to_w32_r0_to_100pct,distacc_spo --single_arms distacc_single_spo,cc18_spo"
D=$E/hao_cls_w16_r0_to_50pct
python3 $G/make_column_replication_fig.py $C $A --csv $D/colrep.csv --r0_csv $D/r0.csv --single_csv $D/single.csv \
  --aa_means $D/single_means.csv $(w1 $D/w1_means.csv) --metric test_auc --clip 3 --top_ylim=-3,1 --suffix _w16_r0_to_50pct \
  --dataset_list where_spo_beats_aa_cls_w16@1 --extra_csv $D/placement.csv $X --legend_pos south \
  --extra_dataset_list where_spo_beats_aa_cls_placement_w16@1
D=$E/hao_reg_w16_r0_to_50pct
python3 $G/make_column_replication_fig.py $C $A --csv $D/colrep.csv --r0_csv $D/r0.csv --single_csv $D/single.csv \
  --aa_means $D/single_means.csv $(w1 $D/w1_means.csv) --metric test_rmse --relative --clip 6 --top_ylim=${REG_YLIM:--1,9} --spo_label_below \
  --suffix _w16_r0_to_50pct_regression --dataset_list where_spo_beats_aa_reg_w16@1 --extra_csv $D/placement.csv $X --legend_pos "north east"
python3 $G/make_column_replication_trajectories_fig.py --suffix _w16_r0_to_50pct_trajectories --extra $(w1 | cut -d' ' -f1) \
  --dataset_list cls=where_spo_beats_aa_cls_w16@1,reg=where_spo_beats_aa_reg_w16@1 --extra_dataset_list cls=where_spo_beats_aa_cls_placement_w16@1
python3 $G/make_column_replication_pair_coverage_fig.py --suffix _w16_pair_coverage $(w1 | cut -d' ' -f1)
python3 $G/make_column_replication_fig.py $C --csv $T/colrep.csv --single_csv $T/single.csv --aa_means $T/single_means.csv \
  $(w1 $T/w1_means.csv) --metric test_auc --clip 3 --top_ylim=-3,2 --suffix _w16_r0_to_50pct_trunk \
  --dist_arm colrep_w16_r0_to_25pct,colrep_distacc_spo,colrep_w16_r0_to_50pct,distacc_spo --single_arms distacc_single_spo \
  --dataset_list trunk_table_selected@1 --r0_csv $T/r0.csv --r0_filter "" --r0_arm colrep_distacc_spo,distacc_spo \
  --extra_csv $T/placement.csv.gz --extra_arms colrep_prior_model_gain_w16_r0_to_50pct,colrep_column_correlation_w16_r0_to_50pct --legend_pos east
python3 $G/make_column_replication_trajectories_fig.py --trunk --suffix _w16_r0_to_50pct_trunk_trajectories --extra $(w1 | cut -d' ' -f1) \
  --dataset_list cls=trunk_table_selected@1
