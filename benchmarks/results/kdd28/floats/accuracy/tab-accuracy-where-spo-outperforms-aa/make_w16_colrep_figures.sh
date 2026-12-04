#!/bin/bash
# Bodies of the W = 16 colrep floats of sec:column-replication-w16-r0-to-50pct. Run from the repo root, after the select scripts.
# No argument: single-machine baselines (the current floats). "w1": the same floats against SPO W = 1 and distributed AA
# (suffix _w1, user request 2026-12-04), from the derived w1_means.csv files.
set -euo pipefail
B=${1:-single}
E=benchmarks/results/kdd28/floats/accuracy/tab-accuracy-where-spo-outperforms-aa/derived
T=benchmarks/results/kdd28/floats/appendix/fig-column-replication-w16-trunk/derived
G=benchmarks/src/distributed_spo_gbt/paper/figures
S=""; [ "$B" = w1 ] && S=_w1
# w1: the longer "AA W=1" label and the higher regression AA line (+5.1 %) need room
[ "$B" = w1 ] && : "${CLS_LEGEND:=south left}" "${REG_YLIM:=-1,11}"
base() {  # derived dir -> baseline flags
  if [ "$B" = w1 ]; then echo "--w1_means $1/w1_means.csv"; else echo "--single_csv $1/single.csv --aa_means $1/single_means.csv"; fi; }
C="--merged --profile kdd28_hao --eval_suite none --workers 16 --xmax 0.5"
X="--extra_arms colrep_prior_model_gain_w16_r0_to_25pct,colrep_column_correlation_w16_r0_to_25pct"
A="--r0_arm distacc_spo,colrep_w16_r0_to_25pct --dist_arm colrep_w16_r0_to_25pct,colrep_w16_r0_to_50pct,colrep_w4_to_w32_r0_to_100pct,distacc_spo --single_arms distacc_single_spo,cc18_spo"
D=$E/hao_cls_w16_r0_to_50pct
python3 $G/make_column_replication_fig.py $C $A --csv $D/colrep.csv --r0_csv $D/r0.csv $(base $D) --metric test_auc --clip 3 \
  --top_ylim=${CLS_YLIM:--3,1} --suffix _w16_r0_to_50pct$S --dataset_list where_spo_beats_aa_cls_w16@1 --extra_csv $D/placement.csv $X \
  --legend_pos "${CLS_LEGEND:-south}" --extra_dataset_list where_spo_beats_aa_cls_placement_w16@1
D=$E/hao_reg_w16_r0_to_50pct
python3 $G/make_column_replication_fig.py $C $A --csv $D/colrep.csv --r0_csv $D/r0.csv $(base $D) --metric test_rmse --relative --clip 6 \
  --top_ylim=${REG_YLIM:--1,9} --spo_label_below --suffix _w16_r0_to_50pct_regression$S --dataset_list where_spo_beats_aa_reg_w16@1 \
  --extra_csv $D/placement.csv $X --legend_pos "north east"
python3 $G/make_column_replication_trajectories_fig.py --suffix _w16_r0_to_50pct_trajectories$S --baseline $B --extra \
  --dataset_list cls=where_spo_beats_aa_cls_w16@1,reg=where_spo_beats_aa_reg_w16@1 --extra_dataset_list cls=where_spo_beats_aa_cls_placement_w16@1
python3 $G/make_column_replication_pair_coverage_fig.py --suffix _w16_pair_coverage$S --baseline $B
python3 $G/make_column_replication_fig.py $C --csv $T/colrep.csv $(base $T) --metric test_auc --clip 3 --top_ylim=${TRUNK_YLIM:--3,2} \
  --suffix _w16_r0_to_50pct_trunk$S --dist_arm colrep_w16_r0_to_25pct,colrep_distacc_spo,colrep_w16_r0_to_50pct,distacc_spo \
  --single_arms distacc_single_spo --dataset_list trunk_table_selected@1 --r0_csv $T/r0.csv --r0_filter "" \
  --r0_arm colrep_distacc_spo,distacc_spo --extra_csv $T/placement.csv.gz \
  --extra_arms colrep_prior_model_gain_w16_r0_to_50pct,colrep_column_correlation_w16_r0_to_50pct --legend_pos east
python3 $G/make_column_replication_trajectories_fig.py --trunk --suffix _w16_r0_to_50pct_trunk_trajectories$S --baseline $B --extra \
  --dataset_list cls=trunk_table_selected@1
