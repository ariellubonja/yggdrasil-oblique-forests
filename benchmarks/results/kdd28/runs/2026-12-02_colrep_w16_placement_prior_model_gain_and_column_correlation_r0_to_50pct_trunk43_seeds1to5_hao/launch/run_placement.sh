#!/bin/bash
# Placement arms prior_model_gain + column_correlation at W = 16, r = 0.01..0.5 (profiles colrep_<strategy>_w16_r0_to_50pct) on the
# 43 trunks of trunk_table_selected@1 (user 2026-12-02). Per group and seed: r = 0 priors with owner dumps (run_prior_r0.py),
# make_placement.py per dump, then the driver's colrep_placement table. Resumable. Copy of the trunk34 run's run_placement.sh.
# Usage: run_placement.sh <trunk|mix> "<seeds>" <cpus> <prior jobs>
set -o pipefail
g=$1 S=$2
R=~/results/2026-12-02_colrep_w16_placement_prior_model_gain_and_column_correlation_r0_to_50pct_trunk43_seeds1to5_hao
C=$R/code; B=$R/bin; P=$R/placement; cd $C
mkdir -p $R/logs $P
D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
GIT=$(cat $R/GIT); M=$(cat $R/MACHINE); LIST=trunk_table_selected@1
ONLY=$(python3 -c "import json;print(','.join(json.load(open('benchmarks/src/distributed_spo_gbt/params/dataset_lists.json'))['trunk_table_selected']['versions']['1']['parts']['$( [ $g = trunk ] && echo kdd28_trunk_generator_screen || echo kdd28_trunk_mix_screen)']))")
case $g in
  trunk) F=$HOME/results/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao/data/folds34; SUITE=kdd28_trunk_generator_screen ;;
  mix) F=$HOME/results/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao/data/folds; SUITE=kdd28_trunk_mix_screen ;;
esac
q() { echo "$* $(date -u +%FT%TZ)" >> $R/logs/queue_placement.log; }
MEM=(--mem_budget_gb 650 --mem_per_copy_gb 0.7 --mem_fixed_gb 3)
for s in $S; do
  O=$P/$g/seed$s; mkdir -p $O
  python3 $R/run_prior_r0.py --code $C --out $O/prior_r0 --bin_dir $B --tab_folds $F --table distacc_stamped --only $ONLY --git $GIT --machine $M \
    --work_root /dev/shm/w/place_prior_${g}_$s --jobs $4 --workers 16 --seed $s --eval_suite $SUITE >> $R/logs/place_prior_${g}_seed$s.log 2>&1
  rc=$?; q "EXIT prior $g seed$s rc=$rc"; [ $rc -eq 0 ] || continue
  rc=0
  for dump in $O/prior_r0/owners/*__w16.tsv; do
    b=$(basename $dump .tsv); ds=${b%__f*}; k=${b#*__f}; k=${k%__w16}
    tr=$F/$ds/fold${k}_train.csv; model=$(ls -d $O/prior_r0/distacc_stamped/models/${ds}__f${k}__16_SPO 2>/dev/null)
    for st in column_correlation prior_model_gain; do
      mkdir -p $O/placements/$st; out=$O/placements/$st/$b.tsv
      [ -f $out.manifest.json ] && continue
      ex=(); [ $st = prior_model_gain ] && { [ -n "$model" ] || { echo "FAIL no model $b" >> $R/logs/place_files.log; rc=1; continue; }; ex=(--model $model --show_model $B/show_model); }
      python3 benchmarks/src/distributed_spo_gbt/colrep_strategies/make_placement.py --strategy $st --owners_dump $dump \
        --train_csv $tr --out $out "${ex[@]}" >> $R/logs/place_files.log 2>&1 || { rc=1; echo "FAIL $st $b seed$s" >> $R/logs/place_files.log; }
    done
  done
  q "EXIT placement files $g seed$s rc=$rc"; [ $rc -eq 0 ] || continue
  python3 $D --out $O/run --tables colrep_placement --dataset_list $LIST --profile kdd28_hao --seed $s --tab_folds $F --eval_suite $SUITE \
    --colrep_grid w16_r0_to_50pct --placement_root $O/placements --bin_dir $B \
    --worker_threads 2 --single_threads 4 --max_weight 16 "${MEM[@]}" --cpus $3 --git $GIT --machine $M \
    --work_root /dev/shm/w/place_${g}_$s >> $R/logs/place_run_${g}_seed$s.log 2>&1
  q "EXIT colrep_placement $g seed$s rc=$?"
done
q "GROUP_EXIT $g $S"
