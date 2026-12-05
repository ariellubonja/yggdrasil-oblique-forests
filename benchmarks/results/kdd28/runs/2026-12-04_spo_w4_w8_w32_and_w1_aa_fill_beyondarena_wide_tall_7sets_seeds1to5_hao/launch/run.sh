#!/bin/bash
# Fill the empty cells of tab:accuracy-where-spo-outperforms-aa for its 7 BeyondArena / wide-and-tall rows, seeds 1-5. Resumable.
# spo_w4832: SPO W = 4, 8, 32 (kdd28_hao.distacc_spo), all 7 sets. W = 16 exists (r = 0 of the 2026-12-01 colrep run).
# spo_w1 / aa_w4: covertype, rossmann (the other 5 have them in the 2026-12-03 run). ident_w16: seed 1 W = 16 SPO on the small sets.
RUN=2026-12-04_spo_w4_w8_w32_and_w1_aa_fill_beyondarena_wide_tall_7sets_seeds1to5_hao
R=~/results/$RUN; cd $R/code; mkdir -p $R/logs; F=$R/data/folds
D=benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py
C="--bin_dir $R/bin --worker_threads 2 --single_threads 4 --max_weight 16 --git $(cat $R/GIT) --machine m8i.metal-96xl-ondemand-smt-turbo"
# group: suite table only cpus mem_budget mem_per_copy mem_fixed
G=("ba_cls kdd28_beyondarena_candidates distacc_stamped covertype,kick ${CPU_BA:-24} 0 0 0"
   "ba_reg kdd28_beyondarena_candidates reg_dist rossmann_store_sales,mercedes_benz_greener_manufacturing ${CPU_BA:-24} 0 0 0"
   "wt_reg kdd28_wide_tall_candidates reg_dist loan_default ${CPU_REG:-24} 0 0 0"
   "wt_toptag kdd28_wide_tall_candidates distacc_stamped top_tagging ${CPU_TT:-40} ${MEM_TT:-96} 20 12"
   "wt_prostate kdd28_wide_tall_candidates distacc_stamped prostate ${CPU_PR:-96} ${MEM_PR:-110} 7.5 6")
run() {  # group arm seed entry
  local g=$1 x=$2 s=$3; read -r n suite T only cpus mb mc mf <<< "$4"
  case $x in spo_w4832) p="--profile kdd28_hao --dist_axes SPO --workers 4,8,32";;
             ident_w16) p="--profile kdd28_hao --dist_axes SPO --workers 16";;
             spo_w1)    p="--profile kdd28_hao --dist_axes SPO --workers 1"; only=${only%%,*};;
             aa_w4)     p="--profile kdd28_ydf --dist_axes AA --workers 4"; only=${only%%,*};; esac
  python3 $D --out $R/$g/$x/seed$s --tables $T --single_axes= --eval_suite $suite --only $only --tab_folds $F --seed $s $p --cpus $cpus \
    --mem_budget_gb $mb --mem_per_copy_gb $mc --mem_fixed_gb $mf --work_root /dev/shm/w/${g}_${x}_$s $C >> $R/logs/${g}_${x}_seed$s.log 2>&1
  echo "EXIT $g $x seed$s rc=$? $(date -u +%FT%TZ)" >> $R/logs/queue.log; }
arms() { case $1 in ba_cls|ba_reg) echo spo_w4832 spo_w1 aa_w4;; *) echo spo_w4832;; esac; }
if [ "${ONLY:-}" = smoke ]; then run ba_reg ident_w16 1 "${G[1]}"; run ba_cls spo_w4832 1 "${G[0]/covertype,kick/kick}"; exit; fi
for s in ${SEEDS:-1 2 3 4 5}; do for e in "${G[@]}"; do g=${e%% *}
  [ -n "${RUN_GROUPS:-}" ] && [[ ",$RUN_GROUPS," != *",$g,"* ]] && continue
  for x in $(arms $g); do run $g $x $s "$e" & done
  [ $s = 1 ] && case $g in ba_cls|ba_reg|wt_reg) run $g ident_w16 1 "$e" & ;; esac; done; done
wait; echo "ALL_EXIT $(date -u +%FT%TZ)" >> $R/logs/queue.log
