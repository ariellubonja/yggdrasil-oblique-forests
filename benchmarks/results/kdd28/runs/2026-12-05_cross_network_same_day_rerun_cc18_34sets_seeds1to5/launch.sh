#!/bin/bash
# tab:cross-network same-day rerun: all 34 CC18 sets, seeds 1-5, same image/launcher/args as 2026-11-01 (run_vertex_fixed.sh table3).
# Step 1 builds the dataset cache with a 1-tree pass, so timed cells run on a prebuilt cache as on 2026-11-01.
set -u
D=$(cd $(dirname $0) && pwd); S=/private/tmp/claude-501/s/452284805055/scratchpad
PY=$S/aip_venv/bin/python; export SSL_CERT_FILE=$($PY -c 'import certifi;print(certifi.where())')
R=us-east1-docker.pkg.dev/ydf-distributed-spo-gbt/ydf-repo; IMG=$R/train-ydf:colship-fullfix-1ad2062f
CACHE=gs://ariel_ydf_bucket/work/cache_cc18_sameday_20261205b
EXTRA="--cache_root $CACHE --no_checkpoints --reuse_reader --barrier_csv --local_projection_count"
DS=(task_9977_nomao task_167120_numerai28.6 task_9910_Bioresponse task_167125_Internet-Advertisements task_9976_madelon task_219_electricity task_7592_adult task_14965_bank-marketing task_9978_ozone-level-8hr task_3904_jm1 task_43_spambase task_14952_PhishingWebsites task_167141_churn task_9952_phoneme task_3903_pc3 task_146820_wilt task_3902_pc4 task_3_kr-vs-kp task_9957_qsar-biodeg task_3917_kc1 task_9946_wdbc task_3918_pc1 task_146819_climate-model-simulation-crashes task_14954_cylinder-bands task_10093_banknote-authentication task_3913_kc2 task_31_credit-g task_9971_ilpd task_29_credit-approval task_37_diabetes task_125920_dresses-sales task_49_tic-tac-toe task_15_breast-w task_10101_blood-transfusion-service-center)
G=("" "" "" "")
for i in "${!DS[@]}"; do r=$((i/4)); c=$((i%4)); [ $((r%2)) = 1 ] && c=$((3-c)); G[$c]="${G[$c]:+${G[$c]},}${DS[$i]}"; done
run() { # group run_id seeds trees out
  mkdir -p $5; (cd $S/t3src && $PY column_replication/run_vertex_colrep.py --image $IMG --git 1ad2062f --run_id $2 \
    --job_prefix colship-g$1 --seeds $3 --levels 0,ship --datasets "${G[$1]}" --machine n2-highmem-4 --workers 4 \
    --num_trees $4 --max_depth 6 --out_root $5 --extra_args "$EXTRA" > $5/launcher.log 2>&1)
}
echo "$(date -u +%FT%TZ) warm cache"
for g in 0 1 2 3; do run $g sameday20261205bwarm 1 1 $D/warm/g$g & sleep 20; done; wait
echo "$(date -u +%FT%TZ) timed run"
for g in 0 1 2 3; do run $g sameday20261205b 1,2,3,4,5 300 $D/timed/g$g & sleep 25; done; wait
echo "$(date -u +%FT%TZ) LAUNCH_DONE"
