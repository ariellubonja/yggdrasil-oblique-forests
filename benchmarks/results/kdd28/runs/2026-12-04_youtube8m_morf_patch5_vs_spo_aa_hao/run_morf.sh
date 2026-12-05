#!/usr/bin/env bash
# MORF (kdd28_hao.distacc_single_morf, --patch_radius 2) on YouTube-8M, seeds 1-5: one run_kdd28_ydf_ec2.py driver per
# seed, all started at once in their own sessions (~68 GB peak RSS each). Folds: data/tf/youtube8m/youtube8m.
# Usage (run dir on the box, code/ = git checkout, bin/ built from it): bash run_morf.sh <git commit> <machine>
set -uo pipefail
B=$(cd "$(dirname "$0")" && pwd); G=${1:?git commit}; M=${2:?machine}
mkdir -p "$B/logs"
cd "$B/code" || exit 2
for s in 1 2 3 4 5; do
  setsid nohup python3 benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py \
    --out "$B/cells/kdd28_hao_morf/seed$s/youtube8m" --profile kdd28_hao --seed "$s" --tab_folds "$B/data/tf/youtube8m" \
    --eval_suite kdd28_higgs_susy_youtube8m --bin_dir "$B/bin" --single_threads 4 --worker_threads 2 --git "$G" \
    --machine "$M" --cpus 4 --tables distacc_stamped --single_axes MORF --dist_axes= \
    > "$B/logs/q_youtube8m__morf__s$s.log" 2>&1 < /dev/null &
  echo "seed $s pid $!"
done
