#!/usr/bin/env bash
# Runs after run_gbt_strong_scaling_fullproj.sh (tmux gbtss, if on this box): HIGGS/SUSY P = F with YDF's upstream oblique job cap
# min(T, ceil(P/10)), i.e. origin/main with cd71c26a reverted. T = 1, 2 equal the uncapped run (same jobs), so not rerun.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/gbt_venv/bin/python}
O_MAIN=${O_MAIN:?uncapped results dir}
O=${O:?capped results dir}
mkdir -p "$O/logs"
while tmux has-session -t gbtss 2>/dev/null; do sleep 60; done
echo "$(date -u +%FT%TZ) no gbtss session, building"

set +u +e; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
REPO=${REPO:-$HOME/yggdrasil-oblique-forests}; SHA=${SHA:-6f35ce98}
build() {  # dir out_bin_dir label: bazel build in dir, copy to out_bin_dir/default
  (cd "$1" && bazel build -c opt --cxxopt=-O3 --cxxopt=-march=native --repo_env=CC=icx --repo_env=CXX=icpx \
    //examples:train_oblique_forest && mkdir -p "$2" && cp -f bazel-bin/examples/train_oblique_forest "$2/default" \
    && echo "$3" > "$2/default.gitsha") || exit 1
}
[ -x ~/spo_vs_gbt/bin_main/default ] || { git -C "$REPO" worktree add --detach ~/ydf_main "$SHA" && build ~/ydf_main ~/spo_vs_gbt/bin_main "$SHA"; }
git -C "$REPO" worktree add --detach ~/ydf_cap "$SHA"
cd ~/ydf_cap && git revert --no-commit cd71c26a && git diff HEAD > "$O/upstream_cap_revert.diff"
build ~/ydf_cap ~/spo_vs_gbt/bin_cap "$SHA+revert_cd71c26a"
(cd ~/ydf_cap && bazel shutdown); [ -d ~/ydf_main ] && (cd ~/ydf_main && bazel shutdown); sleep 5
echo "$(date -u +%FT%TZ) builds done: main $(cat ~/spo_vs_gbt/bin_main/default.gitsha), cap $(cat ~/spo_vs_gbt/bin_cap/default.gitsha)"

run() {  # bin out ds T N tag
  local bin=$1 out=$2 ds=$3 T=$4 N=$5 tag=$6 nodes=$(( ($4 + 31) / 32 )) rc
  local nl; nl=$(seq -s, 0 $((nodes - 1)))
  echo "$(date -u +%FT%TZ) start $tag nodes=$nl bin=$bin"
  /usr/bin/time -v -o "$out/logs/$tag.time" numactl --cpunodebind="$nl" --membind="$nl" "$PY" "$HERE/run_speedup_map.py" \
    --cells-file "$HERE/cells_gbt_strong_scaling_fullproj_$ds.json" --bin-dir "$bin" \
    --threads "$T" --trees "$N" --timeout 21600 --log-dir "$out/logs/$tag" --out "$out/$tag.csv"
  rc=$?
  echo "$(date -u +%FT%TZ) done $tag rc=$rc"
}
D=$HOME/yggdrasil-oblique-forests/benchmarks/data
# Uncapped HIGGS T=192: calibrates this box against the uncapped run (583 s on ariel-ydf-1, overlapped a bazel server).
cat "$D/HIGGS_train_10500k.csv" > /dev/null
run ~/spo_vs_gbt/bin_main "$O_MAIN" HIGGS 192 300 HIGGS_T192_N300_rerun
ts() { "$PY" -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); print(r[-1]['train_s'] if r and r[-1]['train_s'] else 0)" "$1"; }
sweep() {  # ds: T = 4..32 always, higher T only while each step is >= 5 % faster than the previous one (user, 2026-12-18)
  local ds=$1 prev="" cur T
  for T in 4 8 16 32 48 64 96 128 192; do
    if [ "$T" -gt 32 ] && ! "$PY" -c "import sys; p,c=map(float,sys.argv[1:]); sys.exit(0 if p>0 and c>0 and c<0.95*p else 1)" "$prev" "$cur"; then
      echo "$(date -u +%FT%TZ) stop $ds before T=$T: T_prev=$prev s -> $cur s, < 5 % gain"; return; fi
    run ~/spo_vs_gbt/bin_cap "$O" "$ds" "$T" 300 "${ds}_T${T}_N300"
    prev=${cur:-0}; cur=$(ts "$O/${ds}_T${T}_N300.csv")
  done
}
sweep HIGGS
cat "$D/SUSY_train_4500k.csv" > /dev/null
sweep SUSY
echo "$(date -u +%FT%TZ) ALL DONE"
