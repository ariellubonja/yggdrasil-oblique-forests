#!/usr/bin/env bash
# Negative tests of the flag guard: every case must exit 2 with a loop_fusion_microbench message.
# Usage: flag_guard_tests.sh <binary> <dir holding banks/ from stage m>
set -uo pipefail
B=$1 M=$2
BK=(--dataset=synthetic --rows=200000 --cols=28 --bank="$M/banks/synth_200000x28.bank")
O=(--out_dir="$M/time")
pass=0 fail=0
t() {
  local out rc
  out=$("$B" "$@" 2>&1); rc=$?
  if [[ $rc -eq 2 ]] && grep -q "loop_fusion_microbench:" <<< "$out"; then
    pass=$((pass + 1)); echo "OK   $(grep -m1 'loop_fusion_microbench:' <<< "$out")"
  else
    fail=$((fail + 1)); echo "BAD  rc=$rc: $*"
  fi
}
t --mode=time "${BK[@]}" "${O[@]}" --level=B --arms=s_lib --count_nodes=5
t --mode=probe --dataset=csv
t --mode=time "${BK[@]}" "${O[@]}" --level=bridge --arms=s_lib
t --mode=time "${BK[@]}" "${O[@]}" --level=A --arms=s_lib_seq
t --mode=bank --dataset=synthetic --dataset_cache=x --bank="$M/banks/x.bank" "${O[@]}"
t --mode=count --dataset=cache "${O[@]}"
t --mode=time "${BK[@]}" "${O[@]}" --level=B --arms=f_fancy
t --mode=time "${BK[@]}" --out_dir=/tmp/x --level=B --arms=s_lib
t --mode=time "${BK[@]}" "${O[@]}" --level=B --arms=s_lib --node_subset=root_all --bank_fraction=0.5
t --mode=time "${BK[@]}" "${O[@]}" --level=bridge --node_subset=bogus
t --mode=calibrate --seed=2 "${O[@]}"
t --mode=count --dataset=cache --dataset_cache="$M/banks/madelon.dscache" --rows=5 "${O[@]}"
t --mode=probe --expect_assoc=no_such_assoc
t --mode=selftest --out_dir="$M"
t --mode=time "${BK[@]}" "${O[@]}" --level=B --arms=s_lib,s_lib
t --mode=time "${BK[@]}" "${O[@]}" --level=bridge --arm_order=reverse_rotate
t --mode=time --dataset=synthetic --rows=200000 --cols=28 "${O[@]}" --level=B --arms=s_lib
t --mode=frobnicate
t --mode=time --dataset=synthetic --rows=1000 --cols=28 --bank="$M/banks/synth_200000x28.bank" "${O[@]}" --level=B --arms=s_lib
t --mode=probe stray_positional_arg
t --mode=time "${BK[@]}" "${O[@]}" --level=B --arms=s_lib --arm_order=sideways
t --mode=time "${BK[@]}" "${O[@]}" --level=C --arms=s_lib
t --mode=time "${BK[@]}" "${O[@]}" --level=B --arms=s_lib --bank_fraction=0
t --mode=time "${BK[@]}" "${O[@]}" --level=B --arms=s_lib --entry=warmish
t --mode=bank --dataset=trunk --rows=1000 --cols=300 --dataset_cache=x --bank="$M/banks/x.bank" "${O[@]}"
t --mode=time --dataset=csv --train_csv=x.csv "${O[@]}" --bank=x --level=B --arms=s_lib
t --mode=node_hist "${O[@]}"
echo "flag guards: $pass rejected as expected, $fail not"
[[ $fail -eq 0 ]]
