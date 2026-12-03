#!/bin/bash
# Regression test: every KDD28 run script's argv (stubbed binaries) == golden/<case>.argv. Usage: [--update] [work_dir]
# --update rewrites the goldens. Env: BASE=<git ref> diffs BASE vs working tree, CASES = subset,
# REAL=1 runs bazel-bin's binaries with --print_params_only and reports drift per case.
# Every case must mirror a recorded profile arm of kdd28_params.json: REAL=1 has to print NODRIFT for all of them.
set -u
UPDATE=0; [ "${1:-}" = --update ] && { UPDATE=1; shift; }
HERE=$(cd "$(dirname "$0")" && pwd)
python3 "$HERE/params.py" selftest > /dev/null || { python3 "$HERE/params.py" selftest | grep FAIL; echo "params.py selftest FAILED"; exit 1; }
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
GOLD=$HERE/golden
W=${1:-$(mktemp -d)}; mkdir -p "$W"; W=$(cd "$W" && pwd)
SRC_DIRS="benchmarks/src/distributed_spo_gbt benchmarks/src/cc18_aa_spo_gbt benchmarks/src/cc18_gbt_feature_study"
if [ -n "${BASE:-}" ]; then SIDES="old new"; echo "argv equivalence: BASE=$(git -C "$REPO" rev-parse --short "$BASE") vs working tree, sandbox $W"
else SIDES=new; echo "argv check: working tree vs $GOLD$([ $UPDATE = 1 ] && echo ' (UPDATE)'), sandbox $W"; fi
# Stubs print a fixed effective-params line, so the scripts' drift checks run with ALLOW_DRIFT=1 (warn only).
if [ "${REAL:-0}" = 1 ]; then unset ALLOW_DRIFT; SIDES=new; else export ALLOW_DRIFT=1; fi
# Stub data is in no eval suite: the EC2 driver accepts that only with this flag AND shell-stub binaries (evalsuite.stub_mode).
export KDD28_ARGV_CHECK_STUB=1
EFF_O='echo "I0 effective-params: num_trees=1 max_depth=1 min_examples=1 num_candidate_attributes=1 split=EXACT spo_exponent=1 spo_max=1 spo_density=1 spo_min=1 validation_set_ratio=0 early_stopping=NONE seed=1"'
EFF_D='echo "I0 effective-params: num_trees=1 max_depth=1 min_examples=1 num_candidate_attributes=1 split=EXACT spo_exponent=1 spo_max=1 spo_density=1 spo_min=1 seed=1 split_budget=false local_projection_count=true column_replication=0"'
[ "${REAL:-0}" = 1 ] && { EFF_O="$REPO/bazel-bin/examples/train_oblique_forest \"\$@\" --print_params_only 2>&1 | grep effective-params || exit 1"
  EFF_D="$REPO/bazel-bin/examples/train_distributed_gbt \"\$@\" --print_params_only 2>&1 | grep effective-params || exit 1"; }

# ---- stubs -------------------------------------------------------------------------------------------------
STUB=$W/stub; rm -rf "$STUB"; mkdir -p "$STUB"
# One file per call (concurrent launchers); collected into $ARGV_LOG after each case.
rec='l=$(basename "$0"); for a in "$@"; do l+=" $(printf %q "$a")"; done; echo "$l" > "$(mktemp "$ARGV_LOG.part.XXXXXX")"'
cat > "$STUB/train_oblique_forest" <<EOF
#!/bin/bash
$rec
$EFF_O
echo "I0 Test-set evaluation (1 rows): test-accuracy:0.5 test-auc:0.5 test-logloss:0.7"
mkdir -p "\$(sed -n 's/.*--model_out_dir \([^ ]*\).*/\1/p' <<< "\$*")" 2>/dev/null; exit 0
EOF
cat > "$STUB/train_distributed_gbt" <<EOF
#!/bin/bash
$rec
$EFF_D
printf 'Accuracy: 0.5\n  auc: 0.5\nLogLoss: 0.7\n'; exit 0
EOF
cat > "$STUB/python" <<EOF
#!/bin/bash
$rec
EOF
cat > "$STUB/gcloud" <<EOF
#!/bin/bash
$rec
case "\$*" in
  *"auth print-access-token"*) echo tok ;;
  *"artifacts docker tags list"*) echo "x/tags/47fe64fa-bdad5080" ;;
esac
exit 0
EOF
cat > "$STUB/dump_forest_nodes" <<EOF
#!/bin/bash
$rec
while [ \$# -gt 0 ]; do [ "\$1" = --output ] && echo "tree,attribute" > "\$2"; shift; done
EOF
printf '#!/bin/sh\necho %s\n' "'{\"dimensionsInfos\":[{\"dimensions\":{\"region\":\"us-east1\"},\"details\":{\"value\":\"96\"}}]}'" > "$STUB/curl"
printf '#!/bin/sh\nexit 0\n' > "$STUB/sleep"
printf '#!/bin/sh\nexit 1\n' > "$STUB/pgrep"
printf '#!/bin/sh\nexec "$@"\n' > "$STUB/setsid"
chmod +x "$STUB"/*

# ---- fake inputs (paths only; stubs read nothing) ----------------------------------------------------------
D=$W/data; rm -rf "$D"; mkdir -p "$D/folds/dsA" "$D/folds/dsB" "$D/cc18/task_1_aa" "$D/cc18/task_2_bb" "$D/cc18aa/data/dsA" \
  "$D/trunk" "$W/home/vertex_venv/bin" "$W/home/dgbt_work"
for f in dsA dsB; do echo '{"indices": [[0], [1]], "label_col": "label"}' > "$D/folds/$f/folds.json"; done
echo '{"label_col": "label"}' > "$D/cc18aa/data/dsA/meta.json"
for t in task_1_aa task_2_bb; do : > "$D/cc18/$t/train.csv"; : > "$D/cc18/$t/test.csv"; done
cp "$STUB/python" "$W/home/vertex_venv/bin/python"
FH=$W/home/yggdrasil-oblique-forests; mkdir -p "$FH/bazel-bin/examples" "$FH/benchmarks/data/cc18_binary_csv/task_7_cc"
cp "$STUB/train_oblique_forest" "$STUB/dump_forest_nodes" "$FH/bazel-bin/examples/"
echo '{"entries": [{"status": "ok", "task_id": 7, "folder_name": "cc", "label_column": "label"}]}' > "$FH/benchmarks/data/cc18_manifest.json"
# Placement files of the colrep_placement table (paths + manifest shas only; stubs read nothing)
python3 - "$D/placements" <<'PY'
import hashlib, json, os, sys
for s in ("prior_model_gain", "column_correlation"):
    for d in ("dsA", "dsB"):
        for k in (0, 1):
          for nw in (4, 16):
            f = os.path.join(sys.argv[1], s, f"{d}__f{k}__w{nw}.tsv")
            os.makedirs(os.path.dirname(f), exist_ok=True)
            open(f, "w").write(f"# column_placement v1\n# argv-check stub {s} {d} {k}\nnum_workers\t{nw}\n")
            sha = hashlib.sha256(open(f, "rb").read()).hexdigest()
            tr = os.path.join(os.path.dirname(sys.argv[1]), "folds", d, f"fold{k}_train.csv")
            open(tr, "a").close()
            json.dump({"strategy": s, "placement": {"path": f, "sha256": sha}, "num_workers": nw,
                       "inputs": {"train_csv": {"sha256": hashlib.sha256(open(tr, "rb").read()).hexdigest()}}},
                      open(f + ".manifest.json", "w"))
PY
# CC18 placement stubs: dsA folds 0-9 at W = 16 (empty fold files to hash, manifests as above)
python3 - "$D/placements_cc18" "$D/cc18aa/data/dsA" <<'PY'
import hashlib, json, os, sys
for s in ("prior_model_gain", "column_correlation"):
    for k in range(10):
        f = os.path.join(sys.argv[1], s, f"dsA__f{k}__w16.tsv")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f, "w").write(f"# column_placement v1\n# argv-check stub {s} dsA {k}\nnum_workers\t16\n")
        tr = os.path.join(sys.argv[2], f"fold{k}_train.csv")
        open(tr, "a").close()
        json.dump({"strategy": s, "placement": {"path": f, "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest()},
                   "num_workers": 16, "inputs": {"train_csv": {"sha256": hashlib.sha256(open(tr, "rb").read()).hexdigest()}}},
                  open(f + ".manifest.json", "w"))
PY
# Owned columns per worker at W = 16 for the skip-duplicates case: dsA 20 columns (4 workers own 2), dsB 300.
python3 - "$D/owned_w16.csv" <<'PY'
import csv, sys
w = csv.writer(open(sys.argv[1], "w", newline="")); w.writerow(["dataset", "fold", "workers", "rc", "held_cols"])
for d, f in (("dsA", 20), ("dsB", 300)):
    for k in (0, 1):
        w.writerow([d, k, 16, 0, ";".join(f"{f // 16 + (i < f % 16)}+0" for i in range(16))])
PY

# cathandling* fixture: one real suite dataset per table, fold files with the listed columns, derived folds via transforms.py
python3 - "$D/cat" "$HERE" <<'PY'
import json, os, subprocess, sys
out, here = sys.argv[1], sys.argv[2]
db, reg = json.load(open(os.path.join(here, "eval_suites.json")))["suites"], json.load(open(os.path.join(here, "cat_columns.json")))["suites"]
pick = {"kdd28_tabarena33": ["credit-g"], "kdd28_tabarena_multiclass": ["anneal"], "kdd28_regression": ["diamonds", "cooking-time"],
        "kdd28_cc18_10fold": ["tic-tac-toe"], "kdd28_wide_datasets": ["christine"], "kdd28_wide_tall_candidates": ["bnp_paribas", "loan_default"],
        "kdd28_beyondarena_candidates": ["kick", "rossmann_store_sales"], "kdd28_wide_real_candidates": ["jasmine"]}
fix = {"suites": {s: {d: reg[s][d] for d in ds} for s, ds in pick.items()}}
os.makedirs(out, exist_ok=True)
json.dump(fix, open(os.path.join(out, "cat_columns.json"), "w"))
for s, ds in pick.items():
    for d in ds:
        root = os.path.join(out, "folds", s, "build", d) if s == "kdd28_beyondarena_candidates" else os.path.join(out, "folds", s)
        lbl = db[s].get("label_col") or "Class"
        if not db[s].get("label_col"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
            json.dump({"label_col": lbl}, open(os.path.join(root, d, "meta.json"), "w"))
        cols, reg_task = reg[s][d]["columns"], reg[s][d]["task"] == "regression"
        for k in db[s]["datasets"][d]:
            for part in ("train", "test"):
                f = os.path.join(root, db[s]["files"][part].format(dataset=d, fold=k))
                os.makedirs(os.path.dirname(f), exist_ok=True)
                with open(f, "w") as fh:
                    fh.write(",".join(cols + ["num0", lbl]) + "\n")
                    for i in range(6):
                        y = f"{i * 1.5}" if reg_task else (("a", "b")[i % 2] if lbl == "Class" else str(i % 2))
                        fh.write(",".join([str(i % 3)] * len(cols) + [f"0.{i}", y]) + "\n")
    r = os.path.join(out, "folds", s, "build", "{dataset}") if s == "kdd28_beyondarena_candidates" else os.path.join(out, "folds", s)
    dst = os.path.join(out, "derived") if s == "kdd28_tabarena33" else os.path.join(out, "derived", s)
    for t in ("check-codes", "drop_categoricals", "mean_label", "mean_label_oof"):
        subprocess.run([sys.executable, os.path.join(here, "transforms.py")] + (["check-codes"] if t == "check-codes" else ["apply", t])
                       + ["--folds", r, "--out", dst, "--suite", s, "--cat_columns", os.path.join(out, "cat_columns.json"),
                          "--jobs", "1"], check=True, stdout=subprocess.DEVNULL)
PY

# ---- sandbox tree: BASE or working copy at the same path, a git repo whose objects are the real repo's -------
T=$W/tree
make_tree() { # old|new
  rm -rf "$T"; mkdir -p "$T"
  if [ "$1" = old ]; then git -C "$REPO" archive "$BASE" $SRC_DIRS | tar -x -C "$T"
  else for d in $SRC_DIRS; do mkdir -p "$T/$(dirname $d)"; cp -R "$REPO/$d" "$T/$d"; done; fi
  rm -rf "$T/benchmarks/src/distributed_spo_gbt/params/pystub"; cp -R "$HERE/pystub" "$T/pystub"
  git init -q "$T" && echo "$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)/objects" > "$T/.git/objects/info/alternates"
  git -C "$T" -c user.name=x -c user.email=x commit -q --allow-empty -m sandbox
  mkdir -p "$T/bazel-bin/examples" && cp "$STUB/train_distributed_gbt" "$T/bazel-bin/examples/"
  local v=$T/benchmarks/results/runtime/distributed_spo_gbt/barriers/vertex  # run_pf_followups waits for 24 cells
  for i in $(seq 1 24); do mkdir -p "$v/pfgrid20261025_x/c$i" && echo '{}' > "$v/pfgrid20261025_x/c$i/eval.json"; done
  for s in run_dgbt_suite.sh; do  # same path rewrite in both trees: the script hardcodes the m7i paths
    sed -e "s#^REPO=/home/ubuntu/yggdrasil-oblique-forests#REPO=$T/fakerepo#" -e "s#^FOLDS=/home/ubuntu/spo_vs_gbt/folds#FOLDS=$D/folds#" \
      "$T/benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/$s" > "$T/benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/argvcheck_$s"
  done
  mkdir -p "$T/fakerepo/bazel-bin/examples" && cp "$STUB/train_distributed_gbt" "$T/fakerepo/bazel-bin/examples/"
}

IMG=us-east1-docker.pkg.dev/ydf-distributed-spo-gbt/ydf-repo/train-ydf
DS=benchmarks/src/distributed_spo_gbt
CASES=${CASES:-"table8_local table8_fixed dgbt_suite dgbt_spo dgbt_aa barrier_spo barrier_aa pf_grid pf_followups vertex_grid_fixed
  single_cc18 seed_single seed_w1 vertex_fixed colrep_default colrep_table3 replication_sweep barriers_per_worker barriers_split
  barriers_split_budget  cc18_aa_spo cc18_exact300 cc18_gbt train_cells train_cells_nosplit train_cells_table2 train_spo train_aa kdd28_ydf_ec2
  kdd28_ydf_distacc_aaspo kdd28_ydf_distacc_exact300 kdd28_ydf_colrep_distacc kdd28_ydf_cross_network kdd28_hao_cc18 kdd28_ydf_reg kdd28_hao_reg kdd28_hao_colrep_placement
  kdd28_hao_colrep_default kdd28_hao_colrep_w16 kdd28_hao_colrep_placement_w16 kdd28_hao_colrep_placement_w16_r0_to_50pct kdd28_hao_colrep_w16_skip_dup
  kdd28_hao_colrep_placement_cc18_w16 kdd28_hao_colrep_placement_reg_w16 kdd28_hao_cathandling_all_suites
  kdd28_hao_cathandling_ordinal_aa_cat"}
run_case() { # case -> runs it inside $T with argv captured in $ARGV_LOG
  local O=$W/out/$1; rm -rf "$O"; mkdir -p "$O"
  case $1 in
    table8_local) mkdir -p "$O/bin"; cp "$STUB"/train_* "$O/bin/"; ln -s "$D/folds" "$O/folds"; NCPU=8 bash $DS/accuracy_multi_thread/run_table8_local.sh "$O" ;;
    table8_fixed) NCPU=16 bash $DS/accuracy_multi_thread/fixed_reruns/run_table8_fixed.sh "$O" "$STUB/train_distributed_gbt" "$D/folds" ;;
    dgbt_suite) RESULTS=$O/suite.csv WORK=$O/work bash $DS/accuracy_multi_thread/argvcheck_run_dgbt_suite.sh ;;
    dgbt_spo) BIN=$STUB/train_distributed_gbt OUT=$O WORK=$O/work GITSHA=x bash $DS/accuracy_multi_thread/run_dgbt.sh HIGGS 4 SPARSE_OBLIQUE 50 --seed 123456 ;;
    dgbt_aa) BIN=$STUB/train_distributed_gbt OUT=$O WORK=$O/work GITSHA=x bash $DS/accuracy_multi_thread/run_dgbt.sh SUSY 1 AXIS_ALIGNED 300 ;;
    barrier_spo) TRUNK_DIR=$D/trunk OUT=$O WORK=$O/work bash $DS/runtime_vertex_ai/run_barrier_cell.sh SPARSE_OBLIQUE ;;
    barrier_aa) TRUNK_DIR=$D/trunk OUT=$O WORK=$O/work bash $DS/runtime_vertex_ai/run_barrier_cell.sh AXIS_ALIGNED 10 2 1 ;;
    pf_grid) bash $DS/runtime_vertex_ai/run_pf_grid.sh ;;
    pf_followups) bash $DS/runtime_vertex_ai/run_pf_followups.sh ;;
    vertex_grid_fixed) bash $DS/runtime_vertex_ai/runtime_reruns/run_vertex_grid_fixed.sh ;;
    single_cc18) bash $DS/accuracy_multi_thread/fixed_reruns/run_single_machine_cc18.sh "$STUB/train_oblique_forest" "$D/cc18" "$O" ;;
    seed_single) FOLDS=$D/folds SINGLE=$STUB/train_oblique_forest bash $DS/accuracy_multi_thread/fixed_reruns/run_seed_sweep.sh single 3 4 "$O" ;;
    seed_w1) FOLDS=$D/folds DIST=$STUB/train_distributed_gbt bash $DS/accuracy_multi_thread/fixed_reruns/run_seed_sweep.sh w1 2 4 "$O" ;;
    vertex_fixed) PY=$STUB/python bash $DS/runtime_vertex_ai/fixed_reruns/run_vertex_fixed.sh "$O" build table2 table2_split table3 ;;
    colrep_default) PYTHONPATH=$T/pystub python3 $DS/runtime_vertex_ai/column_replication/run_vertex_colrep.py --image $IMG:x --run_id R --out_root "$O" ;;
    colrep_table3) PYTHONPATH=$T/pystub python3 $DS/runtime_vertex_ai/column_replication/run_vertex_colrep.py --image $IMG:x --run_id R --out_root "$O" \
                     --seeds 1 --levels 0,ship --workers 4 --num_trees 300 --max_depth 6 --extra_args=--local_projection_count ;;
    replication_sweep) python3 $DS/accuracy_multi_thread/column_replication/run_replication_sweep.py --bin "$STUB/train_distributed_gbt" --data "$D/cc18" --out "$O" --jobs 1 ;;
    barriers_per_worker) PYTHONPATH=$T/pystub python3 $DS/runtime_vertex_ai/run_vertex_barriers.py --dataset susy --workers 1,2,16 --arms aa,spo --trees 10 \
                     --p_total 18 --machine n2-highmem-4 --image $IMG:fullfix-10509539 --run_id R --budget per_worker ;;
    barriers_split) PYTHONPATH=$T/pystub python3 $DS/runtime_vertex_ai/run_vertex_barriers.py --dataset epsilon --workers 1,4 --arms spo --trees 50 \
                     --p_total 2000 --image $IMG:47fe64fa-bdad5080 --run_id R --budget per_worker --fresh_cache \
                     --extra_args=--max_unique_values_for_discretized_numerical=1 ;;
    barriers_split_budget) PYTHONPATH=$T/pystub python3 $DS/runtime_vertex_ai/run_vertex_barriers.py --dataset susy --workers 1,4 --arms aa,spo --trees 10 \
                     --machine n2-highmem-4 --image $IMG:1311deba-x --run_id R ;;  # --budget split (default) on a split-budget image
    cc18_aa_spo) FOLDS="0 1" bash benchmarks/src/cc18_aa_spo_gbt/run_cc18_aa_spo_gbt.sh "$D/cc18aa" "$STUB/train_oblique_forest"; rm -rf "$D/cc18aa/logs" "$D/cc18aa/models" "$D/cc18aa/results.csv" ;;
    cc18_exact300) ARMS=spo_harness_exact300 bash benchmarks/src/cc18_aa_spo_gbt/run_cc18_aa_spo_gbt.sh "$D/cc18aa" "$STUB/train_oblique_forest"; rm -rf "$D/cc18aa/logs" "$D/cc18aa/models" "$D/cc18aa/results.csv" ;;
    kdd28_ydf_ec2) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" --cc18_fold0 "$D/cc18" \
                     --cc18_10fold "$D/cc18aa/data" --cpus 4 ;;
    kdd28_ydf_distacc_aaspo) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --cc18_fold0 "$D/cc18" --cc18_10fold "$D/cc18aa/data" --cpus 4 --tables distacc_aaspo ;;
    kdd28_ydf_distacc_exact300) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --cc18_fold0 "$D/cc18" --cc18_10fold "$D/cc18aa/data" --cpus 4 --tables distacc_exact300 ;;
    kdd28_ydf_colrep_distacc) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --cc18_fold0 "$D/cc18" --cc18_10fold "$D/cc18aa/data" --cpus 4 --tables colrep_distacc --colrep_r0 dsA:0 ;;
    kdd28_hao_cc18) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --cc18_10fold "$D/cc18aa/data" \
                     --tables cc18 --profile kdd28_hao --seed 3 --cpus 4 ;;
    kdd28_ydf_reg) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --tables reg --seed 2 --cpus 4 ;;
    kdd28_hao_reg) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --tables reg --profile kdd28_hao --reg_arms SPO,AA+SPO --seed 4 --cpus 4 ;;
    kdd28_hao_colrep_placement) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --tables colrep_placement --profile kdd28_hao --placement_root "$D/placements" --workers 4 \
                     --eval_suite kdd28_tabarena33 --cpus 4 ;;
    kdd28_hao_colrep_placement_w16) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --tables colrep_placement --profile kdd28_hao --placement_root "$D/placements" \
                     --colrep_grid w16_r0_to_25pct --eval_suite kdd28_tabarena33 --cpus 4 ;;
    kdd28_hao_colrep_placement_w16_r0_to_50pct) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --tables colrep_placement --profile kdd28_hao --placement_root "$D/placements" \
                     --colrep_grid w16_r0_to_50pct --eval_suite kdd28_tabarena33 --cpus 4 ;;
    kdd28_hao_colrep_placement_cc18_w16) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" \
                     --cc18_10fold "$D/cc18aa/data" --tables colrep_placement_cc18 --profile kdd28_hao --placement_root "$D/placements_cc18" \
                     --colrep_grid w16_r0_to_25pct --eval_suite kdd28_cc18_10fold --cpus 4 ;;
    kdd28_hao_colrep_placement_reg_w16) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --tables colrep_placement_reg --profile kdd28_hao --placement_root "$D/placements" \
                     --colrep_grid w16_r0_to_25pct --eval_suite kdd28_regression --cpus 4 ;;
    kdd28_hao_colrep_default) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --cc18_10fold "$D/cc18aa/data" --tables colrep_distacc_stamped,colrep_cc18 --profile kdd28_hao \
                     --colrep_r0 dsA:0 --eval_suite kdd28_tabarena33 --cpus 4 ;;
    kdd28_hao_colrep_w16) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --cc18_10fold "$D/cc18aa/data" --tables colrep_distacc_stamped,colrep_cc18 --profile kdd28_hao \
                     --colrep_grid w16_r0_to_25pct --colrep_r0 dsA:0 --eval_suite kdd28_tabarena33 --cpus 4 ;;
    kdd28_hao_colrep_w16_skip_dup) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --tab_folds "$D/folds" \
                     --cc18_10fold "$D/cc18aa/data" --tables colrep_distacc_stamped,colrep_cc18 --profile kdd28_hao \
                     --colrep_grid w16_r0_to_25pct --skip_duplicate_replica_counts "$D/owned_w16.csv" --eval_suite kdd28_tabarena33 --cpus 4 ;;
    kdd28_hao_cathandling_all_suites) C=$D/cat/folds; python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" \
                     --tables cathandling,cathandling_multiclass,cathandling_reg,cathandling_cc18,cathandling_wide,cathandling_wide_tall,cathandling_wide_tall_reg,cathandling_beyondarena,cathandling_beyondarena_reg,cathandling_wide_real \
                     --tab_folds "$C/kdd28_tabarena33" --cat_columns "$D/cat/cat_columns.json" --derived_root "$D/cat/derived" --profile kdd28_hao --cpus 4 \
                     --cat_folds "cathandling_multiclass=$C/kdd28_tabarena_multiclass,cathandling_reg=$C/kdd28_regression,cathandling_cc18=$C/kdd28_cc18_10fold,cathandling_wide=$C/kdd28_wide_datasets,cathandling_wide_tall=$C/kdd28_wide_tall_candidates,cathandling_wide_tall_reg=$C/kdd28_wide_tall_candidates,cathandling_beyondarena=$C/kdd28_beyondarena_candidates/build/{dataset},cathandling_beyondarena_reg=$C/kdd28_beyondarena_candidates/build/{dataset},cathandling_wide_real=$C/kdd28_wide_real_candidates" ;;
    kdd28_hao_cathandling_ordinal_aa_cat) C=$D/cat/folds; python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" \
                     --tables cathandling,cathandling_reg,cathandling_cc18 --cat_arms spo_ordinal,spo_ordinal_aa_cat \
                     --tab_folds "$C/kdd28_tabarena33" --cat_columns "$D/cat/cat_columns.json" --derived_root "$D/cat/derived" --profile kdd28_hao --cpus 4 \
                     --cat_folds "cathandling_reg=$C/kdd28_regression,cathandling_cc18=$C/kdd28_cc18_10fold" ;;
    kdd28_ydf_cross_network) python3 $DS/accuracy_multi_thread/run_kdd28_ydf_ec2.py --out "$O" --bin_dir "$STUB" --cc18_fold0 "$D/cc18" \
                     --tables cross_network --cpus 4 ;;
    cc18_gbt) python3 benchmarks/src/cc18_gbt_feature_study/run_cc18_gbt.py --jobs 1; rm -rf "$W/home/featstudy" ;;
    train_cells) (cd $DS/runtime_vertex_ai/vertex_build && PYTHONPATH=$T/pystub python3 train_cells.py --data gs://b/cc18 --out gs://b/runs/x/s2 --seed 2 --levels 0,1) ;;
    train_cells_nosplit) (cd $DS/runtime_vertex_ai/vertex_build && PYTHONPATH=$T/pystub python3 train_cells.py --data gs://b/cc18 --out gs://b/runs/x/s1 --seed 1 \
                     --levels 0.5 --no_split_budget --num_trees 10 --sparse_oblique_num_projections_exponent=1 \
                     --sparse_oblique_max_num_projections=2147483647 --sparse_oblique_projection_density_factor=1.5) ;;
    train_cells_table2) (cd $DS/runtime_vertex_ai/vertex_build && PYTHONPATH=$T/pystub python3 train_cells.py --data gs://b/cc18 --out gs://b/runs/x/s3 --seed 3 \
                     --levels 0 --num_trees 10 --sparse_oblique_num_projections_exponent=1 --sparse_oblique_max_num_projections=2147483647 \
                     --sparse_oblique_projection_density_factor=1.5) ;;
    train_spo) (cd $DS/runtime_vertex_ai/vertex_build && PYTHONPATH=$T/pystub python3 train.py --train_ds csv:gs://b/t.csv --test_ds csv:gs://b/v.csv \
                     --model gs://b/m --label class --distributed --split_axis SPARSE_OBLIQUE --num_trees 10 \
                     --sparse_oblique_num_projections_exponent=0.990254 --sparse_oblique_projection_density_factor=1.5 \
                     --meta='{"arm": "spo", "cols": 18, "workers": 1}' --profile vertex_grid_pf.spo_split) ;;
    train_aa) (cd $DS/runtime_vertex_ai/vertex_build && PYTHONPATH=$T/pystub python3 train.py --train_ds csv:gs://b/t.csv --model gs://b/m --label class \
                     --distributed --split_axis AXIS_ALIGNED --num_trees 10 --max_unique_values_for_discretized_numerical=1 \
                     --meta='{"arm": "aa", "cols": 18, "workers": 1, "profile": "vertex_grid_pf.aa_split"}') ;;
    *) echo "unknown case $1"; return 1 ;;
  esac
}
# Lines that are not argv: per-run timestamps and the eval.json payloads (new adds the stamp).
# Pre-flight calls (--print_params_only) are not cells: counted, not compared. $W = <W> (goldens are path-free).
normalize() { sed -E -e "s#$W#<W>#g" -e 's/[0-9]{8}T[0-9]{4}Z/<RUN>/g' -e 's/cache_cc18_fixed_[0-9]{8}/cache_cc18_fixed_<DATE>/g' "$1" \
  | grep -v '"kind": "gcs_pipe"\|"kind": "gcs_upload"\|--print_params_only' | LC_ALL=C sort; }

for side in $SIDES; do
  make_tree $side; rm -rf "$W/argv/$side"; mkdir -p "$W/argv/$side" "$W/tmp"
  for c in $CASES; do
    (cd "$T" && PATH=$STUB:$PATH HOME=$W/home ARGV_LOG=$W/argv/$side/$c.log ARGV_SANDBOX_TMP=$W/tmp \
       run_case $c) > "$W/log_${side}_$c.txt" 2>&1 < /dev/null
    cat "$W/argv/$side/$c.log".part.* >> "$W/argv/$side/$c.log" 2>/dev/null; rm -f "$W/argv/$side/$c.log".part.*
  done
done
fail=0
if [ "${REAL:-0}" = 1 ]; then  # drift report only: a stopped script captures fewer argv
  for c in $CASES; do l=$W/log_new_$c.txt
    if grep -q "^STOP\|^DRIFT" "$l"; then echo "DRIFT $c:"; grep "^STOP\|^DRIFT" "$l" | sort -u | head -8 | sed "s#$W#<W>#g; s#^#  #"; fail=1
    elif grep -q "OK kwargs" "$l"; then echo "NODRIFT $c (container: $(grep -m1 "OK kwargs" "$l"))"
    elif grep -q "WARN profile check" "$l"; then echo "NOPROFILE $c: $(grep -m1 "WARN profile" "$l")"; fail=1
    else echo "NODRIFT $c ($(grep -c -- --print_params_only "$W/argv/new/$c.log" 2>/dev/null) pre-flight)"; fi
  done; exit $fail
fi
[ $UPDATE = 1 ] && mkdir -p "$GOLD"
for c in $CASES; do
  n=$W/argv/new/$c.log; o=${BASE:+$W/argv/old/$c.log}; o=${o:-$GOLD/$c.argv}
  pf=$(grep -c -- --print_params_only "$n" 2>/dev/null); pf=${pf:-0}
  if [ $UPDATE = 1 ]; then
    if [ ! -s "$n" ]; then echo "NOARGV $c (captured nothing: $W/log_new_$c.txt)"; fail=1; continue; fi
    normalize "$n" > "$GOLD/$c.argv"; echo "UPDATED $c ($(wc -l < "$GOLD/$c.argv" | tr -d ' ') argv)"; continue
  fi
  if [ ! -s "$o" ]; then echo "NOARGV $c (no reference: $o)"; fail=1; continue; fi
  if diff <(if [ -n "${BASE:-}" ]; then normalize "$o"; else cat "$o"; fi) <(normalize "$n") > "$W/diff_$c.txt"; then
    echo "PASS $c ($(normalize "$n" | wc -l | tr -d ' ') argv, $pf pre-flight)"
  else
    echo "FAIL $c: $W/diff_$c.txt"; head -6 "$W/diff_$c.txt" | cut -c1-240; fail=1
  fi
done
# The container scripts cannot read params/: train_cells.py defaults = kdd28_ydf.dist_spo (SPO budget kwargs omitted =
# proto defaults), and its table2 flags reproduce profile table2 (case train_cells_table2).
[ -s "$W/argv/new/train_cells.log" ] && { PYTHONPATH=$HERE python3 - "$W/argv/new/train_cells.log" "$W/argv/new/train_cells_table2.log" <<'PY' || fail=1; }
import json, sys
import params
SPO = ("sparse_oblique_num_projections_exponent", "sparse_oblique_projection_density_factor", "sparse_oblique_max_num_projections")
def kw_of(path):
    return [json.loads(l)["kwargs"] for l in open(path) if '"DistributedGradientBoostedTreesLearner"' in l][0]
bad = {}
for path, prof, spo in ((sys.argv[1], "kdd28_ydf.dist_spo", None), (sys.argv[2], "table2", ("spo_exponent", "spo_density", "spo_max_projections"))):
    p, kw = params.load_profile(prof), kw_of(path)
    want = {"num_trees": p["trees"], "max_depth": p["max_depth"], "sparse_oblique_weights": "BINARY",
            "max_unique_values_for_discretized_numerical": p["max_unique_discretized"]}
    want |= dict(zip(SPO, (p[f] for f in spo))) if spo else dict.fromkeys(SPO)  # None = omitted = proto default
    diff = {k: (kw.get(k), v) for k, v in want.items() if kw.get(k) != v}
    print(f"PASS train_cells kwargs == profile {prof}" if not diff else f"FAIL train_cells kwargs != profile {prof}: {diff}")
    bad = bad or diff
# The container copies of the profiles (PROFILES in train_cells.py and train.py) must equal kdd28_params.json.
import ast, os
vb = os.path.join(os.path.dirname(params.__file__), "..", "runtime_vertex_ai", "vertex_build")
for fn in ("train_cells.py", "train.py"):
    tree = ast.parse(open(os.path.join(vb, fn)).read())
    names = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if hasattr(t, "id")}
    env = {"__builtins__": {}, "dict": dict}
    if "_SPO" in names:  # train.py builds PROFILES from _SPO
        env["_SPO"] = eval(compile(ast.Expression(names["_SPO"]), fn, "eval"), env)  # noqa: S307 (repo file)
    copy = eval(compile(ast.Expression(names["PROFILES"]), fn, "eval"), env)  # noqa: S307 (repo file)
    for prof, fields in copy.items():
        p = params.load_profile(prof)
        diff = {k: (v, p.get(k)) for k, v in fields.items() if p.get(k) != v}
        print(f"PASS {fn} PROFILES[{prof}] == profile" if not diff else f"FAIL {fn} PROFILES[{prof}] != profile: {diff}")
        bad = bad or diff
sys.exit(1 if bad else 0)
PY
# Results tree vs the floats of main.tex (benchmarks/results/kdd28/README.md); KDD28_MAIN_TEX picks the main.tex
python3 "$HERE/check_layout.py" || fail=1
[ $fail = 0 ] && echo "ALL PASS" || echo "SOME CASES FAILED"
exit $fail
