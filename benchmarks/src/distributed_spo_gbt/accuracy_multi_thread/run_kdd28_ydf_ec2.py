#!/usr/bin/env python3
# KDD28 accuracy reruns, profile kdd28_ydf, on EC2 ariel-dist-accuracy-1 (ex ariel-ydf-1, i-0f90f7764082bf21a,
# m7i.metal-24xl), distributed = in-process MULTI_THREAD workers (accuracy only, never timing). 2026-11-03.
# Same-seed rerun on this box is bit-identical (tested 2026-11-03 on m7i only: 7 pairs, single and W=4/16, same nodes).
# 2026-11-04: box moved to c8i.metal-96xl (SMT + turbo on) for distacc_aaspo, distacc_exact300, colrep_distacc.
"""One resumable queue for tab:dist-accuracy (distacc), tab:column-replication (colrep, colrep_single; its r = 0
cells are the in-worker arm of tab:cross-network), its AA+SPO and arm-(c) columns (distacc_aaspo,
distacc_exact300), tab:column-replication on the distacc folds (colrep_distacc), tab:cc18-aa-spo arms (a), (d), (e) (cc18)
and the cross-network (column shipping) arm of tab:cross-network (cross_network).
Cells run concurrently under a CPU-slot budget, datasets outer and arms inner, heaviest datasets first.
Flags mirror run_table8_local.sh, run_replication_sweep.py, run_single_machine_cc18.sh, run_cc18_aa_spo_gbt.sh."""
import argparse
import collections
import csv
import json
import math
import os
import re
import shutil
import subprocess
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "params"))
import params as kdd28  # noqa: E402
import evalsuite  # noqa: E402  (params/eval_suites.json: dataset/fold/hash/metric checks, exit 2 on mismatch)
import transforms  # noqa: E402  (registered fold transforms of appendix-tier arms)
sys.path.insert(0, os.path.join(HERE, "..", "colrep_strategies"))
import placement as colrep_placement  # noqa: E402  (column placement files: sha256, manifest)

# cathandling arm suffix -> transforms.py transform (ordinal / native arms read the suite's fold files as they are)
CAT_TRANSFORM = {"dropped": "drop_categoricals", "meanlabel": "mean_label", "meanlabel_oof": "mean_label_oof",
                 "trainstd": "train_std_scale"}
CAT_ARMS = [f"{x}_{h}" for x in ("aa", "spo") for h in ("dropped", "ordinal", "meanlabel", "meanlabel_oof")] + [
    "aa_native", "spo_native_cat"]
# opt-in (not in the default --cat_arms): SPO on train-std scaled folds, tab:spo-ordinal-feature-scaling (2026-12-05)
CAT_ARMS_KNOWN = CAT_ARMS + ["spo_trainstd"]
# cathandling tables (tab:ordinal-vs-native): table -> (eval suite, task). Datasets and folds come from the suite,
# columns from params/cat_columns.json (benchmarks/data/build_cat_columns.py). One table per (suite, task).
CAT_TABLES = {"cathandling": ("kdd28_tabarena33", "classification"),
              "cathandling_multiclass": ("kdd28_tabarena_multiclass", "classification"),
              "cathandling_reg": ("kdd28_regression", "regression"),
              "cathandling_cc18": ("kdd28_cc18_10fold", "classification"),
              "cathandling_wide": ("kdd28_wide_datasets", "classification"),
              "cathandling_wide_tall": ("kdd28_wide_tall_candidates", "classification"),
              "cathandling_wide_tall_reg": ("kdd28_wide_tall_candidates", "regression"),
              "cathandling_beyondarena": ("kdd28_beyondarena_candidates", "classification"),
              "cathandling_beyondarena_reg": ("kdd28_beyondarena_candidates", "regression"),
              "cathandling_wide_real": ("kdd28_wide_real_candidates", "classification")}
CAT_REGISTRY = os.path.join(HERE, "..", "params", "cat_columns.json")
PR = "kdd28_ydf"  # --profile (2026-11-06: kdd28_hao = Hao's SPO settings, seeds 1-5 via --seed)
SPLIT_AA = "--feature_split_type=Axis Aligned"
ROWS = {  # per-table CSV columns, as in the scripts each table mirrors (stamps appended)
    "distacc": "dataset,fold,arm,workers,split_axis,threads,rc,test_acc,test_auc,test_logloss,train_s,wall_s,git",
    "colrep": "dataset,seed,replication,workers,threads,trees,max_depth,rc,test_acc,test_auc,test_logloss,"
              "num_conditions,num_oblique,num_multi_col,held_cols,train_s,wall_s,git,log",
    "colrep_single": "dataset,seed,threads,rc,test_acc,test_auc,test_logloss,train_s,wall_s,git",
    "distacc_aaspo": "dataset,fold,arm,workers,split_axis,threads,rc,test_acc,test_auc,test_logloss,train_s,wall_s,git,bin_sha,machine",
    # distacc with bin_sha + machine stamped (2026-11-22, wide real-dataset candidate screen). Dist cells stamp the dist binary
    "distacc_stamped": "dataset,fold,arm,workers,split_axis,threads,rc,test_acc,test_auc,test_logloss,train_s,wall_s,git,bin_sha,machine",
    "distacc_exact300": "dataset,fold,arm,workers,split_axis,threads,rc,test_acc,test_auc,test_logloss,train_s,wall_s,git,bin_sha,machine",
    "colrep_distacc": "dataset,fold,replication,workers,threads,rc,test_acc,test_auc,test_logloss,"
                      "num_conditions,num_oblique,num_multi_col,held_cols,train_s,wall_s,git,log,bin_sha,machine",
    # colrep_distacc with bin_sha = the distributed binary's sha (2026-11-22). colrep_distacc itself keeps the single sha
    "colrep_distacc_stamped": "dataset,fold,replication,workers,threads,rc,test_acc,test_auc,test_logloss,"
                              "num_conditions,num_oblique,num_multi_col,held_cols,train_s,wall_s,git,log,bin_sha,machine",
    "colrep_w32_large": "dataset,fold,arm,replication,workers,threads,rc,test_acc,test_auc,test_logloss,"
                        "num_conditions,num_oblique,num_multi_col,held_cols,train_s,wall_s,git,log,bin_sha,machine",
    # tab:ordinal-vs-native categorical handling, single machine, fold files as in the suite (2026-11-29)
    "cathandling": "dataset,fold,arm,split_axis,threads,rc,test_acc,test_auc,test_logloss,train_s,wall_s,git,bin_sha,machine",
    # the other suites' cathandling tables (2026-12-03): same columns, test_rmse for the regression ones
    **{t: "dataset,fold,arm,split_axis,threads,rc," + ("test_rmse" if task == "regression" else "test_acc,test_auc,test_logloss")
       + ",train_s,wall_s,git,bin_sha,machine" for t, (_, task) in CAT_TABLES.items() if t != "cathandling"},
    "cc18": "dataset,fold,arm,threads,rc,test_acc,test_auc,test_logloss,num_trees,train_s,wall_s,git,bin_sha",
    "reg": "dataset,fold,arm,workers,split_axis,threads,rc,test_rmse,num_trees,train_s,wall_s,git,bin_sha,machine",
    # distributed W = 1..32 on the CC18 10-fold and regression suites (2026-11-21, tab:naive-dist-spo-accuracy-diminishes)
    "cc18_dist": "dataset,fold,arm,workers,split_axis,threads,rc,test_acc,test_auc,test_logloss,train_s,wall_s,git,bin_sha,machine",
    "reg_dist": "dataset,fold,arm,workers,split_axis,threads,rc,test_rmse,train_s,wall_s,git,bin_sha,machine",
    # column replication (colrep_distacc setup) on the same CC18 + regression rows (2026-11-21)
    "colrep_cc18": "dataset,fold,replication,workers,threads,rc,test_acc,test_auc,test_logloss,"
                   "num_conditions,num_oblique,num_multi_col,held_cols,train_s,wall_s,git,log,bin_sha,machine",
    "colrep_reg": "dataset,fold,replication,workers,threads,rc,test_rmse,"
                  "num_conditions,num_oblique,num_multi_col,held_cols,train_s,wall_s,git,log,bin_sha,machine",
    # colrep_distacc with --column_placement_file per (dataset, fold, W) of a colrep_<strategy> profile (2026-11-30)
    "colrep_placement": "dataset,fold,strategy,replication,workers,threads,rc,test_acc,test_auc,test_logloss,"
                        "num_conditions,num_oblique,num_multi_col,held_cols,train_s,wall_s,git,log,bin_sha,placement_sha,machine",
    # colrep_placement on the CC18 10-fold and regression rows of colrep_cc18 / colrep_reg (2026-11-30)
    "colrep_placement_cc18": "dataset,fold,strategy,replication,workers,threads,rc,test_acc,test_auc,test_logloss,"
                             "num_conditions,num_oblique,num_multi_col,held_cols,train_s,wall_s,git,log,bin_sha,placement_sha,machine",
    "colrep_placement_reg": "dataset,fold,strategy,replication,workers,threads,rc,test_rmse,"
                            "num_conditions,num_oblique,num_multi_col,held_cols,train_s,wall_s,git,log,bin_sha,placement_sha,machine",
    # single-machine virtual workers (2026-12-10): colrep_<grid> placement in train_oblique_forest, workers = virtual W
    "colrep_vw_distacc": "dataset,fold,replication,workers,threads,rc,test_acc,test_auc,test_logloss,"
                         "held_cols,train_s,wall_s,git,log,bin_sha,machine",
    "colrep_vw_cc18": "dataset,fold,replication,workers,threads,rc,test_acc,test_auc,test_logloss,"
                      "held_cols,train_s,wall_s,git,log,bin_sha,machine",
    "colrep_vw_reg": "dataset,fold,replication,workers,threads,rc,test_rmse,held_cols,train_s,wall_s,git,log,bin_sha,machine",
    "cross_network": "dataset,seed,workers,threads,trees,max_depth,rc,test_acc,test_auc,test_logloss,num_conditions,"
                     "num_oblique,num_multi_col,held_cols,ship_bytes_in,ship_bytes_out,ship_cols_in,ship_s_max,"
                     "ship_s_sum,cross_worker_splits,train_s,wall_s,git,log",
}
KEYS = {"distacc": ("dataset", "fold", "arm"), "distacc_stamped": ("dataset", "fold", "arm"), "distacc_aaspo": ("dataset", "fold", "arm"),
        "distacc_exact300": ("dataset", "fold", "arm"), "colrep_distacc": ("dataset", "fold", "workers", "replication"), "colrep_distacc_stamped": ("dataset", "fold", "workers", "replication"),
        "colrep_w32_large": ("dataset", "fold", "arm", "replication"), "colrep": ("dataset", "seed", "replication"),
        "colrep_single": ("dataset", "seed"), "cc18": ("dataset", "fold", "arm"), **{t: ("dataset", "fold", "arm") for t in CAT_TABLES}, "reg": ("dataset", "fold", "arm"),
        "cc18_dist": ("dataset", "fold", "arm"), "reg_dist": ("dataset", "fold", "arm"),
        "colrep_cc18": ("dataset", "fold", "workers", "replication"),
        "colrep_reg": ("dataset", "fold", "workers", "replication"),
        "colrep_placement": ("dataset", "fold", "strategy", "workers", "replication"),
        "colrep_placement_cc18": ("dataset", "fold", "strategy", "workers", "replication"),
        "colrep_placement_reg": ("dataset", "fold", "strategy", "workers", "replication"),
        **{t: ("dataset", "fold", "workers", "replication") for t in ("colrep_vw_distacc", "colrep_vw_cc18", "colrep_vw_reg")},
        "cross_network": ("dataset", "seed")}


def seconds(d):
    """absl duration text ("551.19ms", "1m2.5s") -> seconds."""
    unit = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9}
    parts = re.findall(r"([0-9.]+)(h|ms|us|µs|ns|m|s)", d or "")
    return round(sum(float(v) * unit[u] for v, u in parts), 3) if parts else ""


def parse_log(path, dist):
    txt = open(path, errors="replace").read()
    g = lambda pat: (re.findall(pat, txt, re.M) or [""])[-1]  # noqa: E731
    out = {}
    if dist:
        out["test_acc"], out["test_auc"] = g(r"^Accuracy: ([0-9.]+)"), g(r"^\s*auc: ([0-9.]+)")
        out["test_logloss"] = g(r"^LogLoss: *:? *([0-9.]+)")
        out["test_rmse"] = g(r"^RMSE: ([0-9.e+-]+)")  # --task REGRESSION (metric/report.cc:535)
        out["train_s"] = seconds(g(r"Training \(incl\. cache creation\) took ([0-9.a-zµ]+)"))
        c = re.search(r"Conditions: (\d+) total, (\d+) oblique, (\d+) with >1 column", txt)
        out["num_conditions"], out["num_oblique"], out["num_multi_col"] = c.groups() if c else ("", "", "")
        out["held_cols"] = ";".join(f"{o}+{r}" for o, r in re.findall(r"worker \d+: (\d+) owned \+ (\d+) replicated", txt))
        ship = re.findall(r"column-shipping:\{bytes-in:(\d+) bytes-out:(\d+) cols-in:(\d+) ship-s-max:(\S+) "
                          r"ship-s-sum:(\S+) cross-worker-splits:(\d+)\}", txt)
        if ship:  # cumulative counters: the last line is the run total
            out |= dict(zip(["ship_bytes_in", "ship_bytes_out", "ship_cols_in", "ship_s_max", "ship_s_sum",
                             "cross_worker_splits"], ship[-1]))
    else:
        m = re.findall(r"test-accuracy:(\S+) test-auc:(\S+) test-logloss:(\S+)", txt)
        out["test_acc"], out["test_auc"], out["test_logloss"] = m[-1] if m else ("", "", "")
        out["test_rmse"] = g(r"test-rmse:(\S+)")  # --task regression (2026-11-20)
        out["train_s"] = g(r"Training block took: ([0-9.e+-]+)")
        out["num_trees"] = g(r"model-num-trees:(\d+)") or g(r"Final model num-trees:(\d+)")  # first: harness >= 2026-11-04
        vw = re.findall(r"virtual worker \d+: (\d+) columns \((\d+) owned\)", txt)  # --virtual_workers lists
        out["held_cols"] = ";".join(f"{o}+{int(n) - int(o)}" for n, o in vw)
    return out


def code_pairs(cells, eval_suite=""):
    """{(train, test): categorical columns} to check (2026-12-05): params/cat_columns.json columns of each cell's own
    suite (fold-0 CC18 copies: the 10-fold section, task_<id>_ prefix dropped), on the SOURCE fold (derived arms: their
    input). Every table, whatever --cat_columns a run passes."""
    reg, tables_db = load_cat_columns(CAT_REGISTRY), evalsuite.load_db()["_driver_tables"]
    pairs = {}
    for c in cells:
        suite = eval_suite or tables_db.get(c.table, "")
        d = dict(zip(KEYS[c.table], c.key)).get("dataset", "")
        sec = reg.get(suite) or reg.get("kdd28_cc18_10fold" if suite == "kdd28_cc18_fold0" else "", {})
        cols = (sec.get(d) or sec.get(re.sub(r"^task_\d+_", "", d)) or {}).get("columns")
        if c.derived:
            tr, te = c.derived["train"], c.derived["test"]
        else:
            tr, te = evalsuite._flag(c.argv, "--train_csv"), evalsuite._flag(c.argv, "--test_csv")
        if cols and tr and te:
            pairs[(tr, te)] = cols
    return pairs


class Cell:
    def __init__(self, table, key, profile, argv, threads, weight, cost, extra, dist, work=None, expect=None):
        self.table, self.key, self.profile, self.argv, self.expect = table, key, profile, argv, expect
        self.threads, self.weight, self.cost, self.extra, self.dist, self.work = threads, weight, cost, extra, dist, work
        self.tag = "__".join(str(k) for k in key)
        self.derived = None  # {"transform", "train", "test", "manifest"}: argv trains on transforms.py output
        self.codes = None  # cathandling*: (codes_check.json, "<dataset>/fold<k>", train, test, columns) of its source fold


def replica_counts(owned, r):
    """Per-worker replica counts the binary holds: lround(float32(r) * C_w), C_w = F - owned_w (all numerical)."""
    r32 = struct.unpack("f", struct.pack("f", float(r)))[0]
    return tuple(math.floor(r32 * (sum(owned) - o) + 0.5) for o in owned)


def skip_duplicate_replica_counts(cells, owned_csvs, out):
    """Drops colrep cells whose per-worker replica counts equal a lower r's (r = 0 included) at the same dataset, fold,
    W (and strategy). Owned counts come from recorded rows' held_cols ("owned+replicated;..."). Skipped cells are listed
    in <out>/<table>/skipped_duplicate_replica_counts.csv with the r they equal."""
    owned = {}
    for path in [x for x in owned_csvs.split(",") if x]:
        for r in csv.DictReader(open(path)):
            if r.get("rc") == "0" and r.get("held_cols") and r.get("workers", "").isdigit():
                owned[(r["dataset"], r["fold"], r["workers"])] = [int(x.split("+")[0]) for x in r["held_cols"].split(";")]
    colrep = [c for c in cells if c.table.startswith("colrep_")]
    groups = collections.defaultdict(list)
    for c in colrep:
        groups[(c.table,) + tuple(str(k) for k in c.key[:-1])].append(c)
    keep, skipped, unknown = {id(c) for c in cells if not c.table.startswith("colrep_")}, collections.defaultdict(list), 0
    for g, cs in groups.items():
        d, k, w = g[1], g[2], g[-1]  # key = (dataset, fold, [strategy,] workers, replication)
        o = owned.get((d, k, w))
        if o is None or len(o) != int(w):
            unknown += 1
            keep.update(id(c) for c in cs)
            continue
        seen = {replica_counts(o, 0): 0.0}
        for c in sorted(cs, key=lambda c: c.key[-1]):
            n = replica_counts(o, c.key[-1])
            if n in seen:
                skipped[c.table].append(list(c.key) + [seen[n], ";".join(map(str, n))])
            else:
                seen[n] = c.key[-1]
                keep.add(id(c))
    for t, rows in skipped.items():
        os.makedirs(os.path.join(out, t), exist_ok=True)
        with open(os.path.join(out, t, "skipped_duplicate_replica_counts.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(list(KEYS[t]) + ["same_as_replication", "replicas_per_worker"])
            wr.writerows(rows)
    n_skip = sum(len(v) for v in skipped.values())
    print(f"skip duplicate replica counts: {n_skip} of {len(colrep)} colrep cells skipped, "
          f"{unknown} (dataset, fold, W) groups without recorded held_cols run in full", flush=True)
    return [c for c in cells if id(c) in keep]


def stop(msg):
    print(msg, file=sys.stderr)
    sys.exit(2)


def load_cat_columns(path):
    """{suite: {dataset: {"columns", "task"}}} of params/cat_columns.json, or of a flat {dataset: [columns]} file
    (the 2026-11-29 run's cat_columns.json), which is the SPAA paper eval (kdd28_tabarena33) classification."""
    j = json.load(open(path))
    if "suites" in j:
        return j["suites"]
    return {"kdd28_tabarena33": {d: {"columns": c, "task": "classification"} for d, c in j.items()}}


def cat_folds(a, ap=None):
    """{table: fold root} from --cat_folds (table=root,...; a root may hold {dataset}). cathandling defaults to --tab_folds.
    Every entry must name a cathandling table of --tables (never ignored)."""
    roots, tables = {}, a.tables.split(",")
    for x in [x for x in a.cat_folds.split(",") if x]:
        t, sep, root = x.partition("=")
        if not sep or not root or t not in CAT_TABLES or t not in tables or t in roots:
            msg = f"--cat_folds entry {x!r}: need table=root, a cathandling table of --tables, once each"
            ap.error(msg) if ap else stop(f"STOP {msg}")
        roots[t] = root
    if a.tab_folds and roots.setdefault("cathandling", a.tab_folds) != a.tab_folds and "cathandling" in tables:
        msg = "--tab_folds and --cat_folds cathandling=... name different roots: give one"
        ap.error(msg) if ap else stop(f"STOP {msg}")
    return roots


def build_cells(a):
    B = a.bin_dir
    single_bin, dist_bin = os.path.join(B, "train_oblique_forest"), os.path.join(B, "train_distributed_gbt")
    tables, cells = a.tables.split(","), []
    few_cols = set()  # (table, dataset, F, W) of column-replication cells dropped for F < W

    def single(table, key, prof, train, test, label, seed, split, model, ts, extra, cost, ydf=True):
        argv = [single_bin, "--input_mode", "csv", "--train_csv", train, "--test_csv", test, "--label_col", label,
                "--ensemble_method", "Boosting", *(["--ydf_defaults"] if ydf else []), *split, "--validation_set_ratio", "0",
                "--early_stopping", "NONE", "--num_threads", str(ts), "--seed", str(seed), "--model_out_dir", model]
        cells.append(Cell(table, key, prof, argv, ts, ts, cost, extra, False))

    def dist(table, key, prof, train, test, w, seed, aa, r, model, work, extra, cost, ship=False, label="label", task=None,
             placement=None):
        nf = shape(train)[0]
        if r is not None and 0 < nf < w:  # column replication with F < W leaves workers without columns: dropped (2026-12-03)
            few_cols.add((table, key[0], nf, w))
            return
        p = kdd28.load_profile(prof)
        spo = [] if aa else ["--sparse_oblique_num_projections_exponent", kdd28._fmt(p["spo_exponent"]),
                             "--sparse_oblique_max_num_projections", kdd28._fmt(p["spo_max_projections"]),
                             "--sparse_oblique_projection_density_factor", kdd28._fmt(p["spo_density"]),
                             f"--sparse_oblique_local_projection_count={kdd28._fmt(p['local_projection_count'])}",
                             f"--sparse_oblique_split_budget={kdd28._fmt(p['split_budget'])}",
                             "--sparse_oblique_weights", "BINARY"] + ([] if r is None else ["--column_replication", str(r)]) \
            + (["--sparse_oblique_ship_columns"] if ship else []) \
            + (["--column_placement_file", placement] if placement else [])
        argv = [dist_bin, "--alsologtostderr", "--train_csv", train, "--test_csv", test, "--label", label,
                *(["--force_numerical_features"] if p["force_numerical"] else []), "--work_dir", work,
                "--num_workers", str(w), "--num_threads", str(a.worker_threads), "--num_trees", str(p["trees"]),
                "--max_depth", str(p["max_depth"]), "--split_axis", "AXIS_ALIGNED" if aa else "SPARSE_OBLIQUE", *spo,
                f"--max_unique_values_for_discretized_numerical={p['max_unique_discretized']}", "--seed", str(seed),
                "--worker_logs=false", "--model_out_dir", model, *(["--task", task] if task else [])]
        t = w * a.worker_threads
        # the cell's own W and r, checked against the binary's effective-params line
        exp = {"workers": w, "column_replication": 0 if r is None else float(r)}
        if placement:  # the binary prints the file's sha256: drift checks pin the exact file
            exp["column_placement"] = colrep_placement.sha256(placement)
        cells.append(Cell(table, key, prof, argv, t, min(t, a.max_weight), cost, extra, True, work, exp))

    def shape(train):  # (features, rows ~ bytes / 8 B per value); (0, 0) when unreadable
        try:
            with open(train) as f:
                nf = len(f.readline().split(",")) - 1
            return nf, os.path.getsize(train) // max(1, 8 * (nf + 1))
        except OSError:
            return 0, 0

    def cost(train, aa):
        nf, n = shape(train)
        return n * (nf if aa else min(nf * nf, 6000))

    def spo_split(prof):  # explicit SPO flags of a non-default profile (the arm-(c) argv form, no --ydf_defaults)
        cp = kdd28.load_profile(prof)
        return ["--feature_split_type=Oblique", "--num_trees", str(cp["trees"]), "--numerical_split_type=Exact",
                "--num_projections_exponent", kdd28._fmt(cp["spo_exponent"]), "--max_num_projections",
                kdd28._fmt(cp["spo_max_projections"]), "--projection_density_factor", kdd28._fmt(cp["spo_density"])]

    def tab_folds():  # (dataset, fold, train, test) of tab:dist-accuracy, heaviest dataset first
        ds = sorted(os.listdir(a.tab_folds))
        ds.sort(key=lambda d: -cost(os.path.join(a.tab_folds, d, "fold0_train.csv"), False))
        for d in ds:
            for k in range(len(json.load(open(os.path.join(a.tab_folds, d, "folds.json")))["indices"])):
                yield (d, k, *(os.path.join(a.tab_folds, d, f"fold{k}_{s}.csv") for s in ("train", "test")))

    for T in [t for t in ("distacc", "distacc_stamped") if t in tables]:
        ds = sorted(os.listdir(a.tab_folds))
        ds.sort(key=lambda d: -cost(os.path.join(a.tab_folds, d, "fold0_train.csv"), False))
        wl = {x: list(map(int, a.workers.split(","))) if a.workers else kdd28.load_profile(f"{PR}.distacc_{x.lower()}")["workers"]
              for x in ("SPO", "AA")}  # each axis's own W list (kdd28_hao: AA at W = 4 only)
        for d in ds:
            nf = len(json.load(open(os.path.join(a.tab_folds, d, "folds.json")))["indices"])
            for k in range(nf):
                tr, te = (os.path.join(a.tab_folds, d, f"fold{k}_{s}.csv") for s in ("train", "test"))
                o = os.path.join(a.out, T)
                for arm in [f"single:{x}" for x in a.single_axes.split(",") if x] + [f"{w}:{x}" for x in a.dist_axes.split(",") if x for w in wl[x]]:
                    W, A = arm.split(":")
                    key, tag = (d, k, arm), f"{d}__f{k}__{W}_{A}"
                    model, c = os.path.join(o, "models", tag), cost(tr, A == "AA")
                    if W == "single":
                        prof = f"{PR}.distacc_single_{A.lower()}"
                        explicit = A == "SPO" and PR != "kdd28_ydf"
                        split = spo_split(prof) if explicit else ["--feature_split_type=Oblique"] if A == "SPO" else [SPLIT_AA]
                        single(T, key, prof, tr, te, "label", a.seed, split, model, a.single_threads,
                               {"workers": W, "split_axis": A}, c, ydf=not explicit)
                    else:
                        dist(T, key, f"{PR}.distacc_{A.lower()}", tr, te, int(W), a.seed, A == "AA", None, model,
                             os.path.join(o, "work", tag), {"workers": W, "split_axis": "AXIS_ALIGNED" if A == "AA"
                                                            else "SPARSE_OBLIQUE"}, c)
    if "distacc_aaspo" in tables:  # single-machine AA+SPO column of tab:dist-accuracy, same folds (2026-11-04)
        ds = sorted(os.listdir(a.tab_folds))
        ds.sort(key=lambda d: -cost(os.path.join(a.tab_folds, d, "fold0_train.csv"), False))
        for d in ds:
            nf = len(json.load(open(os.path.join(a.tab_folds, d, "folds.json")))["indices"])
            for k in range(nf):
                tr, te = (os.path.join(a.tab_folds, d, f"fold{k}_{s}.csv") for s in ("train", "test"))
                prof, explicit = f"{PR}.distacc_single_aa_spo", PR != "kdd28_ydf"
                split = spo_split(prof) if explicit else ["--feature_split_type=Oblique"]
                single("distacc_aaspo", (d, k, "single:AA+SPO"), prof, tr, te, "label", a.seed,
                       split + ["--oblique_also_axis_aligned"],
                       os.path.join(a.out, "distacc_aaspo", "models", f"{d}__f{k}__single_AA+SPO"), a.single_threads,
                       {"workers": "single", "split_axis": "AA+SPO"}, cost(tr, False), ydf=not explicit)
    cat_tables = [t for t in tables if t in CAT_TABLES]
    if cat_tables:  # tab:ordinal-vs-native (appendix tier): how to handle categorical features, one table per suite
        reg_cats, roots, spo = load_cat_columns(a.cat_columns), cat_folds(a), spo_split(f"{PR}.distacc_single_spo")
        covered = set(CAT_TABLES.values())
        if loose := sorted({(s_, v["task"]) for s_, ds in reg_cats.items() for v in ds.values()} - covered):
            stop(f"STOP {a.cat_columns}: (suite, task) with no cathandling table in CAT_TABLES: {loose}")
    for T in cat_tables:
        suite, task = CAT_TABLES[T]
        spec, root = evalsuite.load_suite(suite), roots[T]
        cats = {d: v["columns"] for d, v in reg_cats.get(suite, {}).items() if v["task"] == task}
        if not cats:
            stop(f"STOP {T}: {a.cat_columns} lists no {task} dataset of suite {suite}")
        if bad := sorted(set(cats) - set(spec["datasets"])):
            stop(f"STOP {T}: {a.cat_columns} lists datasets outside suite {suite}: {bad}")
        # derived folds of the SPAA paper eval keep their 2026-11-29 layout, the other suites get <derived_root>/<suite>
        droot = a.derived_root if T == "cathandling" else os.path.join(a.derived_root, suite)
        listed = None  # datasets --only / --exclude / --dataset_list drop are not read (main() drops their cells)
        if a.dataset_list:
            import dataset_lists
            listed = dataset_lists.members_for_suite(dataset_lists.resolve(a.dataset_list), a.eval_suite or suite)
        folds = []
        for d in cats:
            if (a.only and not any(o in d for o in a.only.split(","))) or \
               (a.exclude and any(o in d for o in a.exclude.split(","))) or (listed is not None and d not in listed):
                continue
            base = root.format(dataset=d)
            fs = [(k, *(os.path.join(base, spec["files"][s].format(dataset=d, fold=k)) for s in ("train", "test")))
                  for k in spec["datasets"][d]]
            folds.append((d, fs))
        folds.sort(key=lambda x: -cost(x[1][0][1], False))  # heaviest dataset first
        for d, fs in folds:
            meta = os.path.join(root.format(dataset=d), d, "meta.json")
            if not spec.get("label_col") and not os.path.exists(meta):
                stop(f"STOP {T} {d}: suite {suite} has no label_col and {meta} is missing")
            lbl = spec.get("label_col") or json.load(open(meta))["label_col"]
            try:  # the native arms name columns: they must be in the header (unreadable files: the pre-flight stops)
                with open(fs[0][1]) as f:
                    hdr = f.readline().strip().split(",")
            except OSError:
                hdr = []
            if hdr != [""] and hdr and (miss := [c for c in cats[d] if c not in hdr]):
                stop(f"STOP {T} {d}: {len(miss)} categorical columns not in {fs[0][1]}: {miss[:5]}")
            for k, tr, te in fs:
                for arm in a.cat_arms.split(","):
                    aa, how = arm.startswith("aa_"), arm.split("_", 1)[1]
                    extra, t, ctr, cte = [], CAT_TRANSFORM.get(how), tr, te
                    if how in ("native", "native_cat"):  # YDF CATEGORICAL columns, fold files as in the suite
                        extra = ["--categorical_columns", ",".join(cats[d])] + ([] if aa else ["--oblique_categorical_axis_aligned"])
                    elif t:  # trains on transforms.py output, the suite's folds stay the checked source
                        ctr, cte = (os.path.join(droot, t, spec["files"][s].format(dataset=d, fold=k)) for s in ("train", "test"))
                    single(T, (d, k, arm), f"{PR}.distacc_single_{'aa' if aa else 'spo'}", ctr, cte, lbl, a.seed,
                           ([SPLIT_AA] if aa else spo) + extra + (["--task", "regression"] if task == "regression" else []),
                           os.path.join(a.out, T, "models", f"{d}__f{k}__{arm}"), a.single_threads,
                           {"split_axis": "AA" if aa else "SPO"}, cost(tr, aa) * (3 if task == "regression" else 1), ydf=aa)
                    if t:
                        cells[-1].derived = {"transform": t, "train": tr, "test": te,
                                             "manifest": os.path.join(droot, t, transforms.MANIFEST)}
                    cells[-1].codes = (os.path.join(droot, transforms.CODES), f"{d}/fold{k}", tr, te, cats[d])
    if "distacc_exact300" in tables:  # arm (c) of tab:cc18-aa-spo (run_cc18_aa_spo_gbt.sh:24 flags), same folds
        split = spo_split(f"{PR}.distacc_single_spo_harness_exact300")
        for d, k, tr, te in tab_folds():
            single("distacc_exact300", (d, k, "single:SPO-harness-exact300"), f"{PR}.distacc_single_spo_harness_exact300",
                   tr, te, "label", a.seed, split, os.path.join(a.out, "distacc_exact300", "models", f"{d}__f{k}__single_SPO_h300"),
                   a.single_threads, {"workers": "single", "split_axis": "SPARSE_OBLIQUE"}, cost(tr, False), ydf=False)
    if "reg" in tables:  # regression sets, single machine (2026-11-20): distacc_single_* settings + --task regression
        for d, k, tr, te in tab_folds():
            for A in a.reg_arms.split(","):
                prof = f"{PR}.distacc_single_{A.lower().replace('+', '_')}"
                explicit = A != "AA" and PR != "kdd28_ydf"
                split = (spo_split(prof) if explicit else ["--feature_split_type=Oblique"]) if A != "AA" else [SPLIT_AA]
                split += ["--oblique_also_axis_aligned"] if A == "AA+SPO" else []
                single("reg", (d, k, f"single:{A}"), prof, tr, te, "label", a.seed, split + ["--task", "regression"],
                       os.path.join(a.out, "reg", "models", f"{d}__f{k}__single_{A}"), a.single_threads,
                       {"workers": "single", "split_axis": A}, cost(tr, A == "AA") * 3, ydf=not explicit)
    def dist_arms(d, k, tr, te, table, label, task):  # W = 1..32 of each --dist_axes axis (profile distacc_* W lists)
        for x in [x for x in a.dist_axes.split(",") if x]:
            ws = list(map(int, a.workers.split(","))) if a.workers else kdd28.load_profile(f"{PR}.distacc_{x.lower()}")["workers"]
            for w in ws:
                tag = f"{d}__f{k}__{w}_{x}"
                dist(table, (d, k, f"{w}:{x}"), f"{PR}.distacc_{x.lower()}", tr, te, w, a.seed, x == "AA", None,
                     os.path.join(a.out, table, "models", tag), os.path.join(a.out, table, "work", tag),
                     {"workers": w, "split_axis": "AXIS_ALIGNED" if x == "AA" else "SPARSE_OBLIQUE"},
                     cost(tr, x == "AA") * (3 if task else 1), label=label, task=task)
    def rtag(r):  # 2 decimals as before (dir names unchanged), more only when needed (0.075 -> 0.075, not 0.07)
        return f"{r:.2f}" if round(r, 2) == r else f"{r:g}"

    def colrep_tag(d, k, w, r):  # W = 4 keeps its pre-2026-11-21 model dir name
        return f"{d}__f{k}__r{rtag(r)}" if w == 4 else f"{d}__f{k}__w{w}__r{rtag(r)}"

    # --colrep_grid picks the random arm colrep_<grid> (default the alias colrep_distacc_spo), stamped by its current name.
    colrep_arm = kdd28.load_profile(f"{PR}.colrep_{a.colrep_grid or 'distacc_spo'}")["profile"] \
        if set(tables) & {"colrep_cc18", "colrep_reg", "colrep_distacc", "colrep_distacc_stamped"} else None

    def colrep_arms(d, k, tr, te, table, label, task):  # colrep arm: each W, r > 0 (r = 0 = the dist cell at W)
        cp = kdd28.load_profile(colrep_arm)
        for w in (list(map(int, a.workers.split(","))) if a.workers else cp["workers"]):
            for r in [r for r in cp["column_replication"] if r > 0]:
                tag = colrep_tag(d, k, w, r)
                dist(table, (d, k, w, float(r)), colrep_arm, tr, te, w, a.seed, False, r,
                     os.path.join(a.out, table, "models", tag), os.path.join(a.out, table, "work", tag),
                     {}, cost(tr, False) * (3 if task else 1), label=label, task=task)
    if "colrep_cc18" in tables:
        for d in sorted(x for x in os.listdir(a.cc18_10fold) if os.path.isdir(os.path.join(a.cc18_10fold, x))):
            lbl = json.load(open(os.path.join(a.cc18_10fold, d, "meta.json")))["label_col"]
            for k in kdd28.load_profile(f"{PR}.cc18_aa")["folds"]:
                tr, te = (os.path.join(a.cc18_10fold, d, f"fold{k}_{s}.csv") for s in ("train", "test"))
                colrep_arms(d, k, tr, te, "colrep_cc18", lbl, None)
    if "colrep_reg" in tables:
        for d, k, tr, te in tab_folds():
            colrep_arms(d, k, tr, te, "colrep_reg", "label", "REGRESSION")
    def vw_arms(d, k, tr, te, table, label, task):  # single machine, --virtual_workers W at every r of colrep_vw_<grid>
        prof = f"{PR}.colrep_vw_{a.colrep_grid or 'w16_r0_to_100pct'}"
        vp = kdd28.load_profile(prof)
        nf = shape(tr)[0]
        for w in (list(map(int, a.workers.split(","))) if a.workers else vp["virtual_workers"]):
            if 0 < nf < w:  # as the distributed colrep cells: no worker without columns
                few_cols.add((table, d, nf, w))
                continue
            for r in vp["virtual_column_replication"]:
                single(table, (d, k, w, float(r)), vp["profile"], tr, te, label, a.seed,
                       spo_split(prof) + ["--virtual_workers", str(w), "--virtual_column_replication", str(r)]
                       + (["--task", "regression"] if task else []),
                       os.path.join(a.out, table, "models", f"{d}__f{k}__vw{w}__r{rtag(r)}"), a.single_threads, {},
                       cost(tr, False) * (3 if task else 1), ydf=False)
                cells[-1].expect = {"virtual_workers": w, "virtual_column_replication": float(r)}
    if "colrep_vw_distacc" in tables:
        for d, k, tr, te in tab_folds():
            vw_arms(d, k, tr, te, "colrep_vw_distacc", "label", None)
    if "colrep_vw_cc18" in tables:
        for d in sorted(x for x in os.listdir(a.cc18_10fold) if os.path.isdir(os.path.join(a.cc18_10fold, x))):
            lbl = json.load(open(os.path.join(a.cc18_10fold, d, "meta.json")))["label_col"]
            for k in kdd28.load_profile(f"{PR}.cc18_aa")["folds"]:
                tr, te = (os.path.join(a.cc18_10fold, d, f"fold{k}_{s}.csv") for s in ("train", "test"))
                vw_arms(d, k, tr, te, "colrep_vw_cc18", lbl, None)
    if "colrep_vw_reg" in tables:
        for d, k, tr, te in tab_folds():
            vw_arms(d, k, tr, te, "colrep_vw_reg", "label", "regression")
    if "cc18_dist" in tables:  # CC18 10 folds, distributed (2026-11-21)
        ds = sorted(d for d in os.listdir(a.cc18_10fold) if os.path.isdir(os.path.join(a.cc18_10fold, d)))
        ds.sort(key=lambda d: -cost(os.path.join(a.cc18_10fold, d, "fold0_train.csv"), False))
        for d in ds:
            lbl = json.load(open(os.path.join(a.cc18_10fold, d, "meta.json")))["label_col"]
            for k in kdd28.load_profile(f"{PR}.cc18_aa")["folds"]:
                tr, te = (os.path.join(a.cc18_10fold, d, f"fold{k}_{s}.csv") for s in ("train", "test"))
                dist_arms(d, k, tr, te, "cc18_dist", lbl, None)
    if "reg_dist" in tables:  # regression sets, distributed (2026-11-21), test RMSE
        for d, k, tr, te in tab_folds():
            dist_arms(d, k, tr, te, "reg_dist", "label", "REGRESSION")
    for T in [t for t in ("colrep_distacc", "colrep_distacc_stamped") if t in tables]:  # r = 0 only for --colrep_r0
        cp = kdd28.load_profile(colrep_arm)
        r0 = {tuple(x.rsplit(":", 1)) for x in a.colrep_r0.split(",") if x}
        o = os.path.join(a.out, T)
        for d, k, tr, te in tab_folds():
            for w in (list(map(int, a.workers.split(","))) if a.workers else cp["workers"]):
                for r in cp["column_replication"]:
                    if r == 0 and (d, str(k)) not in r0:
                        continue
                    tag = colrep_tag(d, k, w, r)
                    dist(T, (d, k, w, float(r)), colrep_arm, tr, te, w, a.seed, False, r,
                         os.path.join(o, "models", tag), os.path.join(o, "work", tag), {}, cost(tr, False))
    def cc18_folds():  # (dataset, fold, train, test, label) of the CC18 10-fold suite
        for d in sorted(x for x in os.listdir(a.cc18_10fold) if os.path.isdir(os.path.join(a.cc18_10fold, x))):
            lbl = json.load(open(os.path.join(a.cc18_10fold, d, "meta.json")))["label_col"]
            for k in kdd28.load_profile(f"{PR}.cc18_aa")["folds"]:
                yield (d, k, *(os.path.join(a.cc18_10fold, d, f"fold{k}_{s}.csv") for s in ("train", "test")), lbl)

    placement_sources = {"colrep_placement": (lambda: ((*f, "label") for f in tab_folds()), None),
                         "colrep_placement_cc18": (cc18_folds, None),
                         "colrep_placement_reg": (lambda: ((*f, "label") for f in tab_folds()), "REGRESSION")}
    for T in [t for t in placement_sources if t in tables]:  # colrep_<strategy>: <placement_root>/<strategy>/<ds>__f<k>__w<W>.tsv
        folds, task = placement_sources[T]
        missing, o, profs, tr_sha = [], os.path.join(a.out, T), {}, {}
        for strat in a.placement_strategies.split(","):
            profs[strat] = kdd28.load_profile(f"{PR}.colrep_{strat}" + (f"_{a.colrep_grid}" if a.colrep_grid else ""))
            if profs[strat].get("column_placement") != strat:
                stop(f"STOP {profs[strat]['profile']}: column_placement={profs[strat].get('column_placement')!r}")
        listed = None
        if a.dataset_list:  # main() keeps only the list's datasets: demand placement files for those only
            import dataset_lists
            suite = a.eval_suite or evalsuite.load_db()["_driver_tables"].get(T)
            listed = dataset_lists.members_for_suite(dataset_lists.resolve(a.dataset_list), suite) if suite else set()
        for d, k, tr, te, lbl in folds():  # datasets outer, strategies and W, r inner
            # --only / --exclude drop cells later: do not demand placement files for datasets they drop.
            if (a.only and not any(o in d for o in a.only.split(","))) or \
               (a.exclude and any(o in d for o in a.exclude.split(","))) or (listed is not None and d not in listed):
                continue
            for strat, cp in profs.items():
                prof = cp["profile"]
                for w in (list(map(int, a.workers.split(","))) if a.workers else cp["workers"]):
                    f = os.path.join(a.placement_root, strat, f"{d}__f{k}__w{w}.tsv")
                    try:
                        man = json.load(open(f + ".manifest.json"))
                    except OSError:
                        missing.append(f)
                        continue
                    if man["strategy"] != strat or man["placement"]["sha256"] != colrep_placement.sha256(f):
                        stop(f"STOP {f}: manifest strategy/sha256 does not match the file (rerun make_placement.py)")
                    # Leakage guard: scored on this cell's training fold and made for this W.
                    tr_sha[tr] = tr_sha.get(tr) or colrep_placement.sha256(tr)
                    if man.get("num_workers") != w or man.get("inputs", {}).get("train_csv", {}).get("sha256") != tr_sha[tr]:
                        stop(f"STOP {f}: manifest num_workers / train_csv sha256 does not match W={w} and {tr}")
                    for r in [r for r in cp["column_replication"] if r > 0]:
                        tag = f"{d}__f{k}__{strat}__w{w}__r{rtag(r)}"
                        dist(T, (d, k, strat, w, float(r)), prof, tr, te, w, a.seed, False, r,
                             os.path.join(o, "models", tag), os.path.join(o, "work", tag), {},
                             cost(tr, False) * (3 if task else 1), label=lbl, task=task, placement=f)
        if missing:
            stop(f"STOP {T}: {len(missing)} placement files missing (make_placement.py), e.g. {missing[0]}")
    if "colrep_w32_large" in tables:  # colrep_distacc setup at W = 32 on large sets with a shipped test set (2026-11-04)
        cp = kdd28.load_profile(f"{PR}.colrep_w32_large_spo")
        o = os.path.join(a.out, "colrep_w32_large")
        for spec in a.large_csvs.split(","):
            d, tr, te, lbl = re.match(r"([^=]+)=([^:]+):([^:]+):(.+)", spec).groups()
            single("colrep_w32_large", (d, 0, "single:SPO", ""), f"{PR}.colrep_w32_large_single_spo", tr, te, lbl, 1,
                   ["--feature_split_type=Oblique"], os.path.join(o, "models", f"{d}__single_SPO"), a.single_threads,
                   {"workers": "single"}, cost(tr, False))
            for r in cp["column_replication"]:
                tag = f"{d}__r{r:.2f}"
                dist("colrep_w32_large", (d, 0, f"{cp['workers'][0]}:SPO", float(r)), f"{PR}.colrep_w32_large_spo", tr, te,
                     cp["workers"][0], 1, False, r, os.path.join(o, "models", tag), os.path.join(o, "work", tag),
                     {"workers": cp["workers"][0]}, cost(tr, False), label=lbl)
    if "colrep" in tables:
        cp = kdd28.load_profile(f"{PR}.colrep_spo")
        sp = kdd28.load_profile(f"{PR}.colrep_single_spo")
        ds = sorted(d for d in os.listdir(a.cc18_fold0) if os.path.isdir(os.path.join(a.cc18_fold0, d)))
        ds.sort(key=lambda d: -cost(os.path.join(a.cc18_fold0, d, "train.csv"), False))
        for d in ds:
            tr, te = os.path.join(a.cc18_fold0, d, "train.csv"), os.path.join(a.cc18_fold0, d, "test.csv")
            for s in cp["seeds"]:
                for r in cp["column_replication"]:
                    o, tag = os.path.join(a.out, "colrep"), f"{d}__s{s}__r{r:.2f}"
                    dist("colrep", (d, s, float(r)), f"{PR}.colrep_spo", tr, te, cp["workers"][0], s, False, r,
                         os.path.join(o, "models", tag), os.path.join(o, "work", tag),
                         {"workers": cp["workers"][0], "trees": cp["trees"], "max_depth": cp["max_depth"]}, cost(tr, False))
            for s in sp["seeds"]:
                o = os.path.join(a.out, "colrep_single")
                single("colrep_single", (d, s), f"{PR}.colrep_single_spo", tr, te, "label", s,
                       ["--feature_split_type=Oblique"], os.path.join(o, "models", f"{d}__s{s}"), a.single_threads,
                       {}, cost(tr, False))
    if "cross_network" in tables:
        xp = kdd28.load_profile(f"{PR}.cross_network_ship")
        assert xp["column_shipping"] is True and xp["column_replication"] == 0
        ds = sorted(d for d in os.listdir(a.cc18_fold0) if os.path.isdir(os.path.join(a.cc18_fold0, d)))
        ds.sort(key=lambda d: -cost(os.path.join(a.cc18_fold0, d, "train.csv"), False))
        for d in ds:
            tr, te = os.path.join(a.cc18_fold0, d, "train.csv"), os.path.join(a.cc18_fold0, d, "test.csv")
            for s in xp["seeds"]:
                o, tag = os.path.join(a.out, "cross_network"), f"{d}__s{s}__ship"
                dist("cross_network", (d, s), f"{PR}.cross_network_ship", tr, te, xp["workers"][0], s, False, None,
                     os.path.join(o, "models", tag), os.path.join(o, "work", tag),
                     {"workers": xp["workers"][0], "trees": xp["trees"], "max_depth": xp["max_depth"]}, cost(tr, False), ship=True)
    if "cc18" in tables:
        ds = sorted(d for d in os.listdir(a.cc18_10fold) if os.path.isdir(os.path.join(a.cc18_10fold, d)))
        ds.sort(key=lambda d: -cost(os.path.join(a.cc18_10fold, d, "fold0_train.csv"), False))
        explicit = PR != "kdd28_ydf"  # kdd28_hao: explicit SPO flags, as in distacc (seed via --seed since 2026-11-20)
        spo = lambda arm: spo_split(f"{PR}.{arm}") if explicit else ["--feature_split_type=Oblique"]  # noqa: E731
        arms = {"cc18_aa": [SPLIT_AA], "cc18_spo": spo("cc18_spo"),
                "cc18_aa_spo": spo("cc18_aa_spo") + ["--oblique_also_axis_aligned"]}
        arms = {k: v for k, v in arms.items() if k in a.cc18_arms.split(",")}  # --cc18_arms (2026-12-19): subset, e.g. timing
        for d in ds:
            lbl = json.load(open(os.path.join(a.cc18_10fold, d, "meta.json")))["label_col"]
            for k in kdd28.load_profile(f"{PR}.cc18_aa")["folds"]:
                tr, te = (os.path.join(a.cc18_10fold, d, f"fold{k}_{s}.csv") for s in ("train", "test"))
                for arm, split in arms.items():
                    single("cc18", (d, k, arm), f"{PR}.{arm}", tr, te, lbl, a.seed, split,
                           os.path.join(a.out, "cc18", "models", f"{d}__f{k}__{arm}"), a.single_threads, {},
                           cost(tr, arm == "cc18_aa"), ydf=not (explicit and arm != "cc18_aa"))
    for t, d, nf, w in sorted(few_cols):
        print(f"NOTE {t}: {d} dropped at W = {w}: F = {nf} < W columns (no column-replication cell runs with idle workers)",
              file=sys.stderr)
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin_dir", required=True, help="dir with train_oblique_forest and train_distributed_gbt")
    ap.add_argument("--tab_folds", default="", help="TabArena/TabReD folds (<ds>/fold<k>_{train,test}.csv)")
    ap.add_argument("--cc18_fold0", default="", help="prep_cc18_fold0.py output (task_*/train.csv)")
    ap.add_argument("--cc18_10fold", default="", help="run_cc18_aa_spo_gbt.sh data/ (<ds>/fold<k>_*.csv, meta.json)")
    ap.add_argument("--tables", default="distacc,colrep,cc18")
    ap.add_argument("--cpus", type=int, default=os.cpu_count())
    # TODO is this thread count maximizing utilization when measuring runtime? OK for accuracy
    ap.add_argument("--single_threads", type=int, default=4, help="train_oblique_forest --num_threads (model changes based on it - GBT parallelism has seed difference. Only RF is same)")
    # TODO is this thread count maximizing utilization when measuring runtime? OK for accuracy
    ap.add_argument("--worker_threads", type=int, default=2, help="threads per in-process worker (model depends on it)")
    ap.add_argument("--max_weight", type=int, default=16, help="CPU slots one cell may claim at most")
    ap.add_argument("--git", default="")
    ap.add_argument("--machine", default="", help="machine note for the 'machine' column (2026-11-04 tables)")
    ap.add_argument("--colrep_r0", default="", help="colrep_distacc: dataset:fold,... that also run r = 0 (identity check)")
    ap.add_argument("--large_csvs", default="", help="colrep_w32_large: name=train.csv:test.csv:label_col,...")
    ap.add_argument("--eval_suite", default="", help="eval suite for every table (default: eval_suites.json _driver_tables)")
    ap.add_argument("--work_root", default="", help="parent of the per-cell dataset-cache work dirs (default: <out>/<table>)")
    ap.add_argument("--mem_budget_gb", type=float, default=0, help="RAM budget for concurrent cells (0 = off), see --mem_per_copy_gb")
    ap.add_argument("--mem_per_copy_gb", type=float, default=0, help="RAM of one worker's full column copy (epsilon: ~12.2)")
    ap.add_argument("--mem_fixed_gb", type=float, default=0, help="RAM per cell on top (dataset cache in /dev/shm)")
    ap.add_argument("--done_csvs", default="", help="table=results.csv,...: rc = 0 rows of --seed there count as done "
                    "(new rows still go to --out)")
    ap.add_argument("--only", default="", help="comma list of dataset substrings")
    ap.add_argument("--exclude", default="", help="comma list of dataset substrings to skip (applied after --only)")
    ap.add_argument("--dataset_list", default="", help="<name>@<version> of params/dataset_lists.json: run exactly its datasets "
                    "of each table's suite, exit 2 when one has no cell (not with --only/--exclude)")
    ap.add_argument("--size", default="", choices=["", "small", "large"], help="with --dataset_list: only that runtime class "
                    "(params/dataset_runtime.json)")
    ap.add_argument("--workers", default="", help="distacc, dist and colrep tables: comma list of W replacing the profile's workers")
    ap.add_argument("--reg_arms", default="SPO,AA,AA+SPO", help="reg: single-machine arms (SPO, AA, AA+SPO)")
    ap.add_argument("--cc18_arms", default="cc18_aa,cc18_spo,cc18_aa_spo", help="cc18: arms to run (default all three)")
    ap.add_argument("--dist_axes", default="SPO,AA", help="distacc: distributed split axes to run (SPO, AA)")
    ap.add_argument("--profile", default="kdd28_ydf", choices=["kdd28_ydf", "kdd28_hao"], help="kdd28_ydf or kdd28_hao (arms <profile>.distacc_* etc.)")
    ap.add_argument("--seed", type=int, default=1, help="distacc, distacc_aaspo, distacc_exact300, colrep_distacc, cc18 seed")
    ap.add_argument("--single_axes", default="SPO,AA", help="distacc: single-machine split axes to run (SPO, AA, or empty)")
    ap.add_argument("--cat_columns", default=CAT_REGISTRY, help="cathandling*: params/cat_columns.json, or a flat JSON "
                    "{dataset: [categorical feature columns]} of the SPAA paper eval")
    ap.add_argument("--cat_folds", default="", help="cathandling*: table=fold root,... (a root may hold {dataset}); "
                    "cathandling defaults to --tab_folds")
    ap.add_argument("--cat_arms", default=",".join(CAT_ARMS), help="cathandling arms")
    ap.add_argument("--colrep_grid", default="", help="colrep tables: arm colrep_<grid> (random) and colrep_<strategy>_<grid> "
                    "(placement) of the profile, e.g. w16_r0_to_25pct. Default: colrep_distacc_spo / colrep_<strategy>")
    ap.add_argument("--skip_duplicate_replica_counts", default="", help="comma list of results CSVs whose held_cols give "
                    "the owned columns per (dataset, fold, W): skip colrep cells whose replica counts equal a lower r's")
    ap.add_argument("--placement_root", default="", help="colrep_placement: <root>/<strategy>/<ds>__f<k>__w<W>.tsv (make_placement.py)")
    ap.add_argument("--placement_strategies", default="prior_model_gain,column_correlation",
                    help="colrep_placement: strategies, profile <profile>.colrep_<strategy> each")
    ap.add_argument("--derived_root", default="", help="cathandling*: transforms.py apply --out dir (dropped / mean-label "
                    "arms). cathandling reads <root>/<transform>, the other tables <root>/<suite>/<transform>")
    a = ap.parse_args()
    global PR
    PR = a.profile
    need = {"distacc": "tab_folds", "distacc_stamped": "tab_folds", "distacc_aaspo": "tab_folds", "distacc_exact300": "tab_folds",
            "colrep_distacc": "tab_folds", "colrep_distacc_stamped": "tab_folds", "reg": "tab_folds", "reg_dist": "tab_folds", "cc18_dist": "cc18_10fold",
            "colrep_reg": "tab_folds", "colrep_cc18": "cc18_10fold", **{t: "cat_columns" for t in CAT_TABLES},
            "colrep_w32_large": "large_csvs", "colrep": "cc18_fold0", "cross_network": "cc18_fold0", "cc18": "cc18_10fold",
            "colrep_placement": "placement_root", "colrep_placement_cc18": "placement_root", "colrep_placement_reg": "placement_root",
            "colrep_vw_distacc": "tab_folds", "colrep_vw_cc18": "cc18_10fold", "colrep_vw_reg": "tab_folds"}
    for t in a.tables.split(","):
        if t not in need:
            ap.error(f"unknown table {t!r} (known: {', '.join(need)})")
        if not getattr(a, need[t]):
            ap.error(f"--tables {t} needs --{need[t]}")
    for t, src in (("colrep_placement", "tab_folds"), ("colrep_placement_cc18", "cc18_10fold"), ("colrep_placement_reg", "tab_folds")):
        if t in a.tables.split(",") and (a.profile != "kdd28_hao" or not getattr(a, src)):
            ap.error(f"--tables {t} needs --profile kdd28_hao and --{src}")
    cat_t = [t for t in a.tables.split(",") if t in CAT_TABLES]
    stray = [f for f, v in (("--cat_folds", a.cat_folds), ("--derived_root", a.derived_root),
                            ("--cat_columns", a.cat_columns != CAT_REGISTRY), ("--cat_arms", a.cat_arms != ",".join(CAT_ARMS))) if v]
    if stray and not cat_t:
        ap.error(f"{', '.join(stray)}: only for cathandling* tables, none in --tables")
    if cat_t:
        if a.profile != "kdd28_hao":
            ap.error(f"--tables {','.join(cat_t)} needs --profile kdd28_hao")
        if miss := [t for t in cat_t if t not in cat_folds(a, ap)]:
            ap.error(f"--tables {','.join(miss)}: no fold root (--cat_folds table=root, cathandling also --tab_folds)")
        if set(a.cat_arms.split(",")) - set(CAT_ARMS_KNOWN):
            ap.error(f"--cat_arms: unknown arm in {a.cat_arms!r} (known: {', '.join(CAT_ARMS_KNOWN)})")
        if not a.derived_root:
            ap.error("--tables cathandling* needs --derived_root (transforms.py check-codes, and apply for dropped / meanlabel)")
    if not a.cc18_arms or set(a.cc18_arms.split(",")) - {"cc18_aa", "cc18_spo", "cc18_aa_spo"}:
        ap.error(f"--cc18_arms takes cc18_aa, cc18_spo, cc18_aa_spo, got {a.cc18_arms!r}")
    if set(a.reg_arms.split(",")) - {"SPO", "AA", "AA+SPO"}:
        ap.error(f"--reg_arms takes SPO, AA, AA+SPO, got {a.reg_arms!r}")
    if set(a.dist_axes.split(",")) - {"SPO", "AA", ""} or set(a.single_axes.split(",")) - {"SPO", "AA", ""}:
        ap.error(f"--dist_axes/--single_axes take SPO and/or AA, got {a.dist_axes!r}/{a.single_axes!r}")
    if a.dataset_list and (a.only or a.exclude):
        ap.error("--dataset_list runs a whole list: no --only/--exclude (use --size, or pin another version)")
    if a.size and not a.dataset_list:
        ap.error("--size needs --dataset_list")
    cells = build_cells(a)
    if a.work_root:  # dataset caches are scratch (deleted after each cell), e.g. /dev/shm when the disk is short
        for c in cells:
            if c.work:
                c.work = os.path.join(a.work_root, c.table, os.path.basename(c.work))
                c.argv[c.argv.index("--work_dir") + 1] = c.work
    if a.only:
        cells = [c for c in cells if any(o in c.key[0] for o in a.only.split(","))]
    if a.exclude:
        cells = [c for c in cells if not any(o in c.key[0] for o in a.exclude.split(","))]
    if a.dataset_list:  # exact names, every listed dataset must have cells (dataset_lists.py)
        import dataset_lists
        db = evalsuite.load_db()
        cells = dataset_lists.filter_cells(cells, a.dataset_list, lambda t: a.eval_suite or db["_driver_tables"].get(t),
                                           size=a.size or None, db=db)
    if gate := [c for c in cells if c.codes]:  # categorical columns must be integer codes (transforms.py check-codes)
        os.makedirs(a.out, exist_ok=True)
        sha = evalsuite.ShaCache(os.path.join(a.out, "eval_sha_cache.json")).get_many([f for c in gate for f in c.codes[2:4]])
        bad = {}
        for c in gate:
            path, key, tr, te, cols = c.codes
            if (c.table, key) not in bad and (why := transforms.codes_ok(path, key, sha.get(tr), sha.get(te), cols)):
                bad[(c.table, key)] = why
        if bad:
            stop(f"STOP {len(bad)} folds fail the categorical-code check, e.g.\n  "
                 + "\n  ".join(f"{t}: {w}" for (t, _), w in list(bad.items())[:10]))
    bin_sha = {}  # per binary: distributed cells stamp train_distributed_gbt's sha (2026-11-21)
    for dist_cell, b in ((False, "train_oblique_forest"), (True, "train_distributed_gbt")):
        try:
            bin_sha[dist_cell] = subprocess.run(["sha256sum", os.path.join(a.bin_dir, b)], capture_output=True,
                                                text=True).stdout[:12]
        except OSError:
            bin_sha[dist_cell] = ""
    lock, done, csvs, eval_cols, stamp_w = threading.Lock(), {}, {}, {}, {}
    for t in {c.table for c in cells}:
        os.makedirs(os.path.join(a.out, t, "logs"), exist_ok=True)
        path = csvs[t] = os.path.join(a.out, t, "results.csv")
        if subprocess.run([sys.executable, kdd28.__file__, "require-stamped", path, "--allow-v1"]).returncode:
            sys.exit(2)
        cols = ROWS[t].split(",")
        if os.path.exists(path):
            with open(path) as f:  # CSVs started before oblique_also_axis_aligned keep their (shorter) stamp
                stamp_w[t] = kdd28.stamp_width(f.readline().strip().split(","))
            for r in csv.DictReader(open(path)):
                if r["rc"] == "0":
                    done[(t,) + tuple(r[k] for k in KEYS[t])] = 1
        else:
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(cols + kdd28.stamp_columns(cols) + evalsuite.COLUMNS)
            stamp_w[t] = len(kdd28.STAMP)
        with open(path) as f:  # CSVs started before 2026-11-04 keep their header, rows stay eval-unstamped
            eval_cols[t] = f.readline().strip().split(",")[-len(evalsuite.COLUMNS):] == evalsuite.COLUMNS
        if not eval_cols[t]:
            evalsuite.warn(f"{path}: no eval-suite columns (recorded before 2026-11-04), new rows unstamped eval")
    for spec in [x for x in a.done_csvs.split(",") if x]:  # cells already measured elsewhere (same --seed rows only)
        t, path = spec.split("=", 1)
        for r in csv.DictReader(open(path)):
            if r["rc"] == "0" and r.get("seed", str(a.seed)) == str(a.seed):
                done[(t,) + tuple(r[k] for k in KEYS[t])] = 1
    if a.skip_duplicate_replica_counts:  # same per-worker replica counts = same replicas (prefix of one ranking)
        cells = skip_duplicate_replica_counts(cells, a.skip_duplicate_replica_counts, a.out)
    todo = [c for c in cells if (c.table,) + tuple(str(k) for k in c.key) not in done]
    print(f"{len(cells)} cells, {len(cells) - len(todo)} done, {len(todo)} to run on {a.cpus} CPU slots", flush=True)
    pre = set()
    for c in todo:  # pre-flight per profile: first cell's argv + --print_params_only, exit 2 on drift
        if c.profile not in pre:
            pre.add(c.profile)
            kdd28.preflight(c.argv, c.profile, os.path.join(a.out, c.table, "logs", f"preflight_{c.profile}.log"),
                            expect=c.expect)
    # stub: check_argv_equivalence.sh only (env flag + shell-stub binaries), rows stamped argv-check-stub
    stub = evalsuite.stub_mode(os.path.join(a.bin_dir, "train_oblique_forest"))
    ev = evalsuite.driver_preflight([(c.table, dict(zip(KEYS[c.table], c.key)), c.argv, c.derived) for c in cells],
                                    os.path.join(a.out, "eval_sha_cache.json"), a.eval_suite or None, stub=stub)
    if not stub:  # every table (2026-12-05): no categorical NaN as a mean code may reach a model, whatever prep built the folds
        pairs = code_pairs(cells, a.eval_suite)
        if pairs:
            sha = evalsuite.ShaCache(os.path.join(a.out, "eval_sha_cache.json")).get_many([f for pr in pairs for f in pr])
            if bad := transforms.codes_guard(pairs, sha):
                stop(f"STOP {len(bad)} folds hold non-integer categorical codes (categorical NaN filled with a mean? "
                     "rebuild the folds: the training-fold most frequent category), e.g.\n  "
                     + "\n  ".join(f"{tr}: {b}" for (tr, _), b in list(bad.items())[:10]))
            print(f"OK categorical codes: {len(pairs)} folds integer-coded (params/cat_columns.json)")
    left = {t: sum(1 for c in todo if c.table == t) for t in csvs}
    fails = {t: 0 for t in csvs}
    cv, state = threading.Condition(), {"free": a.cpus, "stop": False, "running": 0, "mem": a.mem_budget_gb or 1e18}

    def run(c):
        log = os.path.join(a.out, c.table, "logs", c.tag + ".log")
        if c.work:
            shutil.rmtree(c.work, ignore_errors=True)
        t0, rc = time.time(), -1
        try:
            with open(log, "w") as lf:
                lf.write("# " + " ".join(c.argv) + "\n")
                lf.flush()
                rc = subprocess.run(c.argv, stdout=lf, stderr=subprocess.STDOUT).returncode
            wall = round(time.time() - t0, 2)
            m = parse_log(log, c.dist)
            if c.work:
                shutil.rmtree(c.work, ignore_errors=True)
            drift = kdd28.check_cell(c.profile, log, expect=c.expect)  # exit 2 on drift (ALLOW_DRIFT=1 -> "!drift")
            v = dict(zip(KEYS[c.table], c.key)) | c.extra | m | {"rc": rc, "wall_s": wall, "git": a.git,
                                                                  "bin_sha": bin_sha[c.dist if c.table in ("cc18_dist", "reg_dist", "colrep_cc18", "colrep_reg", "distacc_stamped", "colrep_distacc_stamped", "colrep_placement", "colrep_placement_cc18", "colrep_placement_reg") else False], "threads": c.threads,
                                                                  "placement_sha": (c.expect or {}).get("column_placement", ""),
                                                                  "machine": a.machine, "log": c.tag + ".log"}
            row = [v.get(k, "") for k in ROWS[c.table].split(",")] + kdd28.stamp_values(c.profile + drift, log)[:stamp_w[c.table]]
            if eval_cols[c.table]:
                row += evalsuite.stamp(ev[(c.table,) + tuple(str(k) for k in c.key)], m)
            with lock:
                with open(csvs[c.table], "a", newline="") as f:
                    csv.writer(f).writerow(row)
                left[c.table] -= 1
                fails[c.table] += rc != 0
                print(f"{time.strftime('%H:%M:%S')} {c.table} {c.tag} rc={rc} auc={m.get('test_auc')} rmse={m.get('test_rmse')} {wall}s", flush=True)
                if left[c.table] == 0:
                    with open(os.path.join(a.out, c.table, "DONE"), "w") as f:
                        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} failed={fails[c.table]}\n")
        except SystemExit:
            state["stop"] = True
        finally:
            with cv:
                state["free"] += c.weight
                state["mem"] += c.mem
                state["running"] -= 1
                cv.notify_all()

    group = {}  # one dataset's cells stay together, heaviest dataset (any table) first
    for c in todo:
        group[(c.table, c.key[0])] = max(group.get((c.table, c.key[0]), 0), c.cost)
    for c in todo:  # RAM estimate: held column copies (1 + r (W - 1)) x per-copy GB + fixed (cache, single cells)
        e = c.expect or {}
        c.mem = a.mem_fixed_gb + (a.mem_per_copy_gb * (1 + e.get("column_replication", 0) * (e.get("workers", 1) - 1))
                                  if c.dist else 0) if a.mem_budget_gb else 0
    # strict FIFO: wide cells never starve. With a RAM budget the biggest cells go first, smaller ones pack around them
    pending = sorted(todo, key=lambda c: (-group[(c.table, c.key[0])], -c.mem))
    for c in pending:
        c.weight = min(c.weight, a.cpus)
    with cv:
        while pending and not state["stop"]:
            if pending[0].weight > state["free"] or (pending[0].mem > state["mem"] and state["running"]):
                cv.wait()
                continue
            fit = pending.pop(0)
            state["free"] -= fit.weight
            state["mem"] -= fit.mem
            state["running"] += 1
            threading.Thread(target=run, args=(fit,), daemon=True).start()
        while state["running"]:
            cv.wait()
    if state["stop"]:
        print("STOP: a cell drifted from its profile (see DRIFT lines)", file=sys.stderr)
        sys.exit(2)
    for t in csvs:  # tables with nothing left to run still get their marker
        if not os.path.exists(os.path.join(a.out, t, "DONE")) and left[t] == 0:
            with open(os.path.join(a.out, t, "DONE"), "w") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} failed={fails[t]}\n")
    if set(a.tables.split(",")) <= set(csvs) and not a.only and not a.exclude:
        with open(os.path.join(a.out, "ALL_DONE"), "w") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()) + json.dumps(fails) + "\n")
    print("### DONE", json.dumps(fails), flush=True)


if __name__ == "__main__":
    main()
