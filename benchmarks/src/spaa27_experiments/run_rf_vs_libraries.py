#!/usr/bin/env python3
"""RF mode: SPO-RF, AA-RF (Exact, Pre-Hist.), XGBoost and LightGBM on the KDD28 suite folds (hash-checked paths, resolved_folds.tsv).

--phase timing: first fold, seed 1 x 3 repeats, all cores, ONE cell at a time. Repeat 1 saves and scores its model.
--phase accuracy: every fold x seeds 1-5 minus the cells timing scored, packed on disjoint cores. Its train_s is NOT a timing.
NOTE (user, 2026-12-29): never change the seed between timing repeats to reuse their models as accuracy seeds. The seed can change a method's
training time by up to 13 % (LightGBM RF, hcdr_main: 381 s at seed 1, 431 s at seed 3) and little is saved (9 % of the accuracy cells with
5-10 folds x 5 seeds). The 2026-12-29 RF run did it (seeds 1-3, script kept as run_rf_vs_libraries_as_run.py in its results dir).
Settings = arms.py RF arms: 240 trees, full depth, sqrt(F) candidates per node, YDF OOB off. One row per cell, appended, resumable.
"""
import argparse, csv, json, math, os, platform, re, resource, shutil, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PY_HIST_BINS", "default")  # library-default bins (256 / 255), as in large_results.csv
sys.path[:0] = [HERE, os.path.join(HERE, "../distributed_spo_gbt/gbdt_defaults")]

FIELDS = ["suite", "dataset", "task", "fold", "seed", "rep", "arm", "phase", "status", "rc", "threads", "train_s", "bin_s", "wall_s", "max_rss_gb",
          "test_auc", "test_acc", "test_rmse", "trees", "rows_train", "features", "model_mb", "version", "host", "utc"]
YDF, LIBS = ("spo", "aa", "aa_prehist"), ("xgboost", "lightgbm")
ACC_THREADS = {"spo": 4, "aa": 4, "xgboost": 4, "lightgbm": 8}
TREES = 240


def acc_threads(arm, cost):
    """Cores of a packed cell. XGBoost cells over 300 s on 48 threads get 16 (LightGBM RF is faster on 8 than on 16 or 48)."""
    return 16 if arm == "xgboost" and cost > 300 else ACC_THREADS[arm]


def ydf_cell(c, a, cores, model):
    """argv, expected effective-params."""
    k = math.ceil(math.sqrt(c["features"]))
    argv = [a.bin, "--input_mode", "csv", "--train_csv", c["train"], "--test_csv", c["test"], "--label_col", c["label"], "--num_trees", str(TREES),
            "--tree_depth", "-1", "--min_examples", "1", "--num_threads", str(len(cores)), "--seed", str(c["seed"]),
            "--compute_oob_performances=false", "--numerical_split_type", "Exact", "--model_out_dir", model]
    want = {"num_trees": str(TREES), "max_depth": "-1", "min_examples": "1", "split": "EXACT", "seed": str(c["seed"])}
    if c["arm"] == "spo":
        argv += ["--feature_split_type", "Oblique", "--num_projections_exponent", "0.5", "--max_num_projections", "1000",
                 "--projection_density_factor", "1.5"]
        want |= {"spo_exponent": "0.5", "spo_max": "1000", "spo_density": "1.5", "spo_min": "1", "spo_weights": "BINARY"}
    else:
        argv += ["--feature_split_type", "Axis Aligned", "--num_candidate_attributes", str(k)]
        want["num_candidate_attributes"] = str(k)
    if c["arm"] == "aa_prehist":
        argv += ["--discretize_numerical_features", "255"]
        want["discretize_numerical_features"] = "255"
    if a.train_only or c["rep"] > 1:  # exits right after the training timer: no model, no score
        argv = [x for i, x in enumerate(argv) if x not in ("--test_csv", "--model_out_dir") and argv[i - 1] not in ("--test_csv", "--model_out_dir")]
    return argv + (["--task", "regression"] if c["task"] == "reg" else []), want


def parse_ydf(txt, c, want):
    eff = dict(x.split("=", 1) for x in re.search(r"effective-params: (.*)", txt).group(1).split() if "=" in x)
    bad = {k: (eff.get(k), v) for k, v in want.items() if eff.get(k) != v}
    if bad:
        raise SystemExit(f"DRIFT {c['dataset']} {c['arm']}: {bad}")
    g = lambda p: (re.findall(p, txt) or [""])[-1]
    r = {"train_s": g(r"Training block took: ([0-9.e+-]+) s"), "trees": g(r"model-num-trees:(\d+)"), "test_rmse": g(r"test-rmse:(\S+)"),
         "test_auc": g(r"test-auc:(\S+)"), "test_acc": g(r"test-accuracy:(\S+)")}
    if c["arm"] == "aa_prehist":
        t = [float(g(r":(\d{10}\.\d+)[^\n]*" + p)) for p in ("Single-pass CSV load complete", r"--discretize_numerical_features: \d+ features")]
        r["bin_s"] = f"{t[1] - t[0]:.4f}"
    return r


def one_lib(spec):
    """Child process: load, warm up, fit, save, score. Prints one JSON line."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    import arms
    import run_gbdt_defaults as g
    c = json.loads(spec)
    Xtr, ytr, Xte, yte, _ = g.load(c["train"], c["test"])
    ytr, yte = g.binarize(ytr, yte) if c["task"] == "cls" else (ytr.astype(np.float64), yte.astype(np.float64))
    lib = __import__(c["arm"])
    ctor = {"xgboost": arms._xgb_rf_ctor, "lightgbm": arms._lgbm_rf_ctor}[c["arm"]]

    # Accuracy cells (fewer than 48 threads), classification: reserve 0.3 leaves per row, not 1 (measured use: under 0.2). If a tree
    # reaches the limit the cell is retrained with one per row, so the trees equal the uncapped ones. Timing cells never do this.
    small = c["arm"] == "lightgbm" and c["task"] == "cls" and c["threads"] < 48 and int(.3 * len(ytr)) > 100
    leaves = [int(.3 * len(ytr)) if small else len(ytr)]

    def make(f, seed):
        m = ctor(c["threads"], f, seed)
        if c["arm"] == "lightgbm" and not os.environ.get("LGBM_FULL_NUM_LEAVES"):
            # arms.py asks for 131071 leaves, preallocated per tree. A tree has at most one leaf per row: same trees, less time and RAM.
            m.set_params(num_leaves=min(131071, leaves[0]))
        if c["task"] == "cls":
            return m
        cls = lib.XGBRFRegressor if c["arm"] == "xgboost" else lib.LGBMRegressor  # same settings, regression objective
        return cls(**{k: v for k, v in m.get_params().items() if v is not None and k != "objective"})
    rng = np.random.default_rng(0)  # warm-up fit: one-time library init stays out of train_s
    make(8, 0).set_params(n_estimators=8).fit(rng.normal(size=(256, 8)).astype(np.float32), np.arange(256) % 2)
    m = make(Xtr.shape[1], c["seed"])
    t0 = time.perf_counter(); m.fit(Xtr, ytr); t = time.perf_counter() - t0
    b = m.get_booster() if c["arm"] == "xgboost" else m.booster_
    if small and max(x["num_leaves"] for x in b.dump_model()["tree_info"]) >= leaves[0]:
        leaves[0] = len(ytr); m = make(Xtr.shape[1], c["seed"]); m.fit(Xtr, ytr); b = m.booster_
    b.save_model(c["model"])
    r = {"train_s": f"{t:.4f}", "version": lib.__version__,
         "trees": b.num_boosted_rounds() * m.get_params()["n_estimators"] if c["arm"] == "xgboost" else b.num_trees()}
    if c["task"] == "cls":
        p = m.predict_proba(Xte)[:, 1]
        r |= {"test_auc": roc_auc_score(yte, p), "test_acc": float(((p >= .5) == yte).mean())}
    else:
        r["test_rmse"] = float(np.sqrt(np.mean((m.predict(Xte) - yte) ** 2)))
    print("RESULT " + json.dumps(r), flush=True)


def run_cell(c, a, cores):
    tag = f"{c['suite']}__{c['dataset']}__f{c['fold']}__s{c['seed']}__r{c['rep']}__{c['arm']}"
    log, model = f"{a.out}/logs/{a.phase}/{tag}.log", f"{a.out}/models/{tag}"
    want = None
    if c["arm"] in YDF:
        argv, want = ydf_cell(c, a, cores, model)
    else:
        model += ".ubj" if c["arm"] == "xgboost" else ".txt"
        argv = [a.lib_python, os.path.abspath(__file__), "--one_lib", json.dumps({**c, "threads": len(cores), "model": model})]
    env = {**os.environ, "OMP_NUM_THREADS": str(len(cores))}
    t0 = time.time()
    with open(log, "w") as f:
        f.write("ARGV " + json.dumps(argv) + "\n"); f.flush()
        p = subprocess.Popen(["taskset", "-c", ",".join(map(str, cores)), *argv], stdout=f, stderr=subprocess.STDOUT, env=env)
        killer = threading.Timer(a.timeout, p.kill); killer.start()
        _, st, ru = os.wait4(p.pid, 0); fired = time.time() - t0 >= a.timeout; killer.cancel()
    rc = p.returncode = os.waitstatus_to_exitcode(st)
    r = {**{k: c[k] for k in ("suite", "dataset", "task", "fold", "seed", "rep", "arm", "rows_train", "features")}, "phase": a.phase, "rc": rc, "threads": len(cores),
         "wall_s": f"{time.time() - t0:.1f}", "max_rss_gb": f"{ru.ru_maxrss / 2**20:.2f}", "host": platform.node(), "version": a.git if want else "",
         "utc": time.strftime("%FT%TZ", time.gmtime())}
    txt = open(log, errors="replace").read()
    if rc == 0:
        r |= parse_ydf(txt, c, want) if want else json.loads(re.findall(r"^RESULT (.*)", txt, re.M)[-1])
        ok = r["train_s"] and str(r["trees"]) == str(TREES) and r.get("test_auc" if c["task"] == "cls" else "test_rmse") not in ("", None)
        r["status"] = "OK" if ok or ((a.train_only or c["rep"] > 1) and r["train_s"] and "EXITING EARLY" in txt) else "INCOMPLETE"
    else:
        r["status"] = "TIMEOUT" if fired else "OOM" if rc == -9 or "bad_alloc" in txt or "MemoryError" in txt else "FAIL"
    if os.path.exists(model):
        files = [model] if os.path.isfile(model) else [os.path.join(d, x) for d, _, fs in os.walk(model) for x in fs]
        r["model_mb"] = f"{sum(map(os.path.getsize, files)) / 2**20:.1f}"
        # Scored already. Timing models are kept while the disk has room.
        if a.phase == "accuracy" or shutil.disk_usage(a.out).free < a.keep_free_gb * 2**30:
            os.remove(model) if os.path.isfile(model) else shutil.rmtree(model)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one_lib", help="internal")
    ap.add_argument("--phase", choices=["timing", "accuracy"])
    ap.add_argument("--datasets", help="CSV: member, dataset, folds (json list), task, box, rows_train, features")
    ap.add_argument("--box"); ap.add_argument("--resolved"); ap.add_argument("--bin"); ap.add_argument("--lib_python"); ap.add_argument("--out")
    ap.add_argument("--git", default=""); ap.add_argument("--only", default="", help="comma list of member/dataset")
    ap.add_argument("--arms", default=""); ap.add_argument("--seeds", default="")
    ap.add_argument("--cpus", type=int, default=48); ap.add_argument("--ram_gb", type=float, default=330)
    ap.add_argument("--timeout", type=int, default=10800); ap.add_argument("--keep_free_gb", type=float, default=12)
    ap.add_argument("--train_only", action="store_true", help="timing, YDF arms: no model or score (epsilon: 370 s of one-core "
                    "post-processing per cell). The accuracy phase then trains those seeds")
    ap.add_argument("--repeats", type=int, default=3, help="timing repeats, all at the same seed")
    ap.add_argument("--max_cells", type=int, default=0)
    a = ap.parse_args()
    if a.one_lib:
        return one_lib(a.one_lib)
    timing, path = a.phase == "timing", {tuple(r[:3]): r[3] for r in csv.reader(open(a.resolved), delimiter="\t")}
    os.makedirs(f"{a.out}/logs/{a.phase}", exist_ok=True); os.makedirs(f"{a.out}/models", exist_ok=True)
    f_out = f"{a.out}/{a.phase}.csv"
    done = {tuple(r[k] for k in ("suite", "dataset", "fold", "seed", "rep", "arm")) for r in csv.DictReader(open(f_out))} if os.path.exists(f_out) else set()
    first = list(csv.DictReader(open(f"{a.out}/timing.csv"))) if not timing else []
    rss, cost, dead = {}, {}, set()
    scored = {(r["suite"], r["dataset"], r["fold"], r["seed"], r["arm"]) for r in first if r["test_auc"] or r["test_rmse"]}
    for r in first:
        k = (r["suite"], r["dataset"], r["arm"])
        rss[k] = max(rss.get(k, 0), float(r["max_rss_gb"])); cost[k] = max(cost.get(k, 0), float(r["wall_s"]))
        dead |= {k} if r["status"] != "OK" else set()
    seeds = [int(s) for s in a.seeds.split(",") if s] or ([1] if timing else [1, 2, 3, 4, 5])
    arms_ = a.arms.split(",") if a.arms else list(YDF + LIBS) if timing else ["spo", "aa", *LIBS]
    cells = []
    for d in csv.DictReader(open(a.datasets)):
        key = f"{d['member']}/{d['dataset']}"
        if (a.box and d["box"] != a.box) or (a.only and key not in a.only.split(",")):
            continue
        folds = json.loads(d["folds"])
        for fold in folds[:1] if timing else folds:
            tr, te = path[(key, str(fold), "train")], path[(key, str(fold), "test")]
            meta = os.path.join(os.path.dirname(tr), "meta.json")
            label = json.load(open(meta)).get("label_col", "label") if os.path.exists(meta) else "label"
            for seed in [s for s in seeds if timing or not d.get("acc_seeds") or str(s) in d["acc_seeds"].split()]:  # split over boxes
                for rep, arm in [(r, x) for r in range(1, a.repeats + 1 if timing else 2) for x in arms_]:
                    c = dict(suite=d["member"], dataset=d["dataset"], task=d["task"], fold=fold, seed=seed, rep=rep, arm=arm, train=tr, test=te, label=label,
                             rows_train=int(d["rows_train"]), features=int(d["features"]))
                    k = (c["suite"], c["dataset"], arm)
                    if (c["suite"], c["dataset"], str(fold), str(seed), str(rep), arm) in done or (d["dataset"] == "epsilon" and arm in LIBS):
                        continue  # epsilon: both libraries OOM at 391 GB (2026-09-24)
                    if not timing and ((c["suite"], c["dataset"], str(fold), str(seed), arm) in scored or k in dead):
                        continue
                    cells.append(c)
    if not timing:
        cells.sort(key=lambda c: -cost[(c["suite"], c["dataset"], c["arm"])])
    cells = cells[:a.max_cells or None]
    total = len(cells)
    print(f"{a.phase}: {total} cells", flush=True)
    new, lock = not os.path.exists(f_out), threading.Condition()
    out = open(f_out, "a", newline=""); w = csv.DictWriter(out, FIELDS)
    if new:
        w.writeheader(); out.flush()
    free, ram, n, errs, failed = set(range(a.cpus)), [a.ram_gb], [0], [], set(dead)

    def work(c, cores, gb):
        try:
            r = run_cell(c, a, cores)
        except BaseException as e:  # drift or parse failure stops the queue
            errs.append(e); r = None
        with lock:
            if r:
                w.writerow(r); out.flush(); n[0] += 1
                if r["status"] != "OK":
                    failed.add((c["suite"], c["dataset"], c["arm"]))
                print(f"{time.strftime('%T', time.gmtime())} [{n[0]}/{total}] {c['dataset']} f{c['fold']} s{c['seed']} r{c['rep']} {c['arm']} {r['status']} "
                      f"train {r.get('train_s')} wall {r['wall_s']} rss {r['max_rss_gb']}", flush=True)
            free.update(cores); ram[0] += gb; lock.notify_all()
    threads = []
    while cells and not errs:
        if timing:
            c = cells.pop(0)
            if (c["suite"], c["dataset"], c["arm"]) not in failed:  # an OOM or timeout is not repeated with the next seeds
                work(c, sorted(free), 0)
            continue
        with lock:
            pick = None
            for i, c in enumerate(cells):
                nt = acc_threads(c["arm"], cost[(c["suite"], c["dataset"], c["arm"])])
                need = min(rss[(c["suite"], c["dataset"], c["arm"])] * (.5 if c["arm"] == "lightgbm" and c["task"] == "cls" else 1.3) + 1, a.ram_gb)
                if nt <= len(free) and need <= ram[0] + 1e-6:
                    pick = (i, need, nt); break
            if pick is None:
                lock.wait(); continue
            c = cells.pop(pick[0]); cores = sorted(free)[:pick[2]]; free.difference_update(cores); ram[0] -= pick[1]
        t = threading.Thread(target=work, args=(c, cores, pick[1])); t.start(); threads.append(t)
    for t in threads:
        t.join()
    if errs:
        raise SystemExit(f"STOPPED: {errs[0]!r}")
    print(f"{a.phase} DONE", flush=True)


if __name__ == "__main__":
    main()
