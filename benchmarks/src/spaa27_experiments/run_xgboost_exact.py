#!/usr/bin/env python3
"""XGBoost tree_method=exact on the datasets of tab:gbdt-libraries-where-spo-outperforms-aa-summary (gbt) and tab:train-time-vs-libraries (rf).

Settings, loaders and timer are those tables' own (run_gbdt_defaults.py, arms.py), only tree_method differs. Controls run in the same process:
  gbt: hist (table arm), exact.      300 trees, max_depth 5, library defaults. No randomness: one seed.
  rf:  hist_bynode (table arm), hist_bylevel, exact_bylevel.      240 trees, full depth.
Exact rejects colsample_bynode and max_depth=0 (updater_colmaker.cc:110,179), so RF samples sqrt(F) features per tree LEVEL and caps depth at
MAX_DEPTH, never reached (checked). hist_bylevel vs exact_bylevel is the like-for-like RF pair.
--phase timing: first fold, 3 repeats at seed 1 (hist_bynode 1: already in the table), all cores, one fit at a time. --phase accuracy: the other folds (rf: x seeds 1-5), packed,
its train_s is NOT a timing. One row per fit, appended, resumable.
"""
import argparse, csv, json, os, platform, resource, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PY_HIST_BINS", "default")
sys.path[:0] = [HERE, os.path.join(HERE, "../distributed_spo_gbt/gbdt_defaults")]
FIELDS = ["suite", "dataset", "task", "family", "arm", "fold", "seed", "rep", "phase", "status", "threads", "train_s", "test_auc", "test_acc",
          "test_rmse", "trees", "tree_depth_max", "rows_train", "features", "max_rss_gb", "version", "params", "host", "utc"]
ARMS = {"gbt": ("hist", "exact"), "rf": ("hist_bynode", "hist_bylevel", "exact_bylevel")}
KEY = ("suite", "dataset", "family", "arm", "fold", "seed", "rep")
MAX_DEPTH = 2000


def make(family, arm, task, f, seed, threads):
    import xgboost as xgb
    import arms
    import run_gbdt_defaults as g
    if family == "gbt":
        m = g.make_model("xgboost", task, seed, threads, 300)[0]
        return m.set_params(tree_method="exact") if arm == "exact" else m
    m = arms._xgb_rf_ctor(threads, f, seed)
    p = {k: v for k, v in m.get_params().items() if v is not None and k != "objective"}
    if arm != "hist_bynode":
        p["colsample_bylevel"] = p["colsample_bynode"]
        p["colsample_bynode"] = 1.0
    if arm == "exact_bylevel":
        p |= {"tree_method": "exact", "max_depth": MAX_DEPTH}
    return (xgb.XGBRFClassifier if task == "cls" else xgb.XGBRFRegressor)(**p)


def tree_stats(b):
    """(number of trees, deepest leaf) from the model's own arrays."""
    raw = json.loads(bytes(b.save_raw("json")))["learner"]["gradient_booster"]["model"]["trees"]
    deep = 0
    for t in raw:
        left, right, stack = t["left_children"], t["right_children"], [(0, 0)]
        while stack:
            n, d = stack.pop()
            if left[n] < 0:
                deep = max(deep, d)
            else:
                stack += [(left[n], d + 1), (right[n], d + 1)]
    return len(raw), deep


def child(spec):
    """Loads one fold once, runs its fits in order, prints one JSON line per fit."""
    import numpy as np
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    import run_gbdt_defaults as g
    s = json.loads(spec)
    Xtr, ytr, Xte, yte, _ = g.load(s["train"], s["test"])
    ytr, yte = g.binarize(ytr, yte) if s["task"] == "cls" else (ytr.astype(np.float64), yte.astype(np.float64))
    rng = np.random.default_rng(0)
    Xw, yw = rng.normal(size=(256, 8)).astype(np.float32), np.arange(256) % 2
    for arm in {c["arm"] for c in s["fits"]}:  # one-time library init stays out of train_s
        make(s["family"], arm, "cls", 8, 0, s["threads"]).set_params(n_estimators=8).fit(Xw, yw)
    for c in s["fits"]:
        m = make(s["family"], c["arm"], s["task"], Xtr.shape[1], c["seed"], s["threads"])
        t0 = time.perf_counter(); m.fit(Xtr, ytr); t = time.perf_counter() - t0
        r = {**c, "train_s": f"{t:.4f}", "version": xgb.__version__, "rows_train": len(ytr), "features": Xtr.shape[1],
             "params": json.dumps({k: v for k, v in m.get_params().items() if v is not None and v == v}, sort_keys=True)}
        if c["rep"] == 1:
            r["trees"], r["tree_depth_max"] = tree_stats(m.get_booster())
            if r["trees"] != (300 if s["family"] == "gbt" else 240) or r["tree_depth_max"] >= MAX_DEPTH:
                raise SystemExit(f"BAD MODEL {r}")
            if s["task"] == "cls":
                p = m.predict_proba(Xte)[:, 1]
                r |= {"test_auc": roc_auc_score(yte, p), "test_acc": float(((p >= .5) == yte).mean())}
            else:
                r["test_rmse"] = float(np.sqrt(np.mean((m.predict(Xte) - yte) ** 2)))
        r["max_rss_gb"] = f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f}"
        print("RESULT " + json.dumps(r), flush=True)
        del m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", help="internal")
    ap.add_argument("--phase", choices=["timing", "accuracy"]); ap.add_argument("--family", choices=list(ARMS))
    ap.add_argument("--datasets", help="CSV: member, dataset, folds (json list), task, rows_train, features, box")
    ap.add_argument("--resolved"); ap.add_argument("--out"); ap.add_argument("--box", default="")
    ap.add_argument("--only", default="", help="comma list of datasets"); ap.add_argument("--arms", default="")
    ap.add_argument("--repeats", type=int, default=3); ap.add_argument("--cpus", type=int, default=48)
    ap.add_argument("--ram_gb", type=float, default=320); ap.add_argument("--timeout", type=int, default=21600)
    a = ap.parse_args()
    if a.child:
        return child(a.child)
    timing = a.phase == "timing"
    path = {tuple(r[:3]): r[3] for r in csv.reader(open(a.resolved), delimiter="\t")}
    os.makedirs(f"{a.out}/logs/{a.phase}", exist_ok=True)
    read = lambda p: list(csv.DictReader(open(p))) if os.path.exists(p) else []
    f_out = f"{a.out}/{a.phase}.csv"; first = read(f"{a.out}/timing.csv")
    done = {tuple(r[k] for k in KEY) for r in read(f_out) + first}
    cost, rss, dead = {}, {}, set()
    for r in first:
        k = (r["suite"], r["dataset"], r["family"], r["arm"])
        if r["status"] == "OK":
            cost[k] = max(cost.get(k, 0), float(r["train_s"])); rss[k[:3]] = max(rss.get(k[:3], 0), float(r["max_rss_gb"]))
        else:
            dead.add(k)
    arms_ = a.arms.split(",") if a.arms else ARMS[a.family] if timing else (ARMS[a.family][-1],)
    jobs = []
    for d in csv.DictReader(open(a.datasets)):
        if (a.box and d["box"] != a.box) or (a.only and d["dataset"] not in a.only.split(",")):
            continue
        folds = json.loads(d["folds"])
        for fold in folds[:1] if timing else folds:
            seeds = [1] if timing or a.family == "gbt" else [1, 2, 3, 4, 5]
            fits = [dict(arm=x, seed=s, rep=r) for r in range(1, a.repeats + 1 if timing else 2) for s in seeds for x in arms_
                    if r == 1 or x != "hist_bynode"]
            base = dict(suite=d["member"], dataset=d["dataset"], task=d["task"], family=a.family, fold=fold)
            fits = [c for c in fits if tuple(str({**base, **c}[k]) for k in KEY) not in done and (d["member"], d["dataset"], a.family, c["arm"]) not in dead]
            if fits:
                key = f"{d['member']}/{d['dataset']}"
                wide = int(d["features"]) ** (1 if a.family == "gbt" else .5)  # exact runs one thread per candidate feature
                c0 = max(cost.get((d["member"], d["dataset"], a.family, x), 0) for x in arms_)
                jobs.append({**base, "fits": fits, "train": path[(key, str(fold), "train")], "test": path[(key, str(fold), "test")],
                             "_cost": c0 * len(fits), "_rss": rss.get((d["member"], d["dataset"], a.family), 20.),
                             "threads": a.cpus if timing else 16 if c0 > 60 and wide >= 16 else 4})
    if not timing:
        jobs.sort(key=lambda j: -j["_cost"])
    n_fit = sum(len(j["fits"]) for j in jobs); print(f"{a.phase} {a.family}: {len(jobs)} folds, {n_fit} fits", flush=True)
    new, lock = not os.path.exists(f_out), threading.Condition()
    out = open(f_out, "a", newline=""); w = csv.DictWriter(out, FIELDS)
    if new:
        w.writeheader(); out.flush()
    free, ram, n = set(range(a.cpus)), [a.ram_gb], [0]

    def work(j, cores, gb):
        base = {k: j[k] for k in ("suite", "dataset", "task", "family", "fold")} | {"phase": a.phase, "threads": len(cores), "host": platform.node()}
        spec = json.dumps({k: v for k, v in j.items() if k[0] != "_"})
        left = list(j["fits"])
        with open(f"{a.out}/logs/{a.phase}/{j['suite']}__{j['dataset']}__f{j['fold']}__{a.family}.log", "a") as log:
            p = subprocess.Popen(["taskset", "-c", ",".join(map(str, cores)), sys.executable, os.path.abspath(__file__), "--child", spec],
                                 stdout=subprocess.PIPE, stderr=log, text=True, env={**os.environ, "OMP_NUM_THREADS": str(len(cores))})
            killer = threading.Timer(a.timeout, p.kill); killer.start()
            for line in p.stdout:
                log.write(line); log.flush()
                if line.startswith("RESULT "):
                    r = json.loads(line[7:]); left.pop(0)
                    with lock:
                        w.writerow({**base, **r, "status": "OK", "utc": time.strftime("%FT%TZ", time.gmtime())}); out.flush(); n[0] += 1
                        print(f"{time.strftime('%T', time.gmtime())} [{n[0]}/{n_fit}] {j['dataset']} f{j['fold']} {r['arm']} s{r['seed']} r{r['rep']} "
                              f"{r['train_s']} s rss {r['max_rss_gb']}", flush=True)
            rc = p.wait(); fired = not killer.is_alive(); killer.cancel()
        with lock:
            if rc or left:
                st = "TIMEOUT" if fired else "OOM" if rc == -9 else "FAIL"
                w.writerow({**base, **left[0], "status": st, "utc": time.strftime("%FT%TZ", time.gmtime())}); out.flush()
                print(f"!! {j['dataset']} f{j['fold']} {left[0]} {st} rc={rc}, {len(left)} fits not run", flush=True)
            free.update(cores); ram[0] += gb; lock.notify_all()

    threads = []
    while jobs:
        if timing:
            work(jobs.pop(0), sorted(free), 0); continue
        with lock:
            pick = next((i for i, j in enumerate(jobs) if j["threads"] <= len(free) and min(j["_rss"] * 1.2 + 1, a.ram_gb) <= ram[0] + 1e-6), None)
            if pick is None:
                lock.wait(); continue
            j = jobs.pop(pick); cores = sorted(free)[:j["threads"]]; gb = min(j["_rss"] * 1.2 + 1, a.ram_gb)
            free.difference_update(cores); ram[0] -= gb
        t = threading.Thread(target=work, args=(j, cores, gb)); t.start(); threads.append(t)
    for t in threads:
        t.join()
    print(f"{a.phase} {a.family} DONE", flush=True)


if __name__ == "__main__":
    main()
