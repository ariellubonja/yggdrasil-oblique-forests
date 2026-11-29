"""Single-machine GBT test AUC per categorical-handling arm, on every SPAA-eval dataset with categorical columns.
One cell = (dataset, fold, arm, seed), written to cells/<key>.json (resumable). ydf GBT defaults, 300 trees, no validation or
early stopping, 4 threads per cell. SPO = SPARSE_OBLIQUE + BINARY weights + Hao's params (profile kdd28_hao: exponent 1,
max 1000, density 1.5, min 1, user directive 2026-11-29). --spo_params ydf gives the proto defaults instead.
Usage: python run_cells.py <folds_dir> <out_dir> --seeds 1 [--datasets ...] [--arms ...] [--jobs 96] [--dry_run]"""
import argparse, json, multiprocessing as mp, os, platform, socket, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CATS = json.load(open(os.path.join(HERE, "cat_columns.json")))
SPO_PARAMS = {"hao": dict(sparse_oblique_num_projections_exponent=1.0, sparse_oblique_max_num_projections=1000,
                         sparse_oblique_projection_density_factor=1.5),  # min projections: proto default 1 (no kwarg in 0.16.1)
              "ydf": {}}  # ydf = proto defaults (exponent 2, max 6000, density 2)
PROFILE = {"hao": "kdd28_hao", "ydf": "kdd28_ydf"}
ARMS = ["aa_dropped", "aa_ordinal", "aa_native", "aa_meanlabel", "aa_meanlabel_oof", "spo_dropped", "spo_ordinal",
        "spo_native_cat", "spo_meanlabel", "spo_meanlabel_oof"]


def auc(y, p):  # Mann-Whitney with tie averaging, as in runs/2026-11-19_ordinal_vs_native
    r = pd.Series(p).rank().values
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def as_category(v):  # integer code -> "3", imputed fractional value -> its own category string
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def run_cell(task):
    import ydf
    folds, out, d, k, arm, seed, spo_params = task
    path = os.path.join(out, "cells", f"{d}__fold{k}__{arm}__seed{seed}.json")
    if os.path.exists(path):
        return path, "skip"
    tr = pd.read_csv(f"{folds}/{d}/fold{k}_train.csv"); te = pd.read_csv(f"{folds}/{d}/fold{k}_test.csv")
    cats = CATS[d]; allf = [c for c in tr.columns if c != "label"]
    assert set(cats) <= set(allf), d
    split, how = arm.split("_", 1)
    feats = [c for c in allf if not (how == "dropped" and c in cats)]
    native = how in ("native", "native_cat")
    sem = {c: ydf.Semantic.CATEGORICAL if native and c in cats else ydf.Semantic.NUMERICAL for c in feats}
    n_frac = 0
    if how == "meanlabel":  # category -> its training-fold mean label (plain, user choice 2026-11-29), unseen -> fold rate
        prior = float(tr.label.mean())
        for c in cats:
            m = tr.groupby(c).label.mean()
            tr[c] = tr[c].map(m).astype(float); te[c] = te[c].map(m).fillna(prior).astype(float)
    if how == "meanlabel_oof":  # train rows: means from the other 4 of 5 stratified inner parts (m=0), test: whole fold
        prior = float(tr.label.mean()); y_tr = tr.label.values
        rs = np.random.RandomState(1); part = np.empty(len(tr), dtype=int)
        for v in np.unique(y_tr):  # stratified: each class shuffled, then dealt round-robin over the 5 parts
            idx = np.flatnonzero(y_tr == v); rs.shuffle(idx); part[idx] = np.arange(len(idx)) % 5
        for c in cats:
            te[c] = te[c].map(tr.groupby(c).label.mean()).fillna(prior).astype(float)
            enc = np.empty(len(tr))
            for j in range(5):
                inner = part != j
                mj = tr.loc[inner].groupby(c).label.mean(); pj = float(y_tr[inner].mean())
                enc[part == j] = tr.loc[part == j, c].map(mj).fillna(pj).values
            tr[c] = enc
    if native:
        for c in cats:
            n_frac += int((~np.isclose(tr[c] % 1, 0)).sum())
            tr[c] = tr[c].map(as_category); te[c] = te[c].map(as_category)
    y = te["label"].values.astype(int)
    row = dict(dataset=d, fold=k, arm=arm, seed=seed, num_features=len(feats),
               num_categorical_used=sum(s == ydf.Semantic.CATEGORICAL for s in sem.values()),
               train_fractional_category_codes=n_frac, host=socket.gethostname(), platform=platform.platform(),
               ydf_version=ydf.__version__, num_threads=4,
               profile=f"ydfpy:{PROFILE[spo_params]}", spo_params=spo_params if split == "spo" else "")
    if not feats:  # every column was categorical and got dropped: constant score
        row.update(test_auc=auc(y, np.zeros(len(y))), test_acc=float((y == int(tr.label.mean() > .5)).mean()),
                   num_trees=0, train_s=0.0, note="no_features_constant_predictor")
    else:
        kw = dict(split_axis="SPARSE_OBLIQUE", sparse_oblique_weights="BINARY", **SPO_PARAMS[spo_params])             if split == "spo" else {}
        L = ydf.GradientBoostedTreesLearner(
            label="label", task=ydf.Task.CLASSIFICATION, features=list(sem.items()), include_all_columns=False,
            num_trees=300, validation_ratio=0.0, early_stopping="NONE", random_seed=seed, num_threads=4, **kw)
        t = time.time(); m = L.train(tr[feats + ["label"]], verbose=0); ts = time.time() - t
        got = {f.name: f.semantic for f in m.input_features()}
        assert got == sem, (d, arm, {c: (got.get(c), s) for c, s in sem.items() if got.get(c) != s})
        assert m.num_trees() == 300, (d, arm, m.num_trees())
        p = m.predict(te[feats]); p1 = p if m.label_classes()[-1] == "1" else 1 - p
        row.update(test_auc=auc(y, p1), test_acc=float(((p1 > .5) == y).mean()), num_trees=m.num_trees(),
                   train_s=round(ts, 2), note="")
    tmp = path + ".tmp"
    json.dump(row, open(tmp, "w")); os.replace(tmp, path)
    return path, f"{row['test_auc']:.4f} {row.get('train_s')}s"


def cost(folds, d, arm):  # rough relative cost, only used to start the longest cells first
    hdr = open(f"{folds}/{d}/fold0_train.csv").readline().strip().split(",")
    n = os.path.getsize(f"{folds}/{d}/fold0_train.csv") / max(len(hdr), 1)
    F = len(hdr) - 1; c = len(CATS[d])
    f_num = F - c if arm.endswith(("dropped", "native_cat")) else F
    if arm.startswith("spo"):  # meanlabel costs like ordinal (all columns numeric)
        return n * (min(f_num, 1000) + (c if arm == "spo_native_cat" else 0) * 20)
    return n * F * (20 if arm == "aa_native" else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folds"); ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--datasets", nargs="+", default=sorted(CATS))
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 4))
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--spo_params", choices=sorted(SPO_PARAMS), default="hao")
    a = ap.parse_args()
    assert set(a.arms) <= set(ARMS) and set(a.datasets) <= set(CATS), "unknown arm or dataset"
    os.makedirs(os.path.join(a.out, "cells"), exist_ok=True)
    tasks = []
    for d in a.datasets:
        nf = len([f for f in os.listdir(f"{a.folds}/{d}") if f.endswith("_train.csv")])
        tasks += [(a.folds, a.out, d, k, arm, s, a.spo_params) for k in range(nf) for arm in a.arms for s in a.seeds]
    tasks.sort(key=lambda t: -cost(a.folds, t[2], t[4]))  # longest first keeps all cores busy to the end
    print(f"{len(tasks)} cells, {a.jobs} workers x 4 threads", flush=True)
    if a.dry_run:
        sys.exit(0)
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=20) as pool:
        for i, (path, msg) in enumerate(pool.imap_unordered(run_cell, tasks, chunksize=1)):
            print(f"[{i + 1}/{len(tasks)}] {time.strftime('%H:%M:%S')} {os.path.basename(path)} {msg}", flush=True)
    rows = [json.load(open(os.path.join(a.out, "cells", f))) for f in sorted(os.listdir(os.path.join(a.out, "cells")))
            if f.endswith(".json")]
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "results.csv"), index=False)
    print("wrote", os.path.join(a.out, "results.csv"), len(rows), "rows", flush=True)
