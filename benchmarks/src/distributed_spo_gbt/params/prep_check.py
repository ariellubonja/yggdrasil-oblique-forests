"""params.py check-prep: re-derive every imputed cell of run_suite.make_folds fold files from train_nan.csv + folds.json.

Each NaN cell of the source must hold float32 of the "%.9g" text of the float64 train-fold column mean in both fold
files (test reuses the train mean), 0.0 for an all-NaN train-fold column. That text round trip can land 1 float32 ulp
off float32(mean) (measured 2026-11-29): counted and reported, not a failure, since it is what make_folds writes. Folds whose folds.json declares categorical_nan_policy=train_fold_mode
(MAIN, uncommitted, 2026-11-29) check the columns in <source>/categorical_columns.json against the train-fold most
frequent value instead (tie rule assumed: smallest value). Every non-NaN cell must equal float32(source).
Needs numpy + pandas (make_folds' own reader, so means are computed the same way).
"""
import json
import os

import numpy as np
import pandas as pd

POLICIES = (None, "train_fold_mean", "train_fold_mode")


def _rows(rec, n):
    if "train_idx" in rec:
        return np.asarray(rec["train_idx"]), np.asarray(rec["test_idx"])
    a, b = rec["train_range"], rec["test_range"]
    return np.arange(*a), np.arange(*b)


def check_dataset(fold_dir, nan_csv, max_report=5):
    """(ok, summary line, [problem lines])."""
    name = os.path.basename(fold_dir.rstrip("/"))
    meta = json.load(open(os.path.join(fold_dir, "folds.json")))
    policy = meta.get("categorical_nan_policy")
    if policy not in POLICIES:
        return False, f"FAIL prep {name}: unknown categorical_nan_policy {policy!r}", []
    label = meta["label_col"]
    src = pd.read_csv(nan_csv)
    feats = [c for c in src.columns if c != label]
    cats = set()
    if policy == "train_fold_mode":
        cats = set(json.load(open(os.path.join(os.path.dirname(nan_csv), "categorical_columns.json")))["categorical"])
    X = src[feats].to_numpy(np.float64)
    nan = np.isnan(X)
    import sys  # 2026-12-05: a registry categorical column with NaN must be mode-imputed, never the mean code
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "spaa27_experiments"))
    from run_suite import registry_categoricals
    if unmarked := [c for c in registry_categoricals(name) if c in feats and c not in cats and src[c].isna().any()]:
        return False, (f"FAIL prep {name}: categorical columns with NaN imputed with the mean code (not in "
                       f"categorical_columns.json): {unmarked[:8]}"), []
    probs, n_imp, n_mode, n_folds, n_ulp, max_ulp = [], {"train": 0, "test": 0}, 0, 0, 0, 0.0
    for k, rec in sorted(meta["indices"].items(), key=lambda kv: int(kv[0])):
        tr_idx, te_idx = _rows(rec, len(src))
        tr = src.iloc[tr_idx]
        means = tr[feats].mean(skipna=True).fillna(0.0).to_numpy(np.float64)  # run_suite._fold_column_means
        want = means.copy()
        for j, c in enumerate(feats):
            if c in cats:
                vc = tr[c].dropna().value_counts()
                want[j] = min(v for v, n in vc.items() if n == vc.max()) if len(vc) else 0.0
        txt = np.array([float("%.9g" % v) for v in want])  # make_folds writes float_format="%.9g" (run_suite.py:274)
        for side, idx in (("train", tr_idx), ("test", te_idx)):
            path = os.path.join(fold_dir, f"fold{k}_{side}.csv")
            if not os.path.exists(path):
                probs.append(f"fold {k} {side}: {path} missing")
                continue
            got = pd.read_csv(path)
            if list(got.columns) != list(src.columns) or len(got) != len(idx):
                probs.append(f"fold {k} {side}: shape/columns differ from source rows ({len(got)} vs {len(idx)})")
                continue
            G = got[feats].to_numpy(np.float64).astype(np.float32)
            m = nan[idx]
            exp = np.where(m, txt[None, :], X[idx]).astype(np.float32)
            bad = ~((G == exp) | (np.isnan(G) & np.isnan(exp)))
            n_imp[side] += int(m.sum())
            w32 = np.broadcast_to(want.astype(np.float32)[None, :], G.shape)
            off = m & (G != w32)
            n_ulp += int(off.sum())
            if off.any():
                max_ulp = max(max_ulp, float(np.max(np.abs(G[off] - w32[off]) / np.spacing(np.abs(w32[off])))))
            n_mode += int(m[:, [j for j, c in enumerate(feats) if c in cats]].sum()) if cats else 0
            rec_n = rec.get(f"n_nan_cells_imputed_{side}")
            if rec_n is not None and rec_n != int(m.sum()):
                probs.append(f"fold {k} {side}: folds.json records {rec_n} imputed cells, source has {int(m.sum())} NaN")
            for kind, mask in (("imputed", bad & m), ("non-NaN", bad & ~m)):
                if mask.any():
                    r, c = np.argwhere(mask)[0]
                    probs.append(f"fold {k} {side}: {int(mask.sum())} {kind} cells differ, first {feats[c]} row {idx[r]}: "
                                 f"file {G[r, c]!r}, expected {exp[r, c]!r}")
        n_folds += 1
    rule = "mean" + (f", {len(cats)} categorical columns by mode ({n_mode} cells)" if cats else "")
    line = (f"{'FAIL' if probs else 'OK'} prep {name}: {n_imp['train'] + n_imp['test']} imputed cells over {n_folds} "
            f"folds (train {n_imp['train']}, test {n_imp['test']}), rule train-fold {rule}; {n_ulp} cells differ from "
            f"float32(mean) by the %.9g text round trip (max {max_ulp:g} ulp)")
    return not probs, line, probs[:max_report] + ([f"... {len(probs) - max_report} more"] if len(probs) > max_report else [])


def main(folds_root, sources, datasets=()):
    """sources: dirs holding <dataset>/train_nan.csv. Returns the exit code."""
    names = datasets or sorted(d for d in os.listdir(folds_root)
                               if any(os.path.exists(os.path.join(s, d, "train_nan.csv")) for s in sources))
    ok_all = True
    for d in names:
        nan_csv = next((os.path.join(s, d, "train_nan.csv") for s in sources
                        if os.path.exists(os.path.join(s, d, "train_nan.csv"))), None)
        if nan_csv is None or not os.path.exists(os.path.join(folds_root, d, "folds.json")):
            print(f"FAIL prep {d}: train_nan.csv or folds.json missing")
            ok_all = False
            continue
        ok, line, probs = check_dataset(os.path.join(folds_root, d), nan_csv)
        print(line)
        for p in probs:
            print(f"  {p}")
        ok_all &= ok
    return 0 if ok_all else 1


def selftest():
    """A fold built by the recipe passes, a fold imputed with the full-dataset mean fails."""
    import shutil
    import tempfile
    t = tempfile.mkdtemp()
    try:
        src = pd.DataFrame({"a": [1.0, np.nan, 2.0, 7.0, np.nan, 4.0], "b": [np.nan] * 3 + [1.0, 2.0, 3.0],
                            "label": [0, 1, 0, 1, 0, 1]})
        os.makedirs(os.path.join(t, "src/d"))
        os.makedirs(os.path.join(t, "folds/d"))
        nan_csv, fold_dir = os.path.join(t, "src/d/train_nan.csv"), os.path.join(t, "folds/d")
        src.to_csv(nan_csv, index=False, float_format="%.9g")
        tr, te = [0, 1, 2, 4], [3, 5]
        json.dump({"label_col": "label", "indices": {"0": {"train_idx": tr, "test_idx": te}}},
                  open(os.path.join(fold_dir, "folds.json"), "w"))

        def write(means):
            for side, idx in (("train", tr), ("test", te)):
                src.iloc[idx].fillna(means).to_csv(os.path.join(fold_dir, f"fold0_{side}.csv"), index=False,
                                                   float_format="%.9g")
        write(src.iloc[tr][["a", "b"]].mean().fillna(0.0))  # recipe: train-fold mean, all-NaN column -> 0.0
        cases = [("recipe fold passes", check_dataset(fold_dir, nan_csv)[0], True)]
        write(src[["a", "b"]].mean())  # full-dataset mean: the mistake the check exists for
        cases.append(("full-dataset mean fails", check_dataset(fold_dir, nan_csv)[0], False))
    finally:
        shutil.rmtree(t)
    for n, got, want in cases:
        print(f"{'PASS' if got == want else 'FAIL'} prep selftest {n}")
    return 0 if all(g == w for _, g, w in cases) else 1


if __name__ == "__main__":
    import sys
    sys.exit(selftest() if sys.argv[1:2] == ["selftest"] else print(__doc__) or 0)
