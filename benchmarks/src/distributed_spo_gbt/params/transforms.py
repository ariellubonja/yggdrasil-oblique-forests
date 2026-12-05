#!/usr/bin/env python3
"""Registered fold-file transforms for appendix-tier experiments (eval_suites.json "tier", REPLICABILITY.md section K).

  python3 transforms.py apply <transform> --folds <suite folds root> --out <derived root> [--cat_columns <json>]
                              [--suite kdd28_tabarena33] [--only ds,...] [--jobs N]
--cat_columns: params/cat_columns.json (default, the --suite section, each dataset's task) or a flat {dataset: [columns]}
(classification). --folds may hold {dataset}. Label column: the suite's label_col, else <folds>/<dataset>/meta.json.
  python3 transforms.py check-codes --folds <suite folds root> --out <derived dir> [--suite S] [--only ds,...]
  python3 transforms.py list
  python3 transforms.py selftest

apply writes <out>/<transform>/<dataset>/fold<k>_{train,test}.csv and <out>/<transform>/derived_manifest.json:
{transform, code_sha, suite, cells: {"<dataset>/fold<k>": {src, derived, features}}}, src and derived being data_sha
values (train sha256[:16]+test sha256[:16]). The driver checks the source folds against the suite and the derived files
against this manifest, then stamps the rows eval_suite=<suite>~<transform>. Only appendix-tier floats that declare the
transform read such rows. Cells are edited as text, so untouched columns keep their bytes. Python 3 stdlib only.
A transform is fn(header, train_rows, test_rows, cats, label, task) -> (header, train_rows, test_rows). Mean-label
targets: regression = the float label, classification = the label as a float, or for string labels 1 iff the row's
class is the positive class (least frequent in the training fold, ties: the larger string, the CC18 suite's AUC class).
"""
import collections
import csv
import hashlib
import json
import multiprocessing
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalsuite  # noqa: E402

MANIFEST = "derived_manifest.json"
REGISTRY_PATH = os.path.join(HERE, "cat_columns.json")
OOF_PARTS, OOF_SEED = 5, 1
csv.field_size_limit(1 << 30)


def code_sha():
    """sha256[:16] of this file (CRLF read as LF): a derived manifest is only valid for the code that wrote it."""
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def _cols(header, cats, label):
    missing = [c for c in cats if c not in header]
    if missing or label not in header or label in cats:
        raise ValueError(f"categorical columns {missing} not in the header, or label {label!r} missing/categorical")
    return [header.index(c) for c in cats], header.index(label)


def drop_categoricals(header, train, test, cats, label, task="classification"):
    """Removes the categorical columns."""
    idx, _ = _cols(header, cats, label)
    keep = [i for i in range(len(header)) if i not in set(idx)]
    return [header[i] for i in keep], [[r[i] for i in keep] for r in train], [[r[i] for i in keep] for r in test]


def targets(train, li, task):
    """Mean-label target per training row (module docstring): floats, or 0/1 of the positive class for string labels."""
    labels = [r[li] for r in train]
    try:
        return [float(v) for v in labels]
    except ValueError:
        if task == "regression":
            raise
    cnt = collections.Counter(labels)
    pos = max(cnt, key=lambda v: (-cnt[v], v))  # least frequent, ties: the larger string
    return [1.0 if v == pos else 0.0 for v in labels]


def _stats(rows, idx, ys, part=None):
    """Per categorical column {category: [target sum, count]}, plus the overall [sum, count]."""
    per, tot = [collections.defaultdict(lambda: [0.0, 0]) for _ in idx], [0.0, 0]
    for n, r in enumerate(rows):
        if part is not None and part[n] is None:
            continue
        y = ys[n]
        tot[0] += y
        tot[1] += 1
        for j, i in enumerate(idx):
            if r[i].strip() == "":
                raise ValueError(f"empty categorical cell in column {i}: impute before a mean-label transform")
            s = per[j][r[i]]
            s[0] += y
            s[1] += 1
    return per, tot


def _encode(rows, idx, per, tot):
    prior = repr(tot[0] / tot[1])
    out = [list(r) for r in rows]
    for r in out:
        for j, i in enumerate(idx):
            s = per[j].get(r[i])
            r[i] = repr(s[0] / s[1]) if s and s[1] else prior  # unseen category: the training-fold label mean
    return out


def mean_label(header, train, test, cats, label, task="classification"):
    """Each category -> its mean label over the whole training fold (unseen in test: the training-fold label mean)."""
    idx, li = _cols(header, cats, label)
    per, tot = _stats(train, idx, targets(train, li, task))
    return header, _encode(train, idx, per, tot), _encode(test, idx, per, tot)


def oof_parts(labels, k=OOF_PARTS, seed=OOF_SEED):
    """Part id per row: rows of each label value shuffled (one seeded RNG, values in sorted order), dealt round-robin."""
    rng, part = random.Random(seed), [0] * len(labels)
    groups = collections.defaultdict(list)
    for n, y in enumerate(labels):
        groups[y].append(n)
    for y in sorted(groups):
        rng.shuffle(groups[y])
        for pos, n in enumerate(groups[y]):
            part[n] = pos % k
    return part


def mean_label_oof(header, train, test, cats, label, task="classification"):
    """Out-of-fold mean label: a training row's category -> its mean label over the OTHER 4 of 5 label-stratified parts
    (regression: unstratified, one seeded shuffle; category unseen there: those parts' label mean). Test rows use the
    whole training fold, as mean_label does."""
    idx, li = _cols(header, cats, label)
    ys = targets(train, li, task)
    part = oof_parts([r[li] for r in train] if task != "regression" else [""] * len(train))
    per, tot = _stats(train, idx, ys)
    out = [list(r) for r in train]
    parts = [_stats(train, idx, ys, [n if part[n] == p else None for n in range(len(train))]) for p in range(OOF_PARTS)]
    for p in range(OOF_PARTS):
        pper, ptot = parts[p]
        if task == "regression":  # sums over the other parts: no total-minus-part cancellation on float labels
            rest = [sum(parts[q][1][0] for q in range(OOF_PARTS) if q != p), tot[1] - ptot[1]]
            prior = repr(rest[0] / rest[1]) if rest[1] else repr(tot[0] / tot[1])
        else:
            rest_n = tot[1] - ptot[1]
            prior = repr((tot[0] - ptot[0]) / rest_n) if rest_n else repr(tot[0] / tot[1])
        for n, r in enumerate(out):
            if part[n] != p:
                continue
            for j, i in enumerate(idx):
                if task == "regression":
                    cat = train[n][i]
                    cs = [parts[q][0][j].get(cat, (0.0, 0)) for q in range(OOF_PARTS) if q != p]
                    num, cnt = sum(x[0] for x in cs), sum(x[1] for x in cs)
                    r[i] = repr(num / cnt) if cnt else prior
                    continue
                a, b = per[j][train[n][i]], pper[j].get(train[n][i], (0.0, 0))
                r[i] = repr((a[0] - b[0]) / (a[1] - b[1])) if a[1] - b[1] else prior
    return header, out, _encode(test, idx, per, tot)


def _std_div(cols):
    """Per column: train-fold population std (ddof 0, two passes in row order), None when < 1e-6 (column kept as is)."""
    out = []
    for c in cols:
        m = sum(c) / len(c)
        sd = (sum((x - m) * (x - m) for x in c) / len(c)) ** 0.5
        out.append(sd if sd >= 1e-6 else None)
    return out


def train_std_scale(header, train, test, cats, label, task="classification"):
    """Every feature column divided by its training-fold std (ddof 0), test reuses it, std < 1e-6 unchanged, no
    centering, label untouched: SPO normalization STANDARD_DEVIATION emulated in the data (tab:spo-ordinal-feature-scaling,
    as runs/2026-11-21_..._feature_scaling_.../scale_folds*.py). `cats` is unused: every non-label column is scaled."""
    li = header.index(label)
    feat = [i for i in range(len(header)) if i != li]
    div = _std_div([[float(r[i]) for r in train] for i in feat])

    def enc(rows):
        out = []
        for r in rows:
            r = list(r)
            for i, d in zip(feat, div):
                if d is not None:
                    r[i] = repr(float(r[i]) / d)
            out.append(r)
        return out
    return header, enc(train), enc(test)


REGISTRY = {"drop_categoricals": drop_categoricals, "mean_label": mean_label, "mean_label_oof": mean_label_oof,
            "train_std_scale": train_std_scale}


def _read(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        return next(rd), list(rd)


def _write(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    os.replace(path + ".part", path)


def _rows(path):
    """(header, row iterator) of a CSV, streamed: bosch / pascal_dna folds do not fit in RAM as Python lists."""
    f = open(path, newline="")
    rd = csv.reader(f)
    return next(rd), rd


def _stream(name, src, dst, cats, label, task):
    """REGISTRY[name] over files, two passes over the training fold, rows never held: same bytes as the list form
    (same row-order sums, same repr, same writer; stream_selftest compares them)."""
    h, tr = _rows(src[0])
    h2, _ = _rows(src[1])
    if h != h2:
        raise ValueError(f"{src}: train and test headers differ")
    idx, li = _cols(h, cats, label)
    os.makedirs(os.path.dirname(dst[0]), exist_ok=True)

    def write(path, header, rows):
        with open(path + ".part", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
        os.replace(path + ".part", path)

    if name == "train_std_scale":  # small suites (CC18, TabArena): columns held once, same arithmetic as the list form
        feat = [i for i in range(len(h)) if i != li]
        rows = [[float(r[i]) for i in feat] for r in _rows(src[0])[1]]
        div = _std_div([list(c) for c in zip(*rows)])
        del rows
        for s_, d_ in zip(src, dst):
            write(d_, h, ([repr(float(v) / dv) if (dv := dd.get(i)) else v for i, v in enumerate(r)]
                          for dd in [dict(zip(feat, div))] for r in _rows(s_)[1]))
        return h
    if name == "drop_categoricals":
        keep = [i for i in range(len(h)) if i not in set(idx)]
        nh = [h[i] for i in keep]
        for s_, d_ in zip(src, dst):
            write(d_, nh, ([r[i] for i in keep] for r in _rows(s_)[1]))
        return nh
    labels = [r[li] for r in tr]
    ys = targets([[v] for v in labels], 0, task)
    oof = name == "mean_label_oof"
    part = oof_parts(labels if task != "regression" else [""] * len(labels)) if oof else None
    del labels
    per, tot = [collections.defaultdict(lambda: [0.0, 0]) for _ in idx], [0.0, 0]
    pper = [[collections.defaultdict(lambda: [0.0, 0]) for _ in idx] for _ in range(OOF_PARTS)] if oof else None
    ptot = [[0.0, 0] for _ in range(OOF_PARTS)] if oof else None
    for n, r in enumerate(_rows(src[0])[1]):  # pass 2: whole-fold (and per-part) stats in row order, as _stats
        y = ys[n]
        tot[0] += y
        tot[1] += 1
        if oof:
            pt = ptot[part[n]]
            pt[0] += y
            pt[1] += 1
        for j, i in enumerate(idx):
            if r[i].strip() == "":
                raise ValueError(f"empty categorical cell in column {i}: impute before a mean-label transform")
            st = per[j][r[i]]
            st[0] += y
            st[1] += 1
            if oof:
                st = pper[part[n]][j][r[i]]
                st[0] += y
                st[1] += 1
    prior = repr(tot[0] / tot[1])

    def enc(rows):  # test rows, and every training row of mean_label: the whole-fold means
        for r in rows:
            r = list(r)
            for j, i in enumerate(idx):
                st = per[j].get(r[i])
                r[i] = repr(st[0] / st[1]) if st and st[1] else prior
            yield r

    reg = task == "regression"  # regression: sums over the other parts (no total-minus-part cancellation)

    def enc_oof(rows):
        priors = []
        for p in range(OOF_PARTS):
            rest = tot[1] - ptot[p][1]
            num = sum(ptot[q][0] for q in range(OOF_PARTS) if q != p) if reg else tot[0] - ptot[p][0]
            priors.append(repr(num / rest) if rest else repr(tot[0] / tot[1]))
        for n, r in enumerate(rows):
            r, p = list(r), part[n]
            for j, i in enumerate(idx):
                if reg:
                    cs = [pper[q][j].get(r[i], (0.0, 0)) for q in range(OOF_PARTS) if q != p]
                    num, cnt = sum(x[0] for x in cs), sum(x[1] for x in cs)
                    r[i] = repr(num / cnt) if cnt else priors[p]
                    continue
                a, b = per[j][r[i]], pper[p][j].get(r[i], (0.0, 0))
                r[i] = repr((a[0] - b[0]) / (a[1] - b[1])) if a[1] - b[1] else priors[p]
            yield r

    write(dst[0], h, (enc_oof if oof else enc)(_rows(src[0])[1]))
    write(dst[1], h, enc(_rows(src[1])[1]))
    return h


def _apply_cell(job):
    name, src, dst, cats, label, task = job
    nh = _stream(name, src, dst, cats, label, task)
    sha = [evalsuite._sha_file(p) for p in (*src, *dst)]
    return {"src": evalsuite.data_sha(*sha[:2]), "derived": evalsuite.data_sha(*sha[2:]), "features": len(nh) - 1,
            "task": task}


def suite_cats(j, suite):
    """{dataset: {"columns", "task"}} of a cat_columns.json (its suite section) or of a flat {dataset: [columns]}."""
    if "suites" in j:
        return j["suites"].get(suite, {})
    return {d: {"columns": c, "task": "classification"} for d, c in j.items()}


def apply(name, folds, out, cats, suite="kdd28_tabarena33", only=(), jobs=None):
    spec = evalsuite.load_suite(suite)
    base, plan = os.path.join(out, name), []
    for ds in sorted(cats):
        if only and ds not in only:
            continue
        if ds not in spec["datasets"]:
            sys.exit(f"transforms: {ds} is not in suite {suite}")
        root = folds.format(dataset=ds)
        label = spec.get("label_col") or json.load(open(os.path.join(root, ds, "meta.json")))["label_col"]
        for k in spec["datasets"][ds]:
            rel = [spec["files"][s].format(dataset=ds, fold=k) for s in ("train", "test")]
            plan.append((f"{ds}/fold{k}", (name, [os.path.join(root, r) for r in rel],
                                          [os.path.join(base, r) for r in rel], cats[ds]["columns"], label,
                                          cats[ds]["task"])))
    if not plan:
        sys.exit(f"transforms: no dataset of suite {suite} to transform (--cat_columns section or --only matches none)")
    with multiprocessing.Pool(jobs or min(32, os.cpu_count() or 1)) as pool:
        cells = dict(zip([k for k, _ in plan], pool.map(_apply_cell, [j for _, j in plan])))
    mpath, old = os.path.join(base, MANIFEST), {}
    if os.path.exists(mpath):
        prev = json.load(open(mpath))
        if prev.get("code_sha") == code_sha() and prev.get("suite") == suite:  # same code: keep the other datasets
            old = prev["cells"]
    with open(mpath + ".part", "w") as f:
        json.dump({"transform": name, "code_sha": code_sha(), "suite": suite, "cells": dict(sorted({**old, **cells}.items()))},
                  f, indent=0)
    os.replace(mpath + ".part", mpath)
    print(f"{name}: {len(cells)} cells -> {base} ({MANIFEST}: {len(old | cells)} cells, code {code_sha()})")


CODES = "codes_check.json"


def _codes_cell(job):
    """Non-integer or empty categorical cells per column of one fold's train and test files (0 = clean)."""
    src, cats = job
    bad = collections.Counter()
    for path in src:
        h, rows = _rows(path)
        missing = [c for c in cats if c not in h]
        if missing:
            raise ValueError(f"{path}: categorical columns {missing[:5]} not in the header")
        idx = [h.index(c) for c in cats]
        for r in rows:
            for c, i in zip(cats, idx):
                try:
                    ok = float(r[i]).is_integer()
                except ValueError:
                    ok = False
                if not ok:
                    bad[c] += 1
    return {"train_sha": evalsuite._sha_file(src[0]), "test_sha": evalsuite._sha_file(src[1]), "columns": sorted(cats),
            "bad": dict(sorted(bad.items()))}


GUARD_CACHE = os.path.expanduser("~/.cache/kdd28_categorical_codes")


def codes_guard(pairs, sha, cache_dir=GUARD_CACHE, jobs=None):
    """Driver guard (2026-12-05): {(train, test): categorical columns} -> {(train, test): {column: bad cells}} of the
    pairs whose categorical cells are not all integer codes (a categorical NaN filled with the mean code, an empty cell).
    sha: {path: sha256}. Verdicts are cached per (train sha, test sha, columns), so each fold file is scanned once."""
    os.makedirs(cache_dir, exist_ok=True)
    res, todo = {}, []
    for (tr, te), cols in pairs.items():
        k = hashlib.sha256(f"{sha[tr]}+{sha[te]}+{','.join(sorted(cols))}".encode()).hexdigest()[:32]
        p = os.path.join(cache_dir, k + ".json")
        if os.path.exists(p):
            res[(tr, te)] = json.load(open(p))["bad"]
        else:
            todo.append(((tr, te), sorted(cols), p))
    if todo:
        with multiprocessing.Pool(jobs or min(32, os.cpu_count() or 1)) as pool:
            for ((tr, te), cols, p), r in zip(todo, pool.map(_codes_cell, [(pr, c) for pr, c, _ in todo])):
                with open(p + ".part", "w") as f:
                    json.dump({"train": tr, "test": te, **r}, f)
                os.replace(p + ".part", p)
                res[(tr, te)] = r["bad"]
    return {pr: b for pr, b in res.items() if b}


def check_codes(folds, out, cats, suite, only=(), jobs=None):
    """Writes <out>/codes_check.json: per <dataset>/fold<k> the cells of each categorical column that are not integer
    codes (mean-imputed NaN of folds older than the 2026-11-29 mode rule, or real values). The driver runs a
    cathandling cell only when its fold is recorded clean for the files it reads."""
    spec, plan = evalsuite.load_suite(suite), []
    for ds in sorted(cats):
        if only and ds not in only:
            continue
        if ds not in spec["datasets"]:
            sys.exit(f"transforms: {ds} is not in suite {suite}")
        root = folds.format(dataset=ds)
        for k in spec["datasets"][ds]:
            plan.append((f"{ds}/fold{k}", ([os.path.join(root, spec["files"][s].format(dataset=ds, fold=k))
                                             for s in ("train", "test")], cats[ds]["columns"])))
    if not plan:
        sys.exit(f"transforms: no dataset of suite {suite} to check (--cat_columns section or --only matches none)")
    with multiprocessing.Pool(jobs or min(32, os.cpu_count() or 1)) as pool:
        cells = dict(zip([k for k, _ in plan], pool.map(_codes_cell, [j for _, j in plan])))
    mpath, old = os.path.join(out, CODES), {}
    if os.path.exists(mpath):
        prev = json.load(open(mpath))
        if prev.get("suite") == suite:
            old = prev["cells"]
    os.makedirs(out, exist_ok=True)
    with open(mpath + ".part", "w") as f:
        json.dump({"suite": suite, "cells": dict(sorted({**old, **cells}.items()))}, f, indent=0)
    os.replace(mpath + ".part", mpath)
    dirty = {k: v["bad"] for k, v in cells.items() if v["bad"]}
    print(f"check-codes {suite}: {len(cells)} folds, {len(dirty)} with non-integer categorical cells -> {mpath}")
    for k, v in sorted(dirty.items())[:20]:
        print(f"  {k}: " + ", ".join(f"{c} {n}" for c, n in list(v.items())[:6]))


def codes_ok(path, key, train_sha, test_sha, columns):
    """None, or why the fold `key` (<dataset>/fold<k>) is not recorded clean in codes_check.json for these files and
    exactly these categorical columns."""
    if not os.path.exists(path):
        return f"no {CODES} at {path}: run transforms.py check-codes"
    c = json.load(open(path)).get("cells", {}).get(key)
    if c is None:
        return f"{path}: no fold {key} (run transforms.py check-codes)"
    if (c["train_sha"], c["test_sha"]) != (train_sha, test_sha):
        return f"{key}: checked files differ from the fold files now (rerun transforms.py check-codes)"
    if c.get("columns") != sorted(columns):
        return f"{key}: checked another categorical column list than the run's (rerun transforms.py check-codes)"
    if c["bad"]:
        return f"{key}: non-integer categorical cells " + ", ".join(f"{k} {v}" for k, v in list(c["bad"].items())[:4]) \
            + " (folds older than the 2026-11-29 categorical-NaN mode rule: rebuild them, or --exclude the dataset)"
    return None


def check_derived(manifest, name, key, src_sha, derived_sha, suite):
    """None, or why the derived files of cell `key` (<dataset>/fold<k>) are not the registered transform of the source."""
    if name not in REGISTRY:
        return f"transform {name!r} is not registered in transforms.py (known: {', '.join(REGISTRY)})"
    if not os.path.exists(manifest):
        return f"no {MANIFEST} at {manifest}: write the derived folds with transforms.py apply {name}"
    m = json.load(open(manifest))
    c = m.get("cells", {}).get(key)
    for got, want, what in ((m.get("transform"), name, "transform"), (m.get("code_sha"), code_sha(), "transforms.py sha"),
                            (m.get("suite"), suite, "suite")):
        if got != want:
            return f"{manifest}: {what} is {got!r}, expected {want!r} (rerun transforms.py apply {name})"
    if c is None:
        return f"{manifest}: no cell {key}"
    if c["src"] != src_sha:
        return f"{key}: derived from source {c['src']}, the source folds are now {src_sha or '<unreadable>'}"
    if c["derived"] != derived_sha:
        return f"{key}: derived files are {derived_sha or '<unreadable>'}, the manifest records {c['derived']}"
    return None


def selftest():
    h = ["x", "c", "label"]
    tr = [["0.10", "a", "1"], ["0.20", "a", "0"], ["0.30", "b", "1"], ["0.40", "b", "1"], ["0.50", "z", "1"],
          ["0.60", "a", "0"], ["0.70", "b", "0"], ["0.80", "a", "1"], ["0.90", "b", "1"], ["1.00", "a", "0"]]
    te = [["1.10", "a", "0"], ["1.20", "q", "1"]]
    cases = []
    dh, dtr, dte = drop_categoricals(h, tr, te, ["c"], "label")
    cases.append(("drop removes the column, keeps text", (dh, dtr[0], dte[1]), (["x", "label"], ["0.10", "1"], ["1.20", "1"])))
    _, mtr, mte = mean_label(h, tr, te, ["c"], "label")
    cases.append(("mean label of a category", (mtr[0][1], mtr[2][1], mtr[4][1]), (repr(2 / 5), repr(3 / 4), "1.0")))
    cases.append(("unseen test category -> training prior", (mte[0][1], mte[1][1]), (repr(2 / 5), repr(6 / 10))))
    cases.append(("untouched cells keep their text", [r[0] for r in mtr] + [r[2] for r in mtr],
                  [r[0] for r in tr] + [r[2] for r in tr]))
    part = oof_parts([r[2] for r in tr])
    cases.append(("oof parts: stratified, deterministic", (part == oof_parts([r[2] for r in tr]),
                  sorted(collections.Counter(p for p, r in zip(part, tr) if r[2] == "1").values()),
                  sorted(collections.Counter(p for p, r in zip(part, tr) if r[2] == "0").values())),
                  (True, [1, 1, 1, 1, 2], [1, 1, 1, 1])))
    _, otr, ote = mean_label_oof(h, tr, te, ["c"], "label")
    want = []
    for n, r in enumerate(tr):  # brute force: mean over the other parts' rows of the same category
        rest = [float(q[2]) for m, q in enumerate(tr) if part[m] != part[n]]
        same = [float(q[2]) for m, q in enumerate(tr) if part[m] != part[n] and q[1] == r[1]]
        want.append(repr(sum(same) / len(same)) if same else repr(sum(rest) / len(rest)))
    cases.append(("oof = mean over the other parts (brute force)", [r[1] for r in otr], want))
    cases.append(("oof singleton never sees its own label", otr[4][1] != "1.0", True))
    cases.append(("oof test rows = whole-fold mean label", [r[1] for r in ote], [r[1] for r in mte]))
    try:
        mean_label(h, tr + [["1", "", "0"]], te, ["c"], "label")
        cases.append(("empty categorical cell stops", False, True))
    except ValueError:
        cases.append(("empty categorical cell stops", True, True))
    rh = ["x", "c", "label"]
    rtr = [[f"{n / 10:.2f}", "ab"[n % 2], f"{n * 1.5:.1f}"] for n in range(20)]
    _, rot, _ = mean_label_oof(rh, rtr, [["0", "a", "0"]], ["c"], "label", "regression")
    rp = oof_parts([""] * len(rtr))
    cases.append(("regression oof: 5 parts of 4 rows", sorted(collections.Counter(rp).values()), [4, 4, 4, 4, 4]))
    rwant = []
    for n, r in enumerate(rtr):
        same = [float(q[2]) for m, q in enumerate(rtr) if rp[m] != rp[n] and q[1] == r[1]]
        rwant.append(repr(sum(same) / len(same)))
    cases.append(("regression oof = mean over the other parts", [r[1] for r in rot], rwant))
    big = [["0", "a", "1e12" if n == 0 else "0.001"] for n in range(30)]
    bp = oof_parts([""] * len(big))
    _, bo, _ = mean_label_oof(h, big, [], ["c"], "label", "regression")
    cases.append(("regression oof: 0.001 labels next to 1e12 stay 0.001 where the 1e12 row is out",
                  all(bo[n][1] == repr(0.001 * sum(1 for m in range(30) if bp[m] != bp[n]) / sum(1 for m in range(30) if bp[m] != bp[n]))
                      for n in range(30) if bp[n] == bp[0] and n != 0), True))
    st = [["0.1", "a", "yes"], ["0.2", "a", "no"], ["0.3", "b", "no"], ["0.4", "b", "no"]]
    _, sm, _ = mean_label(h, st, [], ["c"], "label")
    cases.append(("string labels: positive = least frequent class", (sm[0][1], sm[2][1]), (repr(0.5), repr(0.0))))
    cases.append(("string tie: the larger string", targets([["x", "b"], ["x", "a"], ["x", "ab"]], 1, "classification"),
                  [1.0, 0.0, 0.0]))
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rng = random.Random(7)
        hh = ["x", "c1", "c2", "label"]
        for task, lab in (("classification", lambda: str(rng.randint(0, 1))), ("regression", lambda: f"{rng.random() * 9:.3f}"),
                          ("classification", lambda: rng.choice(["yes", "no", "no"]))):
            trs = [[f"{rng.random():.5f}", str(rng.randint(0, 6)), f"{rng.randint(0, 20)}.0", lab()] for _ in range(400)]
            tes = [[f"{rng.random():.5f}", str(rng.randint(0, 8)), f"{rng.randint(0, 22)}.0", lab()] for _ in range(90)]
            src = [os.path.join(td, "s_train.csv"), os.path.join(td, "s_test.csv")]
            _write(src[0], hh, trs)
            _write(src[1], hh, tes)
            for nm, fn in REGISTRY.items():
                dst = [os.path.join(td, nm, "train.csv"), os.path.join(td, nm, "test.csv")]
                _stream(nm, src, dst, ["c1", "c2"], "label", task)
                lh, ltr, lte = fn(hh, trs, tes, ["c1", "c2"], "label", task)
                ref = [os.path.join(td, "ref_train.csv"), os.path.join(td, "ref_test.csv")]
                _write(ref[0], lh, ltr)
                _write(ref[1], lh, lte)
                same = all(open(a, "rb").read() == open(b, "rb").read() for a, b in zip(dst, ref))
                cases.append((f"streamed {nm} ({task}) = list form, byte for byte", same, True))
        cc = _codes_cell(([src[0], src[1]], ["c1", "c2"]))
        cases.append(("check-codes: integer codes clean", cc["bad"], {}))
        _write(src[0], hh, trs + [["0.1", "2.5", "", "no"]])
        cases.append(("check-codes: fractional and empty cells", _codes_cell(([src[0], src[1]], ["c1", "c2"]))["bad"],
                      {"c1": 1, "c2": 1}))
    cases.append(("unregistered transform refused", "not registered" in check_derived("x", "nope", "A/fold0", "", "", "s"), True))
    bad = [c for c in cases if c[1] != c[2]]
    for n, got, want_ in cases:
        print(f"{'FAIL' if (n, got, want_) in bad else 'PASS'} transforms selftest {n}" + (f": {got} (want {want_})" if got != want_ else ""))
    return 1 if bad else 0


def main(argv):
    if argv == ["selftest"]:
        return selftest()
    if argv == ["list"]:
        for n, fn in REGISTRY.items():
            print(f"{n}: {fn.__doc__.strip().splitlines()[0]}")
        return 0
    if argv[:1] == ["check-codes"]:
        import argparse
        ap = argparse.ArgumentParser(prog="transforms.py check-codes")
        ap.add_argument("--folds", required=True)
        ap.add_argument("--out", required=True, help="the cathandling table's derived dir (<derived_root>[/<suite>])")
        ap.add_argument("--cat_columns", default=REGISTRY_PATH)
        ap.add_argument("--suite", default="kdd28_tabarena33")
        ap.add_argument("--only", default="")
        ap.add_argument("--jobs", type=int, default=0)
        a = ap.parse_args(argv[1:])
        check_codes(a.folds, a.out, suite_cats(json.load(open(a.cat_columns)), a.suite), a.suite,
                    [x for x in a.only.split(",") if x], a.jobs or None)
        return 0
    if argv[:1] == ["apply"] and len(argv) >= 2:
        import argparse
        ap = argparse.ArgumentParser(prog="transforms.py apply")
        ap.add_argument("transform", choices=sorted(REGISTRY))
        ap.add_argument("--folds", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--cat_columns", default=REGISTRY_PATH, help="params/cat_columns.json or a flat {dataset: [columns]}")
        ap.add_argument("--suite", default="kdd28_tabarena33")
        ap.add_argument("--only", default="")
        ap.add_argument("--jobs", type=int, default=0)
        a = ap.parse_args(argv[1:])
        apply(a.transform, a.folds, a.out, suite_cats(json.load(open(a.cat_columns)), a.suite), a.suite,
              [x for x in a.only.split(",") if x], a.jobs or None)
        return 0
    print(__doc__)
    return 0 if not argv else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
