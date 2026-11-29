#!/usr/bin/env python3
"""Registered fold-file transforms for appendix-tier experiments (eval_suites.json "tier", REPLICABILITY.md section K).

  python3 transforms.py apply <transform> --folds <suite folds root> --out <derived root> --cat_columns <json>
                              [--suite kdd28_tabarena33] [--only ds,...] [--jobs N]
  python3 transforms.py list
  python3 transforms.py selftest

apply writes <out>/<transform>/<dataset>/fold<k>_{train,test}.csv and <out>/<transform>/derived_manifest.json:
{transform, code_sha, suite, cells: {"<dataset>/fold<k>": {src, derived, features}}}, src and derived being data_sha
values (train sha256[:16]+test sha256[:16]). The driver checks the source folds against the suite and the derived files
against this manifest, then stamps the rows eval_suite=<suite>~<transform>. Only appendix-tier floats that declare the
transform read such rows. Cells are edited as text, so untouched columns keep their bytes. Python 3 stdlib only.
A transform is fn(header, train_rows, test_rows, cats, label) -> (header, train_rows, test_rows).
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


def drop_categoricals(header, train, test, cats, label):
    """Removes the categorical columns."""
    idx, _ = _cols(header, cats, label)
    keep = [i for i in range(len(header)) if i not in set(idx)]
    return [header[i] for i in keep], [[r[i] for i in keep] for r in train], [[r[i] for i in keep] for r in test]


def _stats(rows, idx, li, part=None):
    """Per categorical column {category: [label sum, count]}, plus the overall [sum, count]."""
    per, tot = [collections.defaultdict(lambda: [0.0, 0]) for _ in idx], [0.0, 0]
    for n, r in enumerate(rows):
        if part is not None and part[n] is None:
            continue
        y = float(r[li])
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


def mean_label(header, train, test, cats, label):
    """Each category -> its mean label over the whole training fold (unseen in test: the training-fold label mean)."""
    idx, li = _cols(header, cats, label)
    per, tot = _stats(train, idx, li)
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


def mean_label_oof(header, train, test, cats, label):
    """Out-of-fold mean label: a training row's category -> its mean label over the OTHER 4 of 5 label-stratified parts
    (category unseen there: those parts' label mean). Test rows use the whole training fold, as mean_label does."""
    idx, li = _cols(header, cats, label)
    part = oof_parts([r[li] for r in train])
    per, tot = _stats(train, idx, li)
    out = [list(r) for r in train]
    for p in range(OOF_PARTS):
        mask = [n if part[n] == p else None for n in range(len(train))]
        pper, ptot = _stats(train, idx, li, mask)
        rest_n = tot[1] - ptot[1]
        prior = repr((tot[0] - ptot[0]) / rest_n) if rest_n else repr(tot[0] / tot[1])
        for n, r in enumerate(out):
            if part[n] != p:
                continue
            for j, i in enumerate(idx):
                a, b = per[j][train[n][i]], pper[j].get(train[n][i], (0.0, 0))
                r[i] = repr((a[0] - b[0]) / (a[1] - b[1])) if a[1] - b[1] else prior
    return header, out, _encode(test, idx, per, tot)


REGISTRY = {"drop_categoricals": drop_categoricals, "mean_label": mean_label, "mean_label_oof": mean_label_oof}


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


def _apply_cell(job):
    name, src, dst, cats, label = job
    (h, tr), (h2, te) = _read(src[0]), _read(src[1])
    if h != h2:
        raise ValueError(f"{src}: train and test headers differ")
    nh, ntr, nte = REGISTRY[name](h, tr, te, cats, label)
    _write(dst[0], nh, ntr)
    _write(dst[1], nh, nte)
    sha = [evalsuite._sha_file(p) for p in (*src, *dst)]
    return {"src": evalsuite.data_sha(*sha[:2]), "derived": evalsuite.data_sha(*sha[2:]), "features": len(nh) - 1}


def apply(name, folds, out, cats, suite="kdd28_tabarena33", only=(), jobs=None):
    spec = evalsuite.load_suite(suite)
    label, base, plan = spec.get("label_col") or "label", os.path.join(out, name), []
    for ds in sorted(cats):
        if only and ds not in only:
            continue
        if ds not in spec["datasets"]:
            sys.exit(f"transforms: {ds} is not in suite {suite}")
        for k in spec["datasets"][ds]:
            rel = [spec["files"][s].format(dataset=ds, fold=k) for s in ("train", "test")]
            plan.append((f"{ds}/fold{k}", (name, [os.path.join(folds, r) for r in rel],
                                          [os.path.join(base, r) for r in rel], cats[ds], label)))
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
    if argv[:1] == ["apply"] and len(argv) >= 2:
        import argparse
        ap = argparse.ArgumentParser(prog="transforms.py apply")
        ap.add_argument("transform", choices=sorted(REGISTRY))
        ap.add_argument("--folds", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--cat_columns", required=True, help="JSON {dataset: [categorical feature columns]}")
        ap.add_argument("--suite", default="kdd28_tabarena33")
        ap.add_argument("--only", default="")
        ap.add_argument("--jobs", type=int, default=0)
        a = ap.parse_args(argv[1:])
        apply(a.transform, a.folds, a.out, json.load(open(a.cat_columns)), a.suite,
              [x for x in a.only.split(",") if x], a.jobs or None)
        return 0
    print(__doc__)
    return 0 if not argv else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
