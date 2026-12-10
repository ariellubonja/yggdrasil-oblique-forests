#!/usr/bin/env python3
"""Named, versioned dataset lists (dataset_lists.json) and runtime size classes (dataset_runtime.json).

A list version is {suite: [datasets]} per part, keyed by suite because names repeat across suites (credit-g is a
kdd28_tabarena33 and a kdd28_cc18_10fold dataset, other folds). Floats and runs pin "<name>@<version>": a new version
never changes a pinned float. Generators (--dataset_list) exit 2 when their rows miss a listed (suite, dataset, fold)
or hold an unlisted one. The driver (--dataset_list) runs exactly the listed datasets of each table's suite.
Lists come from the selection CSVs (builders below), never typed by hand: `build <name>` recomputes, `--write` adds a version.
Size classes are scheduling hints only (driver --size): no generator reads them.

  dataset_lists.py show [<name>]                      # versions, parts, size classes
  dataset_lists.py build <name> [--write --note TXT]  # recompute from the selection CSVs, diff vs the latest version
  dataset_lists.py check <pin> <csv> [<csv> ...]      # coverage of result/derived CSVs, exit 2 on a gap
  dataset_lists.py runtime [--write]                  # size classes from recorded single-machine SPO cells
  dataset_lists.py selftest
"""
import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalsuite  # noqa: E402

ROOT = evalsuite.ROOT
LISTS_PATH = os.path.join(HERE, "dataset_lists.json")  # own file: eval_suites.json keeps its hand formatting
RUNTIME_PATH = os.path.join(HERE, "dataset_runtime.json")
STOP = "STOP dataset-list:"
LARGE_S = 90.0  # median single-machine SPO train seconds per fold at or above which a dataset is "large"
CC18_SUFFIX = " (CC18)"  # derived CSVs rename CC18 rows (select_where_spo_beats_aa_hao.py)
RUNTIME_PROFILES = ("kdd28_hao.distacc_single_spo", "kdd28_hao.cc18_spo")


def _stop(msg):
    print(f"{STOP} {msg}", file=sys.stderr)
    sys.exit(2)


def load_lists():
    if not os.path.exists(LISTS_PATH):
        return {}
    with open(LISTS_PATH) as f:
        return json.load(f)


def lists(db=None):
    """Lists from dataset_lists.json (a test db may carry its own "dataset_lists")."""
    src = db["dataset_lists"] if db and "dataset_lists" in db else load_lists()
    return {k: v for k, v in src.items() if not k.startswith("_")}


def parse_pin(pin):
    name, sep, ver = (pin or "").partition("@")
    if not sep or not ver.isdigit():
        raise ValueError(f"dataset list pin {pin!r} must be <name>@<version> (a version is never implied)")
    return name, ver


def resolve(pin, db=None):
    """{suite: [datasets]} of a pinned version. Every dataset must be in its suite."""
    db = db or evalsuite.load_db()
    name, ver = parse_pin(pin)
    L = lists(db)
    if name not in L:
        raise ValueError(f"unknown dataset list {name!r}; known: {', '.join(L) or '-'}")
    if ver not in L[name]["versions"]:
        raise ValueError(f"{name} has no version {ver} (versions: {', '.join(L[name]['versions'])})")
    parts = L[name]["versions"][ver]["parts"]
    for suite, names in parts.items():
        spec = evalsuite.load_suite(suite, db)
        bad = [d for d in names if d not in spec["datasets"]]
        if bad:
            raise ValueError(f"{pin}: {bad} not in suite {suite}")
    return {s: list(v) for s, v in parts.items()}


def latest(name, db=None):
    return max(lists(db)[name]["versions"], key=int)


def members_for_suite(parts, suite, db=None):
    """Datasets of a pinned list the driver runs on a table of `suite` (a union suite takes its members' parts)."""
    spec = evalsuite.load_suite(suite, db)
    want = set(parts.get(suite, []))
    for ds, member in spec.get("members", {}).items():
        if ds in parts.get(member, []):
            want.add(ds)
    return want


# ---------------------------------------------------------------- coverage of rows

def _rows(x):
    if hasattr(x, "to_dict"):
        return x.to_dict("records")
    return list(x)


def coverage(rows, pin, db=None):
    """Problems (list of str) of rows vs a pinned list: unstamped rows, unlisted (suite, dataset), missing ones/folds."""
    db = db or evalsuite.load_db()
    parts = resolve(pin, db)
    seen, extra, unstamped = collections.defaultdict(set), collections.Counter(), 0
    for r in _rows(rows):
        suite = evalsuite.split_stamp(evalsuite._v(r, "eval_suite"))[0]
        ds = evalsuite._v(r, "dataset")
        if not suite:
            unstamped += 1
            continue
        if ds.endswith(CC18_SUFFIX):
            ds = ds[: -len(CC18_SUFFIX)]
        if ds not in parts.get(suite, []):
            extra[(suite, ds)] += 1
            continue
        f = evalsuite._v(r, "fold")
        seen[(suite, ds)].add(int(float(f)) if f else None)
    out = []
    if unstamped:
        out.append(f"{unstamped} rows without an eval_suite stamp (the list is keyed by suite)")
    for (s, d), n in sorted(extra.items()):
        out.append(f"{s}/{d}: {n} rows of a dataset not in {pin}")
    for s, names in parts.items():
        spec = evalsuite.load_suite(s, db)
        for d in names:
            want = set(spec["datasets"][d])
            got = seen.get((s, d), set())
            if not got:
                out.append(f"{s}/{d}: listed in {pin}, no rows")
            elif None not in got and want - got:
                out.append(f"{s}/{d}: missing folds {sorted(want - got)}")
    return out


def check(rows, pin, label, db=None):
    """Exit 2 on any coverage problem, else one OK line."""
    try:
        probs = coverage(rows, pin, db)
    except ValueError as e:
        _stop(f"{label}: {e}")
    if probs:
        for p in probs[:30]:
            print(f"{STOP} {label}: {p}", file=sys.stderr)
        _stop(f"{label}: {len(probs)} gap(s) vs dataset list {pin}. Run the missing cells, or pin the version the float "
              "was built for (dataset_lists.json)")
    n = sum(len(v) for v in resolve(pin, db).values())
    print(f"OK dataset-list: {label}: rows cover {pin} exactly ({n} datasets, every suite fold)", file=sys.stderr)


# ---------------------------------------------------------------- driver filter

def filter_cells(cells, pin, suite_of, size=None, key=lambda c: c.key[0], table=lambda c: c.table, db=None):
    """Cells of the listed datasets only (exact names). Exit 2 when a listed dataset of a table's suite has no cell.
    suite_of(table) -> suite. size: "small" / "large" keeps that runtime class (unclassified datasets exit 2)."""
    db = db or evalsuite.load_db()
    try:
        parts = resolve(pin, db)
    except ValueError as e:
        _stop(str(e))
    keep, missing = [], []
    for t in sorted({table(c) for c in cells}):
        suite = suite_of(t)
        if not suite:
            _stop(f"table {t} declares no eval suite (pass --eval_suite, or eval_suites.json _driver_tables)")
        want = members_for_suite(parts, suite, db)
        if size:
            cls = runtime_classes()
            unknown = sorted(d for d in want if f"{suite}/{d}" not in cls)
            if unknown:
                _stop(f"--size {size}: no runtime class for {suite}/{unknown} (dataset_lists.py runtime --write)")
            want = {d for d in want if cls[f"{suite}/{d}"] == size}
        mine = [c for c in cells if table(c) == t and key(c) in want]
        missing += [f"{t} ({suite}): {d}" for d in sorted(want - {key(c) for c in mine})]
        keep += mine
    if missing:
        _stop(f"{pin}: listed datasets with no cell (fold root lacks them?): " + "; ".join(missing[:20]))
    return keep


# ---------------------------------------------------------------- builders (selection CSVs -> parts)

def _where_spo_beats_aa(task):
    import pandas as pd
    F = os.path.join(ROOT, "benchmarks/results/kdd28")
    sel = pd.read_csv(f"{F}/floats/accuracy/tab-accuracy-hao-vs-ydf-params-single-machine/derived/spo_clearly_beats_aa_per_dataset.csv")
    pick = {s: sorted(g.dataset) for s, g in sel[(sel.profile == "kdd28_hao") & sel.pass_rec].groupby("suite")}
    suite = {"spaa": "kdd28_tabarena33", "wide": "kdd28_wide_datasets", "cc18": "kdd28_cc18_10fold",
             "regression": "kdd28_regression"}
    dup = set(pick.get("spaa", [])) | set(pick.get("wide", []))  # CC18 copies of SPAA sets: kept as SPAA (user 2026-12-01)
    parts = ({suite["regression"]: pick.get("regression", [])} if task == "reg" else
             {suite["spaa"]: pick.get("spaa", []), suite["wide"]: pick.get("wide", []),
              suite["cc18"]: [d for d in pick.get("cc18", []) if d not in dup]})
    for run, s in SCREENS:  # candidate screens: rule-F selected_a rows, auc_edge = classification, rel_rmse_red = regression
        c = pd.read_csv(f"{F}/runs/{run}/derived/candidates_per_dataset.csv")
        names = sorted(c[c.selected_a & (c.metric == ("auc_edge" if task == "cls" else "rel_rmse_red"))].dataset)
        if names:
            parts[s] = names
    return {s: v for s, v in parts.items() if v}


SCREENS = [("2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao", "kdd28_wide_real_candidates"),
           ("2026-11-30_beyondarena_candidates_spo_vs_aa_hao", "kdd28_beyondarena_candidates"),
           ("2026-11-23_wide_tall_candidates_spo_vs_aa_hao", "kdd28_wide_tall_candidates")]


W16_COLS = "benchmarks/results/kdd28/floats/accuracy/tab-naive-dist-spo-accuracy-diminishes/derived/w16_columns_{}.csv"


# Sets dropped from a builder's output, with the reason (user decisions).
EXCLUDE = {"where_spo_beats_aa_reg_w16": {"kdd28_wide_tall_candidates": ["loan_default"]}}
# loan_default (user 2026-12-09): f391/f627 overflow float32, distributed SPO diverges at r > 0 (MidThreshold overflow).


def _exclude(name, parts):
    drop = EXCLUDE.get(name, {})
    out = {s: [d for d in v if d not in drop.get(s, [])] for s, v in parts.items()}
    return {s: v for s, v in out.items() if v}


def _min_cols(base_pin, task, min_cols=16):
    """base_pin minus datasets with F < min_cols (user 2026-12-03: no idle workers at W = 16). F = the W = 16 cells'
    held_cols, as select_colrep_w16_r0_to_25pct_hao.py writes it (w16_columns_<task>.csv)."""
    import pandas as pd
    c = pd.read_csv(os.path.join(ROOT, W16_COLS.format(task)))
    F = dict(zip(c.dataset, c.F))
    out = {}
    for s, names in resolve(base_pin).items():
        key = {d: d + CC18_SUFFIX if s == "kdd28_cc18_10fold" else d for d in names}
        miss = [d for d in names if key[d] not in F]
        if miss:
            _stop(f"{base_pin}: no column count for {s}/{miss} in {W16_COLS.format(task)}")
        out[s] = [d for d in names if F[key[d]] >= min_cols]
    return {s: v for s, v in out.items() if v}


def _suite_all(suite):
    """Every dataset of a suite, keyed by the suite its rows are stamped with (a union suite: its members)."""
    spec = evalsuite.load_suite(suite)
    out = {}
    for d in sorted(spec["datasets"]):
        out.setdefault(spec.get("members", {}).get(d, suite), []).append(d)
    return out


BUILDERS = {"where_spo_beats_aa_cls": lambda: _where_spo_beats_aa("cls"),
            "where_spo_beats_aa_reg": lambda: _where_spo_beats_aa("reg"),
            "where_spo_beats_aa_cls_w16": lambda: _min_cols("where_spo_beats_aa_cls@4", "cls"),
            "where_spo_beats_aa_reg_w16": lambda: _exclude("where_spo_beats_aa_reg_w16",
                                                             _min_cols("where_spo_beats_aa_reg@2", "reg")),
            "where_spo_beats_aa_cls_placement_w16": lambda: _min_cols("where_spo_beats_aa_cls_placement@3", "cls"),
            "trunk_colrep_selected": lambda: _suite_all("kdd28_trunk_colrep_selected"),
            "trunk_table_selected": lambda: _suite_all("kdd28_trunk_table_selected")}


# ---------------------------------------------------------------- runtime classes

def runtime_classes():
    if not os.path.exists(RUNTIME_PATH):
        return {}
    with open(RUNTIME_PATH) as f:
        return {k: v["class"] for k, v in json.load(f)["datasets"].items()}


def build_runtime():
    """{suite/dataset: {...}} from rc = 0 single-machine SPO cells (RUNTIME_PROFILES) with an eval_suite stamp."""
    import pandas as pd
    cols = ["dataset", "eval_suite", "train_s", "profile", "rc", "threads", "machine"]
    xs = []
    for f in sorted(glob.glob(os.path.join(ROOT, "benchmarks/results/kdd28/runs/**/results.csv"), recursive=True)):
        head = pd.read_csv(f, nrows=0).columns
        if not {"eval_suite", "train_s", "profile", "dataset"} <= set(head):
            continue
        x = pd.read_csv(f, low_memory=False, usecols=[c for c in cols if c in head])
        x = x[(x.rc == 0) & x.profile.isin(RUNTIME_PROFILES) & x.eval_suite.notna() & x.train_s.notna()]
        x = x[~x.eval_suite.astype(str).str.contains(evalsuite.DERIVED_SEP) & x.eval_suite.isin(evalsuite.load_db()["suites"])]
        if len(x):
            xs.append(x.assign(src=os.path.relpath(os.path.dirname(f), ROOT)))
    x = pd.concat(xs)
    out = {}
    for (s, d), g in sorted(x.groupby(["eval_suite", "dataset"])):
        med = float(g.train_s.median())
        out[f"{s}/{d}"] = {"class": "large" if med >= LARGE_S else "small", "single_spo_train_s_median": round(med, 1),
                           "train_s_range": [round(float(g.train_s.min()), 1), round(float(g.train_s.max()), 1)],
                           "cells": int(len(g)), "threads": sorted({int(t) for t in g.get("threads", pd.Series(dtype=int)).dropna()}),
                           "machines": sorted({str(m) for m in g.get("machine", pd.Series(dtype=str)).dropna()})[:4],
                           "sources": sorted(set(g.src))[:3]}
    return out


# ---------------------------------------------------------------- CLI

def show(name=None):
    db = evalsuite.load_db()
    cls = runtime_classes()
    for n, L in lists(db).items():
        if name and n != name:
            continue
        print(f"{n}: {L.get('doc', '')}")
        for v, spec in sorted(L["versions"].items(), key=lambda kv: int(kv[0])):
            tot = sum(len(x) for x in spec["parts"].values())
            print(f"  @{v} ({spec.get('date', '?')}, {tot} datasets): {spec.get('note', '')}")
            for s, names in spec["parts"].items():
                print(f"     {s}: " + ", ".join(f"{d}{'*' if cls.get(f'{s}/{d}') == 'large' else ''}" for d in names))
    print("  (* = large: median single-machine SPO train time per fold >= %g s, dataset_runtime.json)" % LARGE_S)


DOC = ("Named, versioned dataset lists, keyed by eval suite (eval_suites.json). Pin <name>@<version> in floats and runs. "
       "Versions are appended by dataset_lists.py build --write, never edited: a new version leaves pinned floats unchanged.")


def save_lists(raw):
    with open(LISTS_PATH + ".part", "w") as f:
        json.dump(raw, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(LISTS_PATH + ".part", LISTS_PATH)


def build(name, write=False, note=""):
    if name not in BUILDERS:
        _stop(f"no builder for {name!r} (known: {', '.join(BUILDERS)})")
    parts = BUILDERS[name]()
    db = evalsuite.load_db()
    L = lists(db).get(name)
    cur = L["versions"][latest(name, db)]["parts"] if L else {}
    same = {s: sorted(v) for s, v in cur.items()} == {s: sorted(v) for s, v in parts.items()}
    for s in sorted(set(cur) | set(parts)):
        a, b = set(cur.get(s, [])), set(parts.get(s, []))
        if a != b:
            print(f"  {s}: +{sorted(b - a)} -{sorted(a - b)}")
    print(f"{name}: {'same as' if same else 'differs from'} the latest version" + (f" @{latest(name, db)}" if L else " (none)"))
    if write and not same:
        import datetime
        raw = load_lists() or {"_doc": DOC}
        entry = raw.setdefault(name, {"doc": "", "builder": f"dataset_lists.py build {name}",
                                                                      "versions": {}})
        v = str(max([int(k) for k in entry["versions"]] + [0]) + 1)
        entry["versions"][v] = {"date": datetime.date.today().isoformat(), "note": note, "parts": parts}
        save_lists(raw)
        print(f"wrote {name}@{v}")


def selftest():
    fails = []
    spec = {"name": "s", "datasets": {"a": [0, 1], "b": [0]}, "files": {"train": "x", "test": "y"}}
    db = {"suites": {}, "dataset_lists": {"L": {"versions": {"1": {"parts": {"s": ["a", "b"]}}}}}}
    real = evalsuite.load_suite
    evalsuite.load_suite = lambda s, db=None: dict(spec, name=s)
    try:
        def probs(rows):
            return coverage(rows, "L@1", db)
        full = [{"dataset": "a", "fold": 0, "eval_suite": "s"}, {"dataset": "a", "fold": 1, "eval_suite": "s"},
                {"dataset": "b (CC18)", "fold": 0, "eval_suite": "s"}]
        cases = [("exact cover", probs(full), []),
                 ("missing dataset", len(probs(full[:2])), 1),
                 ("missing fold", len(probs(full[1:])), 1),
                 ("unlisted dataset", len(probs(full + [{"dataset": "c", "fold": 0, "eval_suite": "s"}])), 1),
                 ("other suite same name", len(probs(full + [{"dataset": "a", "fold": 0, "eval_suite": "t"}])), 1),
                 ("unstamped", len(probs(full + [{"dataset": "a", "fold": 0}])), 1)]
        for name, got, want in cases:
            if got != want:
                fails.append(f"{name}: {got} != {want}")
        for pin in ("L", "L@", "L@x", "M@1", "L@2"):
            try:
                coverage(full, pin, db)
                fails.append(f"pin {pin!r} accepted")
            except ValueError:
                pass
        Cell = collections.namedtuple("Cell", "table key")
        cells = [Cell("t", ("a", 0)), Cell("t", ("ab", 0)), Cell("t", ("b", 0))]
        got = [c.key[0] for c in filter_cells(cells, "L@1", lambda t: "s", db=db)]
        if got != ["a", "b"]:
            fails.append(f"filter exact names: {got}")
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                filter_cells(cells[:2], "L@1", lambda t: "s", db=db)
                fails.append("filter accepted a listed dataset with no cell")
            except SystemExit as e:
                if e.code != 2:
                    fails.append(f"filter exit {e.code}")
    finally:
        evalsuite.load_suite = real
    for f in fails:
        print("FAIL", f)
    print(f"dataset_lists selftest: {'OK' if not fails else f'{len(fails)} FAIL'}")
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show")
    s.add_argument("name", nargs="?")
    b = sub.add_parser("build")
    b.add_argument("name")
    b.add_argument("--write", action="store_true")
    b.add_argument("--note", default="")
    c = sub.add_parser("check")
    c.add_argument("pin")
    c.add_argument("csvs", nargs="+")
    r = sub.add_parser("runtime")
    r.add_argument("--write", action="store_true")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        show(a.name)
    elif a.cmd == "build":
        build(a.name, a.write, a.note)
    elif a.cmd == "check":
        import csv
        rows = []
        for p in a.csvs:
            with open(p, newline="") as f:
                rows += [x for x in csv.DictReader(f) if x.get("rc", "0") in ("0", "")]
        check(rows, a.pin, ", ".join(os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p) for p in a.csvs))
    elif a.cmd == "runtime":
        rt = build_runtime()
        big = {k: v for k, v in rt.items() if v["class"] == "large"}
        print(f"{len(rt)} datasets, {len(big)} large (>= {LARGE_S:g} s): " + ", ".join(f"{k} {v['single_spo_train_s_median']}" for k, v in big.items()))
        if a.write:
            doc = (f"Scheduling hint only, never read by a generator. class = large when the median single-machine SPO "
                   f"train time per fold is >= {LARGE_S:g} s ({', '.join(RUNTIME_PROFILES)} cells, rc = 0, shared boxes: "
                   "ballpark). Built by dataset_lists.py runtime --write.")
            with open(RUNTIME_PATH, "w") as f:
                json.dump({"_doc": doc, "large_s": LARGE_S, "datasets": rt}, f, indent=1)
                f.write("\n")
            print(f"wrote {RUNTIME_PATH}")
    elif a.cmd == "selftest":
        return selftest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
