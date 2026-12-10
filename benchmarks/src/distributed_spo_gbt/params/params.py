#!/usr/bin/env python3
"""KDD28 run-parameter profiles (kdd28_params.json): loader, shell export, CSV stamps and the generator drift check.

  eval "$(python3 params.py export <profile> [PREFIX])"   # PREFIX default P_: P_TREES=300 P_MAX_DEPTH=6 ...
  python3 params.py get <profile> <field>                  # one value (lists space-joined, null = empty)
  python3 params.py stamp-header [<csv header>]            # stamp columns to append (eff_<name> where the header has <name>)
  python3 params.py stamp <profile> <log>                  # their values, from the log's effective-params line
  python3 params.py require-stamped <csv>                  # exit 2 if <csv> exists without the stamp columns
  python3 params.py show [profile]                         # profile table (values, floats)
  python3 params.py selftest                               # exit 1 unless the matcher / checks behave (stdlib only)
  python3 params.py check-eval <csv> [--suite <name>]       # WARN eval-suite: lines where rows differ from an eval suite
  python3 params.py backfill-eval <csv> [--suite <name>]    # append eval columns from the suite manifest (pre-11-04 CSVs)
  python3 params.py check-prep <folds_root> [ds ...] [--source_root DIR]  # imputed fold cells = float32(train-fold mean)
  python3 params.py check-effective <profile> <log> [F=.. W=..] [<stamp col>=<value> ...]
                                                           # exit 2 + field=got (profile: expected) on drift; col=value
                                                           # = the script's own knob (e.g. trees=$TREES) replaces the profile
Run scripts source drift.sh (shell) or call preflight()/check_cell() (Python): exit 2 at the first drifted cell,
ALLOW_DRIFT=1 warns and stamps the row's profile as <profile>!drift, which check_rows refuses.
Profiles are named <profile> or <profile>.<arm>; an arm overrides its parent's fields. Python 3 stdlib only.
Eval suites (datasets, folds, file hashes, metric code; eval_suites.json, evalsuite.py): generators declare one with
--eval_suite (add_profile_arg), check_rows exits 2 on identity mismatches and setup_line names it. A generator is
main tier (exact suite rows only) unless eval_suites.json _generators declares {"tier": "appendix", "transforms": [...]}:
then it also reads rows on those registered transforms of the suite's folds and may cover a dataset subset.
"""
import json
import math
import collections
import os
import re
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalsuite  # noqa: E402
DB_PATH = os.path.join(HERE, "kdd28_params.json")
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
# KDD28 results tree (benchmarks/results/kdd28/README.md): measurements in runs/, one dir per paper float in floats/
RESULTS = os.path.join(REPO, "benchmarks/results/kdd28")


def results_path(*parts):
    return os.path.join(RESULTS, *parts)


def float_inputs(path):
    """Repo-relative paths listed in a float's inputs.txt (blank lines and # comments skipped), as absolute paths."""
    with open(path) as f:
        rel = [ln.split("#", 1)[0].strip() for ln in f]
    return [os.path.join(REPO, r) for r in rel if r]
STAMP = ["profile", "trees", "max_depth", "min_examples", "split_type", "spo_exponent", "spo_max_projections",
         "spo_density", "split_budget", "local_projection_count", "seed", "validation_set_ratio", "early_stopping",
         "num_candidate_attributes", "oblique_also_axis_aligned"]
# Header of CSVs started before 2026-11-04 (no oblique_also_axis_aligned): only the EC2 driver resumes them
STAMP_V1 = STAMP[:-1]
# stamp column -> key of the "effective-params:" line printed by train_oblique_forest / train_distributed_gbt
LOG_KEY = {"trees": "num_trees", "max_depth": "max_depth", "min_examples": "min_examples", "split_type": "split",
           "spo_exponent": "spo_exponent", "spo_max_projections": "spo_max", "spo_density": "spo_density",
           "split_budget": "split_budget", "local_projection_count": "local_projection_count", "seed": "seed",
           "validation_set_ratio": "validation_set_ratio", "early_stopping": "early_stopping",
           "num_candidate_attributes": "num_candidate_attributes", "oblique_also_axis_aligned": "oblique_also_axis_aligned"}
# Recorded, checked only when the profile defines them (train_distributed_gbt has no early stopping, and
# prints no oblique_also_axis_aligned: only single-machine profiles define include_axis_aligned)
RECORD_ONLY = {"validation_set_ratio", "early_stopping", "num_candidate_attributes", "oblique_also_axis_aligned"}
# Checked against the effective-params line when the profile defines them, never CSV stamp columns
# (profile field -> log key). column_shipping: cross-network arm, branch cross-worker-col-comms (2026-11-04).
CHECK_ONLY = {"column_shipping": "column_shipping"}
# Distributed-only fields (train_distributed_gbt prints them since 2026-11-04): profile field -> (log key, value
# when the profile leaves the field undefined, None = skip). A log without the key fails: rebuild the binary.
DIST_CHECK = {"column_replication": ("column_replication", 0), "column_shipping": ("column_shipping", False),
              "max_unique_discretized": ("max_unique_discretized", None), "force_numerical": ("force_numerical", None),
              "workers": ("num_workers", None), "column_placement": ("column_placement", "-")}
# Single-machine virtual workers (2026-12-10): profile field -> log key. Printed only when on, so absent = 0.
SINGLE_CHECK = {"virtual_workers": "virtual_workers", "virtual_column_replication": "virtual_column_replication"}
# column_placement: sha256 of --column_placement_file ("-" = none). A colrep_<strategy> profile names its strategy,
# the run script passes the cell's file sha as expect={"column_placement": sha} (CSV column placement_sha).
SHA256_RE = re.compile(r"[0-9a-f]{64}")
# Every binary, every profile: SPO weights are BINARY (CLAUDE.md, 2026-10-12), "-" for AA.
SPO_WEIGHTS_OK = ("BINARY", "-")
# stamp column -> profile field (seed is checked against the profile's seed list)
FIELD = {c: c for c in STAMP[1:]} | {"seed": "seeds", "oblique_also_axis_aligned": "include_axis_aligned"}
SPLIT_FLAG = {"EXACT": "Exact", "DYNAMIC_RANDOM_HISTOGRAM": "Dynamic Random Histogram", "HISTOGRAM_RANDOM": "Random",
              "HISTOGRAM_EQUAL_WIDTH": "Equal Width", "DYNAMIC_EQUAL_WIDTH_HISTOGRAM": "Dynamic Equal Width Histogram"}
INT_MAX = 2147483647


def stamp_columns(existing=(), stamp=None):
    """Stamp column names to append to a CSV whose header is `existing`: clashes get an eff_ prefix."""
    return [f"eff_{c}" if c in existing else c for c in (stamp or STAMP)]


def stamp_width(head):
    """Number of stamp columns a CSV header ends with (before any eval-suite columns): len(STAMP), len(STAMP_V1), 0."""
    if head[-len(evalsuite.COLUMNS):] == evalsuite.COLUMNS:
        head = head[:-len(evalsuite.COLUMNS)]
    for st in (STAMP, STAMP_V1):
        if head[-len(st):] == stamp_columns(head[:-len(st)], st):
            return len(st)
    return 0


def stamped_header(head, allow_v1=False):
    """True when a CSV header ends with the stamp columns, optionally followed by the eval-suite columns."""
    return stamp_width(head) in ((len(STAMP), len(STAMP_V1)) if allow_v1 else (len(STAMP),))


def load_db():
    with open(DB_PATH) as f:
        return json.load(f)


def _split(name):
    top, _, arm = name.partition(".")
    return top, arm


def resolve(name, db=None):
    """Current name of a renamed sub-profile: a profile's "_aliases" {old arm: new arm}. Others unchanged."""
    db = db or load_db()
    top, arm = _split(name)
    new = db["profiles"].get(top, {}).get("_aliases", {}).get(arm) if arm else None
    return f"{top}.{new}" if new else name


def load_profile(name, db=None):
    """Values of a profile or sub-profile (no _ keys), plus "profile": its current name (aliases resolved)."""
    db = db or load_db()
    name = resolve(name, db)
    top, arm = _split(name)
    if top not in db["profiles"]:
        raise KeyError(f"unknown profile {top!r}; known: {', '.join(db['profiles'])}")
    p = db["profiles"][top]
    if arm and arm not in p.get("arms", {}):
        raise KeyError(f"unknown arm {arm!r} of profile {top!r}; known: {', '.join(p.get('arms', {}))}")
    out = {k: v for k, v in p.items() if not k.startswith("_") and k != "arms"}
    if arm:
        out.update({k: v for k, v in p["arms"][arm].items() if not k.startswith("_")})
    out["profile"] = name
    return out


def profile_meta(name, db=None):
    """_floats, _source (arm sources merged over the parent's), _note of a profile."""
    db = db or load_db()
    top, arm = _split(resolve(name, db))
    p = db["profiles"][top]
    meta = {"_floats": p.get("_floats", []), "_source": dict(p.get("_source", {})), "_note": p.get("_note", "")}
    if arm:
        a = p["arms"][arm]
        meta["_floats"] = a.get("_floats", meta["_floats"])
        meta["_source"].update(a.get("_source", {}))
        meta["_note"] = a.get("_note", meta["_note"])
        meta["_label"] = a.get("_label", "")
    return meta


def generator_profile(script):
    """Default profile of a generator (kdd28_params.json "_generators")."""
    return load_db()["_generators"][os.path.basename(script)]


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return " ".join(_fmt(x) for x in v)
    return str(v)


def export_lines(name, prefix="P_"):
    p = load_profile(name)
    if p.get("split_type") in SPLIT_FLAG:
        p["split_flag"] = SPLIT_FLAG[p["split_type"]]
    return "export " + " ".join(f"{prefix}{k.upper()}={shlex.quote(_fmt(v))}" for k, v in p.items())


def parse_effective(log_path):
    """key -> value of the last "effective-params:" line of a log ({} if none)."""
    line = None
    try:
        with open(log_path, errors="replace") as f:
            for ln in f:
                if "effective-params:" in ln:
                    line = ln
    except OSError:
        return {}
    if line is None:
        return {}
    return dict(re.findall(r"(\w+)=(\S+)", line.split("effective-params:", 1)[1]))


def stamp_values(name, log_path):
    """Stamp column values: the profile name, then what the binary reported (empty when it printed nothing)."""
    eff = parse_effective(log_path)
    return [name] + [eff.get(LOG_KEY[c], "") for c in STAMP[1:]]


def stamp_from_effective(name, eff):
    """Stamp dict from an already-parsed effective-params mapping (stamp column -> value)."""
    return {"profile": name} | {c: eff.get(LOG_KEY[c], "") for c in STAMP[1:]}


# ---------------------------------------------------------------- drift check (generators)

def _norm(v):
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v).strip()


def _match(expected, got, ctx):
    """True / False, or None when the expectation cannot be evaluated for this row."""
    if isinstance(expected, list):
        res = [_match(e, got, ctx) for e in expected]
        return True if True in res else (None if None in res else False)
    if expected is None:
        return got in ("", "-")
    if got in ("", "-"):
        return False
    if isinstance(expected, bool):
        return got.lower() in (("true", "1") if expected else ("false", "0"))
    if isinstance(expected, (int, float)):
        try:
            g = float(got)
        except ValueError:
            return False
        if isinstance(expected, int):  # seed, trees, depth, counts: exact (rel_tol let 123457 pass for 123456)
            return g == expected
        return math.isclose(g, float(expected), rel_tol=1e-5, abs_tol=1e-9)
    if isinstance(expected, str) and "F" in expected and ("log" in expected or "//" in expected):
        if "F" not in ctx or "W" not in ctx:
            return None
        want = eval(expected, {"__builtins__": {}}, {"log": math.log, "max": max, **ctx})  # noqa: S307 (repo data)
        return _match(want, got, ctx)
    return got == str(expected)


def check_rows(rows, profile, allowed, label, arm_of=None, ctx_of=None, columns=None, row_columns=False):
    """Checks every stamp column present in `rows` (list of dicts) against the profile.

    allowed: arm names of `profile` a row may belong to ("" = the profile itself). A row with a "profile" value must
    name one of them; else arm_of(row) picks the arm; else the row must match at least one allowed arm.
    Prints "WARN <label>: unchecked: <fields>" for stamp columns absent from the CSV; exits 2 on any mismatch.
    row_columns: check each row only on the stamp columns it carries (eval.json rows of mixed vintages)."""
    db = load_db()
    names = [resolve(f"{profile}.{a}", db) if a else profile for a in allowed]
    try:
        exp = {n: load_profile(n, db) for n in names}
    except KeyError as e:
        print(f"ERROR {label}: --profile {profile} does not fit this input: {e.args[0]} "
              f"(needs arms {', '.join(a or '<base>' for a in allowed)})", file=sys.stderr)
        sys.exit(2)
    cols = list(columns if columns is not None else (rows[0].keys() if rows else []))
    _eval_rows(rows, label, exp)
    src = {c: (f"eff_{c}" if f"eff_{c}" in cols else c) for c in STAMP}  # eff_<c> = the stamp where <c> was taken
    present = [c for c in STAMP if src[c] in cols]
    absent = [c for c in STAMP if src[c] not in cols]
    if absent:
        print(f"WARN {label}: unchecked: {', '.join(absent)}", file=sys.stderr)
    if not rows:
        print(f"WARN {label}: no rows to check", file=sys.stderr)
        return
    bad, unchecked, empty = [], set(), collections.Counter()
    reuse = {k: f"{profile}.{v}" for k, v in db["profiles"].get(_split(profile)[0], {}).get("_reuses", {}).items()}
    for i, r in enumerate(rows):
        ctx = ctx_of(r) if ctx_of else {}
        named = _norm(r.get(src["profile"])) if "profile" in present and src["profile"] in r else ""
        if named:
            named = resolve(reuse.get(named, named), db)  # _reuses: rows of another profile it adopts. Old names resolve
            cands = [named] if named in exp else []
            if not cands:
                bad.append((i, r, f"profile {named!r} not in {names}"))
                continue
        elif arm_of is not None:
            a = arm_of(r)
            n = resolve(f"{profile}.{a}", db) if a else profile
            cands = [n] if n in exp else []
            if not cands:
                bad.append((i, r, f"arm {a!r} not in {names}"))
                continue
        else:
            cands = names
        errs_by = {}
        for n in cands:
            errs = []
            for c in present:
                if row_columns and src[c] not in r:
                    continue
                if c == "profile" or (c in RECORD_ONLY and FIELD[c] not in exp[n]):
                    continue
                m = _match(exp[n].get(FIELD[c]), _norm(r.get(src[c])), ctx)
                if m is None:
                    unchecked.add(c)
                elif not m and c in RECORD_ONLY and not _norm(r.get(src[c])):  # older CSV vintage in a union: not recorded
                    empty[c] += 1
                elif not m:
                    errs.append(f"{src[c]}={_norm(r.get(src[c])) or '<empty>'} (profile {n}: {_fmt(exp[n].get(FIELD[c])) or 'null'})")
            errs_by[n] = errs
            if not errs:
                break
        else:
            n = min(errs_by, key=lambda k: len(errs_by[k]))
            bad.append((i, r, "; ".join(errs_by[n])))
    if unchecked:
        print(f"WARN {label}: unchecked (formula without F/W in the row): {', '.join(sorted(unchecked))}", file=sys.stderr)
    if empty:
        print(f"WARN {label}: unchecked (empty, not recorded): " + ", ".join(f"{c} ({n} checks)" for c, n in empty.items()),
              file=sys.stderr)
    if bad:
        print(f"ERROR {label}: {len(bad)} of {len(rows)} rows drift from profile {profile} ({', '.join(names)}):",
              file=sys.stderr)
        keys = [k for k in ("dataset", "fold", "arm", "workers", "seed", "replication") if k in cols]
        for i, r, why in bad[:50]:
            print(f"  row {i + 2}: " + " ".join(f"{k}={_norm(r.get(k))}" for k in keys) + f": {why}", file=sys.stderr)
        if len(bad) > 50:
            print(f"  ... {len(bad) - 50} more", file=sys.stderr)
        sys.exit(2)
    if present:
        print(f"OK {label}: {len(rows)} rows match profile {profile} on {', '.join(present)}", file=sys.stderr)


# ---------------------------------------------------------------- eval suite of a generator (warnings only)

# subset: datasets a row-subset float covers. tier/transforms: the generator's eval_suites.json _generators declaration
_EVAL = {"suite": None, "who": "", "seen": {}, "subset": None, "tier": "main", "transforms": ()}


def _declare_eval(name, script):
    """argparse type of --eval_suite: records the generator's suite and notes once when it is not the reference."""
    if not name or name == "none":
        return None
    import argparse
    try:
        spec = evalsuite.load_suite(name)
    except KeyError as e:
        raise argparse.ArgumentTypeError(e.args[0])
    decl = evalsuite.generator_decl(script)
    if decl["tier"] not in ("main", "appendix"):
        raise argparse.ArgumentTypeError(f"{os.path.basename(script)}: unknown tier {decl['tier']!r} in eval_suites.json")
    if decl["tier"] == "main" and (decl["transforms"] or spec.get("tier", "main") != "main"):
        raise argparse.ArgumentTypeError(
            f"{os.path.basename(script)} is a main-tier generator: it cannot declare transforms {list(decl['transforms'])} "
            f"or the {spec.get('tier', 'main')}-tier suite {name}. Declare it \"tier\": \"appendix\" in eval_suites.json "
            "_generators, or change the suite itself and rerun the main body")
    if decl["transforms"]:
        import transforms
        unknown = [t for t in decl["transforms"] if t not in transforms.REGISTRY]
        if unknown:
            raise argparse.ArgumentTypeError(f"{os.path.basename(script)}: transforms {unknown} are not in transforms.py")
    if _EVAL["suite"] != name:  # parse_intermixed_args converts the default twice
        _EVAL.update(suite=name, who=os.path.basename(script), tier=decl["tier"], transforms=decl["transforms"])
        evalsuite.reference_note(name, _EVAL["who"])
    return name


def _eval_rows(rows, label, exp=None):
    """Eval-suite warnings for rows a generator checks (only when it declared a suite), for profile arms with a
    validation split or early stopping the suite has not, and when the inputs of this run mix eval_suite values."""
    if not _EVAL["suite"]:
        return
    spec = evalsuite.load_suite(_EVAL["suite"])
    subset = _EVAL["subset"]
    if subset is None and _EVAL["tier"] == "appendix":  # an appendix float may cover a dataset subset (all folds of each)
        al = spec.get("aliases", {})  # union suites: a row's name within its member suite
        subset = {al.get((evalsuite.split_stamp(evalsuite._v(r, "eval_suite"))[0], evalsuite._v(r, "dataset")),
                         evalsuite._v(r, "dataset")) for r in rows}
    if subset is not None:  # coverage checked over the float's own rows only (2026-11-21)
        spec = dict(spec, datasets={d: f for d, f in spec["datasets"].items() if d in subset})
    for n, p in (exp or {}).items():
        vr, es = p.get("validation_set_ratio"), p.get("early_stopping")
        if spec.get("validation") == "none" and vr not in (None, 0):
            evalsuite.warn(f"{label}: profile {n} has validation_set_ratio={_fmt(vr)} (suite: none)")
        if spec.get("early_stopping") == "none" and es is not None and str(es).upper() != "NONE":
            evalsuite.warn(f"{label}: profile {n} has early_stopping={es} (suite: none)")
    evalsuite.check_rows(rows, spec, label, max_lines=10, strict=True, transforms=_EVAL["transforms"])
    seen = _EVAL["seen"]
    before = len(seen)
    for r in rows:
        k = evalsuite.split_stamp(evalsuite._v(r, "eval_suite"))[0] or "unstamped"  # declared transforms are one suite
        seen[k] = seen.get(k, 0) + 1
    if len(seen) > 1 and len(seen) > before and before:
        evalsuite.warn(f"{_EVAL['who']}: table mixes eval suites across inputs: "
                       + ", ".join(f"{k} ({n} rows)" for k, n in seen.items()))


def check_frame(df, profile, allowed, label, arm_of=None, ctx_of=None):
    """check_rows for a pandas DataFrame."""
    check_rows(df.to_dict("records"), profile, allowed, label, arm_of, ctx_of, columns=list(df.columns))


def add_dataset_list_arg(ap, help_extra=""):
    ap.add_argument("--dataset_list", default="", help="<name>@<version> of dataset_lists.json the rows must cover "
                    "exactly (exit 2 on a missing or extra dataset or fold)" + help_extra)


def check_dataset_list(df, pin, label):
    """Exit 2 unless the rows cover the pinned dataset list exactly (dataset_lists.py). No pin: no check."""
    if pin:
        import dataset_lists
        dataset_lists.check(df, pin, label)


def eval_stamp(e):
    """Stamp-like row of a Vertex cell's eval.json: effective_params (train.py since 2026-11-03), else trees + kwargs."""
    if e.get("effective_params"):
        row = {k: v for k, v in e["effective_params"].items() if k in STAMP}
    else:
        kw, spo = e.get("learner_kwargs", {}), e.get("split_axis") == "SPARSE_OBLIQUE"
        row = {"trees": e.get("num_trees"),
               "spo_exponent": kw.get("sparse_oblique_num_projections_exponent") if spo else "-",
               "spo_density": kw.get("sparse_oblique_projection_density_factor") if spo else "-"}
    return row | {"arm": e.get("arm"), "cols": e.get("cols"), "workers": e.get("workers")}


def check_evals(evals, profile, label, arms=("spo", "aa")):
    """check_rows over eval.json dicts (arm from the cell, F = cols, W = workers in the exponent formula)."""
    rows = [eval_stamp(e) for e in evals]
    cols = sorted({k for r in rows for k in r} - {"arm", "cols", "workers"})
    legacy = sum(1 for e in evals if not e.get("effective_params"))
    if legacy:
        print(f"WARN {label}: unchecked: {legacy} of {len(evals)} rows have no effective_params (eval.json before "
              "2026-11-03), checked on trees, spo_exponent, spo_density only", file=sys.stderr)
    check_rows(rows, profile, list(arms), label, arm_of=lambda r: r["arm"],
               ctx_of=lambda r: {"F": r["cols"], "W": r["workers"]}, columns=cols, row_columns=True)


def check_csv(path, profile, allowed, label=None, arm_of=None, ctx_of=None):
    import csv
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        check_rows(rows, profile, allowed, label or os.path.basename(path), arm_of, ctx_of, columns=rd.fieldnames or [])


# ---------------------------------------------------------------- drift check (run scripts)

DRIFT = "!drift"


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


_OLD_BIN_WARNED = False


def effective_mismatches(profile, eff, ctx=None, expect=None):
    """'field=got (profile: expected)' per stamp field of `eff` (parsed effective-params) that drifts from `profile`.
    expect: stamp column or DIST_CHECK field -> value the caller chose (replaces the profile's, e.g. the cell's W and r).
    Undefined fields and formulas without F/W in ctx are skipped."""
    if not eff:
        return ["effective-params=<missing> (profile: the binary must print it)"]
    expect = expect or {}
    exp = load_profile(profile) | {FIELD.get(c, c): v for c, v in expect.items()}
    out = []
    new_bin = "spo_weights" in eff  # binaries built after 2026-11-04 print the fields below
    if not new_bin:
        if not _OLD_BIN_WARNED:
            globals()["_OLD_BIN_WARNED"] = True  # once per process, not per cell
            print("WARN effective-params: binary predates spo_weights/max_unique_discretized/force_numerical/num_workers, "
                  "those fields unchecked: rebuild it", file=sys.stderr)
    elif eff["spo_weights"] not in SPO_WEIGHTS_OK:
        out.append(f"spo_weights={eff['spo_weights']} (profile: BINARY)")
    if "split_budget" in eff:  # train_distributed_gbt
        for field, (key, default) in DIST_CHECK.items():
            want = exp.get(field, default)
            if field not in exp and default is None:
                continue
            got = _norm(eff.get(key))
            if field == "column_placement":
                out += _placement_mismatch(want, got if key in eff else None)
                continue
            if key not in eff:
                if new_bin or field in CHECK_ONLY or field == "column_replication":
                    out.append(f"{field}=<missing> (profile: {_fmt(want) or 'null'}, the binary must print it)")
            elif got == "-" and field in ("column_replication", "column_shipping"):
                continue  # AA arm: no in-worker oblique settings
            elif _match(want, got, ctx or {}) is False:
                out.append(f"{field}={got or '<empty>'} (profile: {_fmt(want) or 'null'})")
    else:  # train_oblique_forest: virtual workers off unless the profile (or the cell) sets them
        for field, key in SINGLE_CHECK.items():
            want, got = exp.get(field, 0), _norm(eff.get(key, "0"))
            if _match(want, got, ctx or {}) is False:
                out.append(f"{field}={got} (profile: {_fmt(want)})")
    for c in STAMP[1:]:
        if FIELD[c] not in exp:
            continue
        got = _norm(eff.get(LOG_KEY[c]))
        if _match(exp[FIELD[c]], got, ctx or {}) is False:
            out.append(f"{c}={got or '<empty>'} (profile: {_fmt(exp[FIELD[c]]) or 'null'})")
    for field, key in CHECK_ONLY.items():
        if "split_budget" in eff and field in DIST_CHECK:
            continue
        if field in exp and _match(exp[field], _norm(eff.get(key)), ctx or {}) is False:
            out.append(f"{field}={_norm(eff.get(key)) or '<empty>'} (profile: {_fmt(exp[field]) or 'null'})")
    return out


def _placement_mismatch(want, got):
    """want: "-" (no placement file), a strategy name (profile only) or the cell's sha256. got None = not printed."""
    if got is None:
        return [] if want == "-" else [f"column_placement=<missing> (profile: {want}, the binary must print it)"]
    if want == "-":
        return [] if got == "-" else [f"column_placement={got} (profile: no placement file)"]
    if not SHA256_RE.fullmatch(str(want)):
        return [f"column_placement={got} (profile: strategy {want}, the run script must pass the cell's file sha256)"]
    return [] if got == want else [f"column_placement={got} (profile: {want})"]


def _drift_result(profile, mism, where):
    """'' on match; on drift exit 2, or with ALLOW_DRIFT=1 warn and return the !drift suffix."""
    if not mism:
        return ""
    for m in mism:
        print(f"DRIFT {where}: {m}", file=sys.stderr)
    if os.environ.get("ALLOW_DRIFT") == "1":
        print(f"WARN {where}: drift from profile {profile}, continuing (ALLOW_DRIFT=1), row stamped {profile}{DRIFT}",
              file=sys.stderr)
        return DRIFT
    print(f"STOP {where}: drift from profile {profile} (ALLOW_DRIFT=1 to continue)", file=sys.stderr)
    sys.exit(2)


def check_cell(profile, log_path, ctx=None, expect=None):
    """After a cell: '' or the !drift suffix (ALLOW_DRIFT=1); exits 2 on drift otherwise."""
    return _drift_result(profile, effective_mismatches(profile, parse_effective(log_path), ctx, expect), log_path)


def preflight(cmd, profile, log_path, ctx=None, expect=None):
    """Runs the first cell's argv with --print_params_only into log_path, then check_cell."""
    import subprocess
    with open(log_path, "w") as f:
        rc = subprocess.call(list(cmd) + ["--print_params_only"], stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        print(f"STOP pre-flight {log_path}: rc={rc}", file=sys.stderr)
        sys.exit(2)
    return check_cell(profile, log_path, ctx, expect)


def check_kwargs(profile, kwargs, keymap, ctx=None, where="kwargs"):
    """Container scripts: learner kwargs vs the profile. keymap = stamp column -> kwarg name. '' or !drift."""
    exp = load_profile(profile)
    mism = []
    for c, k in keymap.items():
        if FIELD[c] not in exp:
            continue
        got = _norm(kwargs.get(k))
        if _match(exp[FIELD[c]], got, ctx or {}) is False:
            mism.append(f"{c}={got or '<empty>'} (profile: {_fmt(exp[FIELD[c]]) or 'null'})")
    return _drift_result(profile, mism, where)


# ---------------------------------------------------------------- setup line (bodies)

def _folds(f):
    if isinstance(f, list):
        return f"{len(f)} CV folds"
    return f or ""


def _seeds(s):
    if s is None:
        return ""
    if len(s) == 1:
        return f"seed {s[0]}" + (" (YDF default)" if s[0] == 123456 else "")
    if s == list(range(s[0], s[0] + len(s))):
        return f"seeds {s[0]}-{s[-1]}"
    return "seeds " + "/".join(map(str, s))


def _num(x):
    return f"{x:g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def _proj(p):
    e, tot = p.get("spo_exponent"), p.get("spo_p_total")
    if e is None and tot is None:
        return "n/a (AA)"
    if tot is not None:
        return f"{tot} total" + (" (floor(F/W) per worker)" if p.get("budget") == "per_worker" else "")
    base = "F" if e == 1 else ("sqrt(F)" if e == 0.5 else f"F^{_num(e)}")
    m = p.get("spo_max_projections")
    if m is not None and m < INT_MAX:
        base = f"min({base},{m})"
    if p.get("workers") is None:
        return base
    if p.get("local_projection_count"):
        return f"{base.replace('F', 'F/W')} per worker (own columns)"
    return f"{base} total over W" if p.get("split_budget") else f"{base} per worker"


def _es_text(p):
    """Setup-line text for the early-stopping fields (proto enum names in the profile)."""
    es = p.get("early_stopping")
    if es is None:
        return ""
    if str(es).upper() == "NONE":
        return "no early stopping"
    ratio = p.get("validation_set_ratio")
    return f"early stopping ({es}" + (f", {ratio:.0%} validation)" if ratio else ")")


def _parts(p):
    """(key, text) parts of the setup line; empty texts are dropped."""
    es = p.get("early_stopping")
    parts = [("trees", f"{p['trees']} trees"), ("depth", f"depth {p['max_depth']}"), ("split", str(p["split_type"])),
             ("P", f"P={_proj(p)}"),
             ("density", f"density {_num(p['spo_density'])}" if p.get("spo_density") is not None else ""),
             ("aa", "+ axis-aligned splits" if p.get("include_axis_aligned") else ""),
             ("es", _es_text(p)),
             ("W", "W=" + "/".join(map(str, p["workers"])) if p.get("workers") else ""),
             ("folds", _folds(p.get("folds"))), ("seeds", _seeds(p.get("seeds")))]
    return dict(parts)


def setup_line(profile, arms=()):
    """'% setup: <trees> trees, depth <d>, <split>, P=<...>, <folds/seeds> (profile <name>)', then ' | arm: <diff>'.
    A base part that any listed arm overrides (folds, seeds, W) is left out of the base text: each arm states its own."""
    bp = _parts(load_profile(profile))
    aps = {a: _parts(load_profile(f"{profile}.{a}")) for a in arms if a}
    shared = {k: t for k, t in bp.items() if all(ap[k] == t for ap in aps.values())}
    line = f"% setup: {', '.join(t for t in shared.values() if t)} (profile {profile})"
    for a, ap in aps.items():
        diff = [ap[k] or ("single machine" if k == "W" else "") for k in ap if k not in shared]
        diff = [d for d in diff if d]
        line += f" | {a}: {', '.join(diff) if diff else 'same'}"
    if _EVAL["suite"]:
        line += f" | eval suite {_EVAL['suite']}"
    if _EVAL["tier"] == "appendix":
        line += " | appendix tier" + (f", fold transforms {', '.join(_EVAL['transforms'])}" if _EVAL["transforms"] else "")
    return line


def add_setup(text, line):
    """Inserts the setup comment after the body's leading % comment lines (at the top if there are none)."""
    lines = text.split("\n")
    i = 0
    while i < len(lines) and lines[i].startswith("%"):
        i += 1
    return "\n".join(lines[:i] + [line] + lines[i:])


def add_profile_arg(ap, script):
    ap.add_argument("--profile", default=generator_profile(script),
                    help="kdd28_params.json profile the input CSVs must match (default: %(default)s)")
    ap.add_argument("--eval_suite", default=evalsuite.generator_decl(script)["suite"],
                    type=lambda s: _declare_eval(s, script),
                    help="eval_suites.json suite the table declares, exits 2 on rows that differ (default: %(default)s)")


# ---------------------------------------------------------------- CLI

def _show(names):
    db = load_db()
    keys = ["trees", "max_depth", "min_examples", "split_type", "spo_exponent", "spo_max_projections", "spo_density",
            "split_budget", "local_projection_count", "workers", "folds", "seeds"]
    for n in names:
        p, m = load_profile(n, db), profile_meta(n, db)
        print(f"{n}: " + " ".join(f"{k}={_fmt(p.get(k)) or '-'}" for k in keys) + f" | floats: {', '.join(m['_floats']) or '-'}")


def selftest():
    """Matcher and check cases that once passed wrongly (verifier 2026-11-03). Exit 1 on any failure."""
    import contextlib
    import io
    cases = [("seed 123457 vs 123456", _match(123456, "123457", {}), False),
             ("max 2147480000 vs INT_MAX", _match(INT_MAX, "2147480000", {}), False),
             ("seed exact", _match(123456, "123456", {}), True), ("int as 300.0", _match(300, "300.0", {}), True),
             ("float tolerance", _match(1.5, "1.500001", {}), True), ("float off", _match(1.5, "1.6", {}), False),
             ("bool", _match(True, "true", {}), True), ("bool off", _match(False, "true", {}), False),
             ("seed list", _match([1, 2, 3], "2", {}), True), ("seed list off", _match([1, 2, 3], "20", {}), False)]

    def code(fn, *a, **k):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                fn(*a, **k)
            except SystemExit as e:
                return e.code, err.getvalue()
        return 0, err.getvalue()
    old, new = "kdd28_hao.colrep_distacc_spo", "kdd28_hao.colrep_w4_to_w32_r0_to_100pct"  # renamed arm, 2026-11-30
    cases.append(("alias: old name loads the renamed arm", load_profile(old) == load_profile(new), True))
    cases.append(("alias: old-name rows pass the renamed arm", code(check_rows, [{"profile": old}], "kdd28_hao",
                                                                    ["colrep_w4_to_w32_r0_to_100pct"], "a")[0], 0))
    rc, err = code(check_rows, [{"trees": "10"}], "table3", ["dist_split"], "t")
    cases.append(("missing arm exits 2 (no KeyError)", (rc, "dist_split" in err), (2, True)))
    new = {"arm": "spo", "cols": 1152, "workers": 16, "effective_params": {
        "trees": "10", "spo_exponent": "0.605695", "spo_density": "1.5", "spo_max_projections": "6000",
        "split_budget": "false", "local_projection_count": "false", "seed": "123456", "max_depth": "6",
        "min_examples": "5", "split_type": "EXACT"}}
    old = {"arm": "spo", "cols": 1152, "workers": 16, "num_trees": 10, "split_axis": "SPARSE_OBLIQUE",
           "learner_kwargs": {"sparse_oblique_num_projections_exponent": 0.605695,
                              "sparse_oblique_projection_density_factor": 1.5}}
    rc, err = code(check_evals, [new, old], "vertex_grid_pf", "e")
    cases.append(("legacy + new eval.json rows", (rc, "1 of 2 rows have no effective_params" in err), (0, True)))
    rc, _ = code(check_evals, [dict(new, workers=4)], "vertex_grid_pf", "e")
    cases.append(("eval.json exponent drift still caught", rc, 2))
    aaspo = {"oblique_also_axis_aligned": "false", "spo_exponent": "2", "spo_max": "6000", "spo_density": "2",
             "spo_weights": "BINARY"}
    cases.append(("AA+SPO profile vs SPO log drifts", any("oblique_also_axis_aligned" in m for m in
                  effective_mismatches("kdd28_ydf.cc18_aa_spo", aaspo)), True))
    cases.append(("SPO profile vs SPO log no flag drift", any("oblique_also_axis_aligned" in m for m in
                  effective_mismatches("kdd28_ydf.cc18_spo", aaspo)), False))
    rc, err = code(check_rows, [{"profile": "kdd28_ydf.cc18_aa_spo", "trees": "300"}], "kdd28_ydf", ["cc18_aa_spo"], "o")
    cases.append(("old CSV without the column warns, no exit", (rc, "oblique_also_axis_aligned" in err), (0, True)))
    rc, err = code(check_rows, [{"profile": "kdd28_ydf.distacc_single_spo", "oblique_also_axis_aligned": ""}], "kdd28_ydf",
                   ["distacc_single_spo"], "e")
    cases.append(("empty record-only stamp warns, no exit", (rc, "not recorded" in err), (0, True)))
    rc, _ = code(check_rows, [{"profile": "kdd28_ydf.distacc_single_spo", "oblique_also_axis_aligned": "true"}], "kdd28_ydf",
                 ["distacc_single_spo"], "e")
    cases.append(("wrong record-only stamp still exits", rc, 2))
    rc, _ = code(check_rows, [{"profile": "kdd28_ydf.cc18_aa_spo", "oblique_also_axis_aligned": "false"}],
                 "kdd28_ydf", ["cc18_aa_spo"], "o")
    cases.append(("CSV AA+SPO row stamped false exits 2", rc, 2))
    cases += _dist_selftest(code)
    cases += _eval_selftest(code)
    cases += _layout_selftest()
    bad = [(n, got, want) for n, got, want in cases if got != want]
    for n, got, want in cases:
        print(f"{'FAIL' if (n, got, want) in bad else 'PASS'} selftest {n}: {got}" + (f" (want {want})" if got != want else ""))
    sys.exit(1 if bad else 0)


def _dist_selftest(code):
    """2026-11-04 effective-params fields: each knob the bulletproofing audit slipped past now drifts."""
    good = {"num_trees": "300", "max_depth": "6", "min_examples": "5", "num_candidate_attributes": "-1", "split": "EXACT",
            "spo_exponent": "2", "spo_max": "6000", "spo_density": "2", "spo_min": "1", "seed": "1",
            "split_budget": "true", "local_projection_count": "false", "column_replication": "0",
            "column_shipping": "false", "spo_weights": "BINARY", "max_unique_discretized": "1",
            "force_numerical": "true", "num_workers": "4", "column_placement": "-"}
    cell = {"workers": 4, "column_replication": 0.0}

    def drifts(field, value, prof="kdd28_ydf.distacc_spo", expect=cell):
        m = effective_mismatches(prof, dict(good, **{field: value}) if field else good, expect=expect)
        return [x.split("=")[0] for x in m]
    def placement(value, expect):  # the hao strategy arm differs from `good` on SPO fields: placement field only
        return [x for x in drifts("column_placement", value, "kdd28_hao.colrep_column_correlation", expect)
                if x == "column_placement"]
    pcell = {"workers": 4, "column_replication": 0.3, "column_placement": "a" * 64}
    old = {k: v for k, v in good.items() if k not in ("spo_weights", "max_unique_discretized", "force_numerical",
                                                       "num_workers", "column_placement")}
    rc, err = code(lambda: print(effective_mismatches("kdd28_ydf.distacc_spo", old, expect=cell), file=sys.stderr))
    return [("dist: matching cell has no drift", drifts(None, None), []),
            ("dist: CONTINUOUS weights drift", drifts("spo_weights", "CONTINUOUS"), ["spo_weights"]),
            ("dist: discretization on drifts", drifts("max_unique_discretized", "16000"), ["max_unique_discretized"]),
            ("dist: force_numerical off drifts", drifts("force_numerical", "false"), ["force_numerical"]),
            ("dist: W=8 in the W=4 cell drifts", drifts("num_workers", "8"), ["workers"]),
            ("dist: r=0.5 in an r=0 cell drifts", drifts("column_replication", "0.5"), ["column_replication"]),
            ("dist: shipping in a no-ship arm drifts", drifts("column_shipping", "true"), ["column_shipping"]),
            ("dist: colrep cell r=0.3 matches", drifts("column_replication", "0.3", "kdd28_ydf.colrep_distacc_spo",
                                                       {"workers": 4, "column_replication": 0.3}), []),
            ("dist: placement file in a no-placement cell drifts", drifts("column_placement", "a" * 64), ["column_placement"]),
            ("dist: placement cell with its sha matches", placement("a" * 64, pcell), []),
            ("dist: placement cell with another sha drifts", placement("b" * 64, pcell), ["column_placement"]),
            ("dist: placement cell without its sha drifts",
             placement("a" * 64, {"workers": 4, "column_replication": 0.3}), ["column_placement"]),
            ("dist: placement cell without a file drifts", placement("-", pcell), ["column_placement"]),
            ("dist: old binary warns, no drift", (rc, "binary predates" in err, "[]" in err), (0, True, True)),
            ("dist: old binary again, no drift", effective_mismatches("kdd28_ydf.distacc_spo", old, expect=cell), []),
            ("single: CONTINUOUS weights drift",
             [x.split("=")[0] for x in effective_mismatches("kdd28_ydf.distacc_single_spo", {
                 "num_trees": "300", "max_depth": "6", "min_examples": "5", "split": "EXACT", "spo_exponent": "2",
                 "spo_max": "6000", "spo_density": "2", "seed": "1", "validation_set_ratio": "0",
                 "early_stopping": "NONE", "num_candidate_attributes": "-1", "oblique_also_axis_aligned": "false",
                 "spo_weights": "CONTINUOUS"})], ["spo_weights"]),
            ("setup: base text drops folds/seeds the arms override",
             "CC18" in setup_line("kdd28_ydf", ["distacc_single_spo", "distacc_spo"]).split(" | ")[0], False)]


def _layout_selftest():
    """check_layout.py on a synthetic tree: a good tree passes, each broken copy gives its error."""
    import shutil
    import tempfile
    import check_layout as cl
    fields = "".join(f"- **{f}:** x\n" for f in cl.FIELDS if f != "Labels")
    tex = "\\label{sec:a}\\label{tab:t}\\input{tables/t_body}\\label{sec:b}\\includegraphics{d}\\label{fig:d}\n"
    t = tempfile.mkdtemp()
    try:
        def build():
            shutil.rmtree(os.path.join(t, "k"), ignore_errors=True)
            for d in ("k/floats/accuracy/tab-t/derived", "k/floats/accuracy/tab-u/derived", "k/runs/r1", "k/outdated/old"):
                os.makedirs(os.path.join(t, d))
            open(os.path.join(t, "main.tex"), "w").write(tex.replace("\\label{fig:d}", "\\label{fig:d}\\label{tab:u}"))
            for fl in ("t", "u"):
                open(os.path.join(t, f"k/floats/accuracy/tab-{fl}/README.md"), "w").write(f"- **Labels:** `tab:{fl}`\n" + fields)
            open(os.path.join(t, "k/floats/accuracy/tab-t/derived/sub.csv"), "w").write("a\n")
            open(os.path.join(t, "k/floats/accuracy/tab-u/derived/sub.csv"), "w").write("a\n")
            open(os.path.join(t, "k/floats/accuracy/tab-t/select.py"), "w").write("\n")
            open(os.path.join(t, "k/runs/r1/results.csv"), "w").write("a\n")
            open(os.path.join(t, "k/runs/r1/README.md"), "w").write("run\n")
            open(os.path.join(t, "k/floats/accuracy/tab-t/inputs.txt"), "w").write(
                "main.tex\nk/runs/r1/results.csv\nk/floats/accuracy/tab-t/derived/sub.csv\n")
            open(os.path.join(t, "k/floats/accuracy/tab-u/inputs.txt"), "w").write("k/runs/r1/results.csv\n")
            open(os.path.join(t, "k/outdated/README.md"), "w").write("| `old/` | why |\n")

        def errs(mutate=None):
            build()
            if mutate:
                mutate()
            return cl.check(os.path.join(t, "main.tex"), os.path.join(t, "k"), None, t)[0]

        def has(mutate, text):
            return any(text in e for e in errs(mutate))
        w = lambda rel, txt: open(os.path.join(t, rel), "w").write(txt)  # noqa: E731
        u_in = "k/floats/accuracy/tab-u/inputs.txt"
        return [("layout: good tree passes", errs(), []),
                ("layout: data float without dir", has(lambda: shutil.rmtree(os.path.join(t, "k/floats/accuracy/tab-t")),
                                                       "data float tab:t: no results dir"), True),
                ("layout: dir label not in main.tex", has(lambda: w("main.tex", "\\label{fig:d}\n"), "not in"), True),
                ("layout: README field missing", has(lambda: w("k/floats/accuracy/tab-t/README.md", "- **Labels:** `tab:t`\n"),
                                                     "field **Status:** missing"), True),
                ("layout: inputs.txt entry absent", has(lambda: w("k/floats/accuracy/tab-t/inputs.txt", "nope.csv\n"),
                                                        "nope.csv does not exist"), True),
                ("layout: outdated entry unnamed", has(lambda: w("k/outdated/README.md", "\n"), "outdated/old/"), True),
                ("layout: input in another float's derived/", has(lambda: w(u_in, "k/floats/accuracy/tab-t/derived/sub.csv\n"),
                                                                  "is not in runs/"), True),
                ("layout: cross-float input marked", errs(lambda: w(u_in, "k/floats/accuracy/tab-t/derived/sub.csv  # cross-float\n")),
                 []),
                ("layout: data file outside derived/", has(lambda: w("k/floats/accuracy/tab-t/results.csv", "a\n"),
                                                           "data file in a float dir"), True),
                ("layout: run dir without README", has(lambda: os.remove(os.path.join(t, "k/runs/r1/README.md")),
                                                       "runs/r1: README.md missing"), True),
                ("layout: old top-level dir", has(lambda: os.makedirs(os.path.join(t, "k/cells")), "unknown top-level"), True)]
    finally:
        shutil.rmtree(t)


def _eval_selftest(code):
    """Eval-suite cases: every mismatch kind warns (never exits), a matching table stays silent."""
    import hashlib
    sha = {f"{d}/fold{k}_{s}.csv": hashlib.sha256(f"{d}{k}{s}".encode()).hexdigest()
           for d, ks in (("A", (0, 1)), ("B", (0,))) for k in ks for s in ("train", "test")}
    spec = {"name": "t_suite", "datasets": {"A": [0, 1], "B": [0]}, "sha": sha, "seeds": [1], "metric_impl": "ydf_eval_v1",
            "files": {"train": "{dataset}/fold{fold}_train.csv", "test": "{dataset}/fold{fold}_test.csv"},
            "validation": "none", "early_stopping": "none"}
    good = [{"dataset": d, "fold": str(k), "seed": "1", "validation_set_ratio": "0", "early_stopping": "NONE",
             "eval_suite": "t_suite", "metric_impl": "ydf_eval_v1",
             "data_sha": evalsuite.data_sha(sha[f"{d}/fold{k}_train.csv"], sha[f"{d}/fold{k}_test.csv"])}
            for d, k in (("A", 0), ("A", 1), ("B", 0))]

    def warns(rows):
        rc, err = code(evalsuite.check_rows, rows, spec, "t")
        return rc, [ln for ln in err.splitlines() if ln.startswith(evalsuite.PREFIX)]

    def has(rows, text):
        rc, w = warns(rows)
        return rc == 0 and any(text in ln for ln in w)
    other = dict(good[1], data_sha=evalsuite.data_sha("0" * 64, sha["A/fold1_test.csv"]))
    cases = [("eval: matching table is silent", warns(good), (0, [])),
             ("eval: changed dataset warns", has(good[:2] + [dict(good[2], dataset="C")], "not in suite t_suite"), True),
             ("eval: changed fold hash warns", has([good[0], other, good[2]], "fold 1 data_sha="), True),
             ("eval: other metric_impl warns", has(good[:2] + [dict(good[2], metric_impl="sklearn_auc_v1")],
                                                   "metric_impl=sklearn_auc_v1"), True),
             ("eval: mixed-suite table warns", has(good[:2] + [dict(good[2], eval_suite="kdd28_cc18_fold0")],
                                                   "mixes eval suites"), True),
             ("eval: early stopping warns", has(good[:2] + [dict(good[2], early_stopping="LOSS_INCREASE")],
                                                "early_stopping=LOSS_INCREASE"), True),
             ("eval: missing fold warns", has(good[:2], "suite datasets missing: B"), True),
             ("eval: unstamped rows warn, no exit", has([{k: v for k, v in r.items() if k not in evalsuite.COLUMNS}
                                                         for r in good], "unstamped eval"), True),
             ("eval: header with eval columns is stamped", stamped_header(["a"] + STAMP + evalsuite.COLUMNS), True),
             ("eval: header without eval columns is stamped", stamped_header(["a"] + STAMP), True),
             ("eval: header without stamps refused", stamped_header(["a", "b"] + evalsuite.COLUMNS), False),
             ("v1 header refused by default", stamped_header(["a"] + STAMP_V1 + evalsuite.COLUMNS), False),
             ("v1 header accepted with allow_v1", stamped_header(["a"] + STAMP_V1 + evalsuite.COLUMNS, True), True),
             ("v1 header width", stamp_width(["a"] + STAMP_V1), len(STAMP_V1)),
             ("eval: sha cache = hashlib", evalsuite.ShaCache().get_many([evalsuite.DB_PATH])[evalsuite.DB_PATH],
              evalsuite._sha_file(evalsuite.DB_PATH))]
    def stops(rows, **k):
        return code(evalsuite.check_rows, rows, spec, "t", strict=True, **k)[0]
    cases += [("strict: matching table passes", stops(good), 0),
              ("strict: dataset not in suite stops", stops(good + [dict(good[2], dataset="C")]), 2),
              ("strict: other fold hash stops", stops([good[0], other, good[2]]), 2),
              ("strict: legacy off-paper row stops", stops(good[:2] + [dict(good[2], eval_suite="off-paper:x")]), 2),
              ("strict: derived row stops a main-tier check", stops(good[:2] + [dict(good[2], eval_suite=f"{spec['name']}~mean_label")]), 2),
              ("strict: declared transform passes", stops(good[:2] + [dict(good[2], eval_suite=f"{spec['name']}~mean_label")],
                                                         transforms=("mean_label",)), 0),
              ("strict: undeclared transform stops", stops(good[:2] + [dict(good[2], eval_suite=f"{spec['name']}~mean_label")],
                                                          transforms=("drop_categoricals",)), 2),
              ("strict: derived row of another suite stops", stops(good[:2] + [dict(good[2], eval_suite="other~mean_label")],
                                                                  transforms=("mean_label",)), 2),
              ("strict: dataset subset stops", stops(good[:2]), 2),
              ("strict: subset passes without coverage", stops(good[:2], coverage=False), 0),
              ("strict: unstamped rows only warn", stops([{k: v for k, v in r.items() if k not in evalsuite.COLUMNS}
                                                          for r in good]), 0)]
    saved = dict(_EVAL)
    _EVAL.update(suite=spec, who="gen.py", seen={})
    rc1, _ = code(_eval_rows, good, "in1")
    rc2, err = code(_eval_rows, [{k: v for k, v in r.items() if k not in evalsuite.COLUMNS} for r in good], "in2")
    _EVAL.clear()
    _EVAL.update(saved)
    cases.append(("eval: generator mixing inputs warns", (rc1, rc2, "table mixes eval suites across inputs" in err),
                  (0, 0, True)))
    return cases


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    cmd = argv[1]
    if cmd == "export":
        print(export_lines(argv[2], argv[3] if len(argv) > 3 else "P_"))
    elif cmd == "get":
        print(_fmt(load_profile(argv[2]).get(argv[3])))
    elif cmd == "stamp-header":
        print(",".join(stamp_columns(argv[2].split(",") if len(argv) > 2 else ())))
    elif cmd == "stamp":
        print(",".join(stamp_values(argv[2], argv[3])))
    elif cmd == "require-stamped":
        if os.path.exists(argv[2]):
            with open(argv[2]) as f:
                head = f.readline().strip().split(",")
            v1 = "--allow-v1" in argv[3:]
            if not stamped_header(head, v1):
                sys.exit(print(f"ERROR {argv[2]}: recorded CSV without the stamp columns ({','.join(STAMP)}); "
                               "write new runs to a new results path", file=sys.stderr) or 2)
            if stamp_width(head) == len(STAMP_V1):
                print(f"WARN {argv[2]}: header predates the oblique_also_axis_aligned stamp, new rows omit it",
                      file=sys.stderr)
    elif cmd == "check-effective":
        kv = [a.split("=", 1) for a in argv[4:]]
        bad = [k for k, _ in kv if k not in ("F", "W") and k not in FIELD and k not in DIST_CHECK]
        if bad:
            sys.exit(f"check-effective: unknown key(s) {bad}; use F=, W=, a stamp column ({', '.join(FIELD)}) "
                     f"or a distributed field ({', '.join(DIST_CHECK)})")
        ctx = {k: float(v) for k, v in kv if k in ("F", "W")}
        expect = {k: _value(v) for k, v in kv if k in FIELD or k in DIST_CHECK}
        mism = effective_mismatches(argv[2], parse_effective(argv[3]), ctx, expect)
        for m in mism:
            print(m)
        sys.exit(2 if mism else 0)
    elif cmd == "check-eval":
        if len(argv) < 3:
            sys.exit("usage: params.py check-eval <csv> [--suite <name>]")
        db = evalsuite.load_db()
        suite = argv[argv.index("--suite") + 1] if "--suite" in argv else db["reference"]
        label = os.path.basename(os.path.dirname(os.path.abspath(argv[2]))) + "/" + os.path.basename(argv[2])
        evalsuite.reference_note(suite, label, db=db)
        evalsuite.check_csv(argv[2], suite, label)
    elif cmd == "check-prep":
        if len(argv) < 3:
            sys.exit("usage: params.py check-prep <folds_root> [dataset ...] [--source_root <dir> ...]")
        roots = [argv[i + 1] for i, a in enumerate(argv) if a == "--source_root"]
        pos = [a for i, a in enumerate(argv[2:], 2) if not a.startswith("--") and argv[i - 1] != "--source_root"]
        roots = roots or [os.path.join(REPO, f"benchmarks/data/{s}_binary_csv") for s in ("tabarena", "tabred")]
        import prep_check
        sys.exit(prep_check.main(pos[0], roots, pos[1:]))
    elif cmd == "backfill-eval":
        evalsuite.backfill_csv(argv[2], argv[argv.index("--suite") + 1] if "--suite" in argv else
                               evalsuite.load_db()["reference"])
    elif cmd == "selftest":
        selftest()
    elif cmd == "show":
        db = load_db()
        names = argv[2:] or [t + (f".{a}" if a else "") for t, p in db["profiles"].items() for a in [""] + list(p.get("arms", {}))]
        _show(names)
    else:
        sys.exit(f"unknown command {cmd}\n{__doc__}")


if __name__ == "__main__":
    main(sys.argv)
