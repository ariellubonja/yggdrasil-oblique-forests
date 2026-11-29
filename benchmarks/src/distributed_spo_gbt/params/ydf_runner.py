#!/usr/bin/env python3
"""Shared helper for accuracy runs that use the ydf Python package instead of the harness binaries.

  from ydf_runner import YdfRun
  run = YdfRun("kdd28_ydf.distacc_single_spo", "kdd28_tabarena33", folds_dir, off_paper=None, acknowledged={...})
  run.preflight([(dataset, fold), ...])          # fold-file sha256 vs the suite manifest, package provenance; exit 2
  kw = run.learner_kwargs(seed)                  # GBT kwargs built from the profile, then params.check_kwargs
  row = run.stamp(row, dataset, fold, kw)        # profile/eval/library stamp columns, ready for write_csv
  python3 ydf_runner.py selftest
  python3 ydf_runner.py provenance                       # origin of the installed ydf, exit 1 unless a fork build
  python3 ydf_runner.py record <wheel> <commit> <0|1 dirty> [dirty paths...]   # used by build_ydf_fork_wheel.sh

Rows are stamped profile=ydfpy:<profile> (never a bare harness profile name: the package is not the harness) and
metric_impl=ydfpy_rank_auc_v1 (auc() below: Mann-Whitney, ties averaged, positive class = label 1). That is not
`ydf_eval_v1`, so an on-paper suite stops on it until parity is shown and the suite accepts the impl. On-paper runs
also stop unless the package is a fork build: its wheel sha256 (direct_url.json archive_info) or its .so sha256 set
(RECORD) matches a <wheel>.fork_build.json record written by build_ydf_fork_wheel.sh. A file:// install alone proves
nothing: `pip download ydf` + `pip install ./ydf-*.whl` is the PyPI wheel. The version string cannot tell PyPI 0.16.1
from the fork's port 0.16.1 (yggdrasil_decision_forests/port/python/ydf/version.py). Records are searched under
$YDF_FORK_RECORDS (os.pathsep-separated dirs) if set, else <repo>/ariel_notes/ydf_fork_wheels.
"""
import base64
import csv
import datetime
import glob
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalsuite  # noqa: E402
import output_gate  # noqa: E402
import params  # noqa: E402

METRIC_IMPL = "ydfpy_rank_auc_v1"
RECORD_SUFFIX, RECORDS_ENV = ".fork_build.json", "YDF_FORK_RECORDS"
DEFAULT_RECORDS = os.path.join(params.REPO, "ariel_notes", "ydf_fork_wheels")
RECORD_SCHEMA = "ydf_fork_build_v1"
LIB_COLUMNS = ["library", "library_source", "library_so_sha"]
# stamp column -> ydf.GradientBoostedTreesLearner kwarg (stamp columns only: params.check_kwargs keys on them)
KEYMAP = {"trees": "num_trees", "max_depth": "max_depth", "min_examples": "min_examples", "seed": "random_seed",
          "validation_set_ratio": "validation_ratio", "early_stopping": "early_stopping",
          "num_candidate_attributes": "num_candidate_attributes",
          "spo_exponent": "sparse_oblique_num_projections_exponent",
          "spo_max_projections": "sparse_oblique_max_num_projections",
          "spo_density": "sparse_oblique_projection_density_factor"}
# profile fields with a kwarg that is not a stamp column
EXTRA = {"spo_min_projections": "sparse_oblique_min_num_projections"}
# descriptive profile fields (no learner setting); any other set field needs a kwarg or an acknowledgement
INERT = {"machine", "folds", "seeds", "profile"}


def auc(y, p):
    """Mann-Whitney AUC, tied scores count 1/2, positive class = label 1 (stdlib, O(n log n))."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    ranks, i = [0.0] * len(p), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n1 = sum(1 for v in y if int(v) == 1)
    n0 = len(y) - n1
    if not n1 or not n0:
        return float("nan")
    return (sum(r for r, v in zip(ranks, y) if int(v) == 1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def _so_hashes(dist):
    """{installed .so path: sha256 hex} from the distribution's RECORD (sha256=<urlsafe b64>)."""
    out = {}
    for ln in (dist.read_text("RECORD") or "").splitlines():
        path, h = (ln.split(",") + ["", ""])[:2]
        if path.endswith(".so") and h.startswith("sha256="):
            out[path] = base64.urlsafe_b64decode(h[7:] + "=" * (-len(h[7:]) % 4)).hex()
    return out


def wheel_hashes(path):
    """{wheel_sha256, so_sha256: {member: hex}} of a wheel file, hashed from its bytes (not from its RECORD)."""
    with open(path, "rb") as f:
        data = f.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        so = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.endswith(".so")}
    return {"wheel_sha256": hashlib.sha256(data).hexdigest(), "so_sha256": so}


def write_record(wheel, commit, dirty, dirty_paths=()):
    """<wheel>.fork_build.json: the build's repo commit, dirty flag and hashes. Returns its path."""
    rec = {"schema": RECORD_SCHEMA, "wheel": os.path.basename(wheel), "repo_commit": commit, "dirty": bool(dirty),
           "dirty_paths": list(dirty_paths), "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
               timespec="seconds"), **wheel_hashes(wheel)}
    if not rec["so_sha256"]:
        sys.exit(f"STOP ydf_runner record: {wheel} holds no .so, not a ydf wheel")
    with open(wheel + RECORD_SUFFIX, "w") as f:
        json.dump(rec, f, indent=1)
    return wheel + RECORD_SUFFIX


def load_records(dirs=None):
    """Every *.fork_build.json under dirs (default: $YDF_FORK_RECORDS, else DEFAULT_RECORDS)."""
    if dirs is None:
        dirs = [d for d in os.environ.get(RECORDS_ENV, "").split(os.pathsep) if d] or [DEFAULT_RECORDS]
    out = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "**", "*" + RECORD_SUFFIX), recursive=True)):
            try:
                rec = json.load(open(p))
            except (OSError, ValueError) as e:
                print(f"WARN ydf_runner: unreadable fork build record {p} ({e}), skipped", file=sys.stderr)
                continue
            if rec.get("schema") == RECORD_SCHEMA:
                out.append(dict(rec, _path=p))
    return out


def provenance(dist=None, records=None):
    """{library, library_source, library_so_sha, fork_build, fork_commit} of the installed ydf distribution.
    Fork build = a record's wheel sha256 equals direct_url.json's archive hash, or its .so hash set equals RECORD's."""
    if dist is None:
        import importlib.metadata
        dist = importlib.metadata.distribution("ydf")
    du = json.loads(dist.read_text("direct_url.json") or "{}")
    url, arch = du.get("url", ""), du.get("archive_info") or {}
    whl = (arch.get("hashes") or {}).get("sha256") or arch.get("hash", "").partition("sha256=")[2]
    so = _so_hashes(dist)
    recs = load_records() if records is None else records
    match = next((r for r in recs if (whl and r.get("wheel_sha256") == whl)
                  or (so and set((r.get("so_sha256") or {}).values()) == set(so.values()))), None)
    installer = (dist.read_text("INSTALLER") or "?").strip()
    origin = f"direct:{url}" if url else "index wheel, no direct_url.json"
    if match:
        source = (f"{output_gate.FORK_PREFIX}{match['repo_commit'][:12]}{'+dirty' if match.get('dirty') else ''} "
                  f"wheel:{match['wheel_sha256'][:16]}")
    else:
        source = f"PIP YDF: no fork build record matches this package ({origin}, INSTALLER={installer})"
    shas = " ".join(f"{os.path.basename(p)}:{h[:16]}" for p, h in sorted(so.items()))
    return {"library": f"ydf {dist.version}", "library_source": source, "library_so_sha": shas or "none",
            "fork_build": bool(match), "fork_commit": match["repo_commit"] if match else ""}


def repo_head():
    try:
        return subprocess.run(["git", "-C", params.REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


class YdfRun:
    def __init__(self, profile, suite, folds_dir, off_paper=None, acknowledged=None, dist=None, records=None):
        """acknowledged: {profile field: reason} for non-null profile fields with no package kwarg (e.g. split_type).
        dist / records: stand-ins for the installed distribution and the fork build records (selftest)."""
        self.profile, self.off_paper, self.folds_dir = profile, off_paper, folds_dir
        self.p = params.load_profile(profile)
        self.spec = suite if isinstance(suite, dict) else evalsuite.load_suite(suite)
        self.lib = provenance(dist, records) if dist is not False else {}
        if self.lib and not self.lib["fork_build"]:  # user directive 2026-11-29: Python ydf is built from this fork
            msg = f"{output_gate.PIP_WARN} ({self.lib['library']}, {self.lib['library_source']})"
            print(msg, file=sys.stderr, flush=True)
            print(msg, flush=True)
        elif self.lib and dist is None and self.lib["fork_commit"] != (head := repo_head()):
            print(f"WARN ydf_runner: ydf was built at {self.lib['fork_commit'][:12]}, the checkout is at "
                  f"{head[:12] or '?'}: rebuild with build_ydf_fork_wheel.sh if the C++ changed", file=sys.stderr)
        self.stamps = {}
        covered = {params.FIELD[c] for c in KEYMAP} | set(EXTRA) | INERT
        unmapped = sorted(k for k, v in self.p.items() if v not in (None, False) and k not in covered)
        missing = [k for k in unmapped if k not in (acknowledged or {})]
        if missing:
            sys.exit(f"STOP ydf_runner: profile {profile} sets {missing}, which no ydf kwarg carries: pass "
                     "acknowledged={field: reason} after checking the package default matches")
        self.acknowledged = dict(acknowledged or {})

    def _stop(self, msg):
        if self.off_paper:
            evalsuite.warn(f"ydf_runner (off-paper): {msg}")
            return
        print(f"{evalsuite.STOP_PREFIX} ydf_runner: {msg}. Rerun with --off_paper \"<reason>\" for an off-paper study.",
              file=sys.stderr)
        sys.exit(2)

    def preflight(self, cells, cache=None):
        """cells: [(dataset, fold)]. Hashes the fold files, checks them and the metric against the suite."""
        if self.lib and not self.lib["fork_build"]:
            self._stop(f"{self.lib['library']} is not a fork build ({self.lib['library_source']})")
        files = {c: [os.path.join(self.folds_dir, self.spec["files"][s].format(dataset=c[0], fold=c[1]))
                     for s in ("train", "test")] for c in cells}
        sha = evalsuite.ShaCache(cache).get_many([f for fs in files.values() for f in fs])
        rows = []
        for (ds, k), fs in files.items():
            if not all(sha[f] for f in fs):
                self._stop(f"{ds} fold {k}: fold files missing under {self.folds_dir}")
            d = evalsuite.data_sha(sha[fs[0]], sha[fs[1]])
            self.stamps[(ds, k)] = d
            rows.append({"dataset": ds, "fold": str(k), "eval_suite": self.spec.get("name"), "data_sha": d,
                         "metric_impl": METRIC_IMPL, "validation_set_ratio": str(self.p.get("validation_set_ratio")),
                         "early_stopping": str(self.p.get("early_stopping"))})
        evalsuite.check_rows(rows, self.spec, f"ydf_runner {self.profile}", strict=not self.off_paper, coverage=False)

    def learner_kwargs(self, seed, check=True):
        """Every mapped profile field as an explicit kwarg (package defaults never stand in), BINARY SPO weights."""
        kw = {KEYMAP[c]: self.p[params.FIELD[c]] for c in KEYMAP if c != "seed" and self.p.get(params.FIELD[c]) is not None}
        kw.update({EXTRA[f]: self.p[f] for f in EXTRA if self.p.get(f) is not None})
        kw["random_seed"] = int(seed)
        if self.p.get("spo_exponent") is not None:
            kw.update(split_axis="SPARSE_OBLIQUE", sparse_oblique_weights="BINARY")
        if check:
            self.check(kw)
        return kw

    def check(self, kw):
        """params.check_kwargs on the mapped kwargs, plus: every mapped profile field must be passed."""
        absent = [KEYMAP[c] for c in KEYMAP if self.p.get(params.FIELD[c]) is not None and KEYMAP[c] not in kw]
        absent += [EXTRA[f] for f in EXTRA if self.p.get(f) is not None and EXTRA[f] not in kw]
        if absent:
            print(f"STOP ydf_runner: kwargs leave {absent} to package defaults (profile {self.profile} sets them)",
                  file=sys.stderr)
            sys.exit(2)
        if self.p.get("spo_exponent") is not None and kw.get("sparse_oblique_weights") != "BINARY":
            print("STOP ydf_runner: SPO weights must be BINARY", file=sys.stderr)
            sys.exit(2)
        params.check_kwargs(self.profile, {k: params._fmt(v) for k, v in kw.items()}, KEYMAP, where="ydf_runner kwargs")

    def stamp(self, row, dataset, fold, kw):
        """row + library columns + harness STAMP columns (values from kw) + eval columns, in that order."""
        inv = {v: c for c, v in KEYMAP.items()}
        st = {c: "" for c in params.STAMP[1:]}
        st.update({inv[k]: params._fmt(v) for k, v in kw.items() if k in inv})
        st["split_type"] = params._fmt(self.p.get("split_type")) if "split_type" in self.acknowledged else ""
        eval_suite = f"{evalsuite.OFF_PAPER}{self.off_paper}" if self.off_paper else self.spec.get("name", "")
        out = dict(row)
        out.update({c: self.lib.get(c, "") for c in LIB_COLUMNS})
        names = params.stamp_columns(list(out))  # eff_<c> where the row already has <c> (e.g. seed)
        out.update(zip(names, [output_gate.YDFPY + self.profile] + [st[c] for c in params.STAMP[1:]]))
        out.update(eval_suite=eval_suite, data_sha=self.stamps.get((dataset, fold), ""),
                   metric_impl=METRIC_IMPL if str(row.get("test_auc", "")).strip() else "")
        return out


def write_csv(rows, path):
    head = list(rows[0])
    with open(path + ".part", "w", newline="") as f:
        w = csv.DictWriter(f, head)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".part", path)


# ---------------------------------------------------------------- selftest
def selftest():
    import contextlib
    import hashlib
    import io
    import itertools
    import random
    import shutil
    import tempfile

    def code(fn, *a, **k):
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
            try:
                fn(*a, **k)
            except SystemExit as e:
                return e.code, err.getvalue()
        return 0, err.getvalue()

    def brute(y, p):
        pos, neg = [s for s, v in zip(p, y) if v], [s for s, v in zip(p, y) if not v]
        return sum((a > b) + 0.5 * (a == b) for a, b in itertools.product(pos, neg)) / (len(pos) * len(neg))
    rnd = random.Random(0)
    y = [rnd.randint(0, 1) for _ in range(300)]
    p = [round(rnd.random(), 1) for _ in range(300)]  # many ties
    cases = [("auc = pairwise count with ties 1/2", abs(auc(y, p) - brute(y, p)) < 1e-12, True)]
    t = tempfile.mkdtemp()
    try:
        files = {"train": "{dataset}/fold{fold}_train.csv", "test": "{dataset}/fold{fold}_test.csv"}
        for s in ("train", "test"):
            os.makedirs(os.path.join(t, "A"), exist_ok=True)
            open(os.path.join(t, f"A/fold0_{s}.csv"), "w").write(f"x,label\n1,{s == 'test'}\n")
        sha = {f"A/fold0_{s}.csv": hashlib.sha256(open(os.path.join(t, f"A/fold0_{s}.csv"), "rb").read()).hexdigest()
               for s in ("train", "test")}
        spec = {"name": "t_suite", "datasets": {"A": [0]}, "sha": sha, "seeds": [1], "files": files,
                "metric_impl": METRIC_IMPL, "validation": "none", "early_stopping": "none"}

        class Dist:  # stand-in for importlib.metadata.Distribution, as pip 24.0 writes it (probe 2026-11-29)
            def __init__(self, url, so, whl_sha=None):
                self.version, self.url, self.so, self.whl_sha = "0.16.1", url, so, whl_sha

            def read_text(self, name):
                du = dict(url=self.url) if self.url else None
                if du and self.whl_sha:
                    du["archive_info"] = {"hash": "sha256=" + self.whl_sha, "hashes": {"sha256": self.whl_sha}}
                h = base64.urlsafe_b64encode(hashlib.sha256(self.so).digest()).decode().rstrip("=")
                return {"direct_url.json": json.dumps(du) if du else None, "INSTALLER": "pip\n",
                        "RECORD": f"ydf/__init__.py,sha256=AAAA,1\nydf/cc/ydf.so,sha256={h},10\n"}.get(name)

        def wheel(name, so):
            path = os.path.join(t, "wheels", name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("ydf/cc/ydf.so", so)
                z.writestr("ydf/__init__.py", "")
            return path

        def fsha(path):
            return hashlib.sha256(open(path, "rb").read()).hexdigest()
        commit = "c0ffee" * 6 + "abcd"
        fork_whl, pypi_whl = wheel("ydf-0.16.1-cp311-fork.whl", b"fork so"), wheel("ydf-0.16.1-cp311-pypi.whl", b"pypi so")
        rec = json.load(open(write_record(fork_whl, commit, 0)))
        recs = load_records([os.path.join(t, "wheels")])
        cases.append(("record = wheel and .so hashes from the wheel bytes", (rec["wheel_sha256"], rec["so_sha256"],
                      len(recs)), (fsha(fork_whl), {"ydf/cc/ydf.so": hashlib.sha256(b"fork so").hexdigest()}, 1)))
        fork, pypi = Dist("file://" + fork_whl, b"fork so", fsha(fork_whl)), Dist(None, b"pypi so")
        local_pypi = Dist("file://" + pypi_whl, b"pypi so", fsha(pypi_whl))  # pip download ydf + pip install ./ydf-*.whl
        pv = provenance(local_pypi, recs)
        cases.append(("PyPI wheel installed from a local file is not a fork build", (pv["fork_build"],
                      pv["library_source"].startswith("PIP YDF:"), "direct:file://" in pv["library_source"]),
                      (False, True, True)))
        pv = provenance(fork, recs)
        cases.append(("matching provenance record is a fork build", (pv["fork_build"], pv["library_source"]),
                      (True, f"fork:{commit[:12]} wheel:{fsha(fork_whl)[:16]}")))
        cases.append(("matching .so without an archive hash is a fork build",
                      provenance(Dist("file:///x/ydf.whl", b"fork so"), recs)["fork_build"], True))
        cases.append(("fork wheel with no record is not a fork build", provenance(fork, [])["fork_build"], False))
        cases.append(("dirty record stamps +dirty", provenance(fork, [dict(recs[0], dirty=True)])["library_source"]
                      .split()[0], f"fork:{commit[:12]}+dirty"))
        env = os.environ.get(RECORDS_ENV)
        os.environ[RECORDS_ENV] = os.pathsep.join([os.path.join(t, "nope"), os.path.join(t, "wheels")])
        try:
            cases.append(("records found through $YDF_FORK_RECORDS", provenance(fork)["fork_build"], True))
        finally:
            os.environ.pop(RECORDS_ENV) if env is None else os.environ.update({RECORDS_ENV: env})
        nso = os.path.join(t, "nso.whl")
        with zipfile.ZipFile(nso, "w") as z:
            z.writestr("ydf/__init__.py", "")
        cases.append(("record of a wheel without .so stops", (code(write_record, nso, commit, 0)[0] != 0,
                                                              os.path.exists(nso + RECORD_SUFFIX)), (True, False)))
        ack = {"split_type": "ydf GBT default numerical split is exact (hypothesis, untested here)"}
        prof = "kdd28_ydf.distacc_single_spo"
        rc, err = code(YdfRun, prof, spec, t, dist=fork, records=recs)
        cases.append(("unacknowledged split_type stops", (rc != 0, "split_type" in str(rc) + err), (True, True)))
        r = YdfRun(prof, spec, t, acknowledged=ack, dist=fork, records=recs)
        cases.append(("fork + matching files passes", code(r.preflight, [("A", 0)])[0], 0))
        kw = r.learner_kwargs(1)
        cases.append(("kwargs carry every profile value", (kw["num_trees"], kw["max_depth"], kw["min_examples"],
                      kw["sparse_oblique_num_projections_exponent"], kw["validation_ratio"], kw["early_stopping"],
                      kw["sparse_oblique_weights"]), (300, 6, 5, 2, 0, "NONE", "BINARY")))
        cases.append(("drifted kwarg stops", code(r.check, dict(kw, num_trees=299))[0], 2))
        cases.append(("default left to the package stops", code(r.check, {k: v for k, v in kw.items()
                                                                          if k != "max_depth"})[0], 2))
        row = r.stamp({"dataset": "A", "fold": 0, "test_auc": "0.9"}, "A", 0, kw)
        cases.append(("row carries ydfpy profile, never a harness name", row["profile"], "ydfpy:" + prof))
        cases.append(("header keeps stamps last", params.stamp_width(list(row)), len(params.STAMP)))
        gate = output_gate.Gate()
        cases.append(("output gate profile check passes the row", gate._profile_problems([row], list(row), "profile", "t"), []))
        cases.append(("output gate catches a drifted row", bool(gate._profile_problems(
            [dict(row, trees="299")], list(row), "profile", "t")), True))
        cases.append(("output gate passes the fork library_source", gate._library_problems([row], list(row), "profile", "t"),
                      []))
        made = {}
        rc, err = code(lambda: made.update(r=YdfRun(prof, spec, t, acknowledged=ack, dist=local_pypi, records=recs)))
        cases.append(("PyPI wheel: loud first line", err.splitlines()[0].startswith(
            "⚠️ PIP YDF USED: upstream wheel, not this fork"), True))
        rc, err = code(made["r"].preflight, [("A", 0)])
        cases.append(("PyPI wheel stops on-paper", (rc, "not a fork build" in err), (2, True)))
        rc, err = code(lambda: made.update(r=YdfRun(prof, spec, t, off_paper="pypi screen", acknowledged=ack, dist=pypi,
                                                    records=recs)))
        rp = made["r"]
        cases.append(("PyPI wheel proceeds off-paper, still warns", (code(rp.preflight, [("A", 0)])[0],
                                                                     "PIP YDF USED" in err), (0, True)))
        prow = rp.stamp({"dataset": "A", "test_auc": "1"}, "A", 0, kw)
        cases.append(("off-paper stamp + pip origin on the row", (prow["eval_suite"], prow["library_source"][:8]),
                      ("off-paper:pypi screen", "PIP YDF:")))
        gate.loud.clear()
        cases.append(("output gate: off-paper pip row passes, loud line", (gate._library_problems(
            [prow], list(prow), "profile", "t"), gate.loud[0].startswith(output_gate.PIP_WARN)), ([], True)))
        cases.append(("output gate: on-paper pip row fails", bool(gate._library_problems(
            [dict(prow, eval_suite="t_suite")], list(prow), "profile", "t")), True))
        rc, err = code(YdfRun(prof, dict(spec, metric_impl="ydf_eval_v1"), t, acknowledged=ack, dist=fork,
                              records=recs).preflight,
                       [("A", 0)])
        cases.append(("ydf_eval_v1 suite stops on the package metric", (rc, "metric_impl" in err), (2, True)))
        open(os.path.join(t, "A/fold0_test.csv"), "a").write("2,1\n")
        cases.append(("changed fold file stops", code(YdfRun(prof, spec, t, acknowledged=ack, dist=fork,
                                                             records=recs).preflight, [("A", 0)])[0], 2))
        cases.append(("provenance of a PyPI index install", (provenance(pypi, recs)["fork_build"],
                      provenance(pypi, recs)["library_so_sha"]), (False, "ydf.so:" + hashlib.sha256(b"pypi so").hexdigest()[:16])))
    finally:
        shutil.rmtree(t)
    bad = [c for c in cases if c[1] != c[2]]
    for n, got, want in cases:
        print(f"{'FAIL' if (n, got, want) in bad else 'PASS'} ydf_runner selftest {n}" + (f": {got} (want {want})" if got != want else ""))
    return 1 if bad else 0


def cli(argv):
    if argv == ["selftest"]:
        return selftest()
    if argv == ["provenance"]:
        import importlib.metadata
        try:
            lib = provenance()
        except importlib.metadata.PackageNotFoundError:
            print(f"ydf_runner.py: no ydf distribution installed for {sys.executable}", file=sys.stderr)
            return 1
        if not lib["fork_build"]:
            print(f"{output_gate.PIP_WARN} ({lib['library']}, {lib['library_source']})", file=sys.stderr)
        print(json.dumps(lib, indent=1))
        return 0 if lib["fork_build"] else 1
    if argv[:1] == ["record"] and len(argv) >= 4 and argv[3] in ("0", "1"):
        print(write_record(argv[1], argv[2], argv[3] == "1", argv[4:]))
        return 0
    if not argv:
        print(__doc__)
        return 0
    print(f"ydf_runner.py: unknown arguments {argv}\n{__doc__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))
