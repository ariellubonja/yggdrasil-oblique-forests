#!/usr/bin/env python3
"""Output gate: every accuracy results CSV and every paper generator carries checked provenance (REPLICABILITY.md K).

  python3 output_gate.py [--root REPO] [--baseline FILE]          # exit 1, one "GATE" line per problem
  python3 output_gate.py --print-baseline [--root REPO]           # baseline lines for today's failures
  python3 output_gate.py selftest                                 # exit 1 unless the gate behaves
  python3 output_gate.py is-generator <path> ...                  # exit 0 if a path is a paper generator (hook trigger)

Accuracy CSV = a CSV under <root>/benchmarks/results/kdd28/runs/ (or named in a float's inputs.txt) with a `dataset`
column and a test metric column, not under a derived/ dir. It must carry a profile and an eval_suite stamp on every
row (unstamped is fatal here, unlike params.py/evalsuite.py where it only warns), pass params.check_rows per profile
and evalsuite.check_rows (strict, no coverage) per suite, and hold one data_sha per (suite, dataset, fold), also across
the CSVs one float's inputs.txt names. Honest-mistake guards only: stamps are trusted, not re-derived (user, 2026-11-29).
Rows stamped eval_suite=<suite>~<transform> (derived data, appendix tier) are checked against <suite> and need a transform
registered in transforms.py. Legacy off-paper:<reason> stamps (--off_paper, removed 2026-11-29) and argv-check stub stamps
fail. Rows stamped profile=ydfpy:<profile> (ydf Python package, ydf_runner.py) need a library_source: a non-fork origin
fails and prints a "⚠️ PIP YDF USED" line on every gate run. Run-dir Python scripts that import ydf must construct ydf_runner.YdfRun. Dockerfiles and shell scripts
under benchmarks/ must not pip-install ydf from an index (mark a deliberate upstream install "upstream-ydf-ok: <reason>").
Generators must be in kdd28_params.json _generators, declare an eval suite, call a profile check and read their float's
inputs.txt. Generator = a make_*.py in paper/{tables,figures}, or any .py under benchmarks/src or benchmarks/results/kdd28
(not outdated/, derived/ or this dir) whose source names the KDD28 paper tree or a _body.tex file.
Baseline: tracked list of today's violations (path, sha256[:16] of the file, reason). A listed file passes only while
its bytes are unchanged; a listed entry that now passes or is gone is itself an error (remove the line).
Profile/suite databases always come from this checkout; --root only moves the scanned tree.
"""
import ast
import collections
import contextlib
import csv
import glob
import hashlib
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalsuite  # noqa: E402
import params  # noqa: E402

REPO = params.REPO
BASELINE = os.path.join(HERE, "output_gate_baseline.txt")
RUNS = "benchmarks/results/kdd28/runs"
FLOATS = "benchmarks/results/kdd28/floats"
GEN_DIRS = ("benchmarks/src/distributed_spo_gbt/paper/tables", "benchmarks/src/distributed_spo_gbt/paper/figures")
GEN_ROOTS = ("benchmarks/src", "benchmarks/results/kdd28")  # scanned for paper writers outside GEN_DIRS
GEN_SKIP = ("outdated", "derived", "__pycache__")
PAPER_MARK = re.compile(r"distributed_spo_gbt_kdd27|_body\.tex")  # source text that marks a KDD28 paper writer
METRICS = ("test_auc", "test_acc", "test_rmse", "test_logloss")
YDFPY = "ydfpy:"  # profile-column prefix of ydf Python package rows: never a bare harness profile name
FORK_PREFIX = "fork:"  # library_source of a package matched to a fork build record (ydf_runner.provenance)
PIP_WARN = "⚠️ PIP YDF USED: upstream wheel, not this fork"
INSTALL_ROOTS = ("benchmarks",)  # Dockerfiles / *.sh scanned for index installs of ydf (results/ only under RUNS)
UPSTREAM_OK = "upstream-ydf-ok:"
LEGACY_FOLDS = "rows on legacy folds"  # evalsuite.check_rows warning text for legacy_data_sha rows
PIP_LINE = re.compile(r"\bpip3?\b.*?\binstall\b(?P<args>.*)")
YDF_REQ = re.compile(r"(?:^|[\s'\"])ydf(?:\[[^\]]*\])?(?:[=<>!~]=?[^\s'\"]*)?(?=$|[\s'\"])")
F_COLS, W_COLS =("cols", "num_features", "F", "features"), ("workers", "W")
csv.field_size_limit(1 << 30)


def _sha16(path):
    """sha256[:16] of the file with CRLF read as LF (checkouts differ in line endings, the content does not)."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def _captured(fn, *a, **k):
    """(exit code, stderr lines) of fn; SystemExit is caught."""
    with contextlib.redirect_stderr(io.StringIO()) as err:
        try:
            fn(*a, **k)
            rc = 0
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 1
    return rc, err.getvalue().splitlines()


def ydf_usage(src):
    """(imports ydf, constructs YdfRun) of a Python source, regex fallback when it does not parse."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return bool(re.search(r"^\s*(import|from)\s+ydf\b(?!_)", src, re.M)), bool(re.search(r"\bYdfRun\s*\(", src))
    imp = wired = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imp |= any(a.name.split(".")[0] == "ydf" for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            imp |= n.level == 0 and (n.module or "").split(".")[0] == "ydf"
        elif isinstance(n, ast.Call):
            name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
            wired |= name == "YdfRun"
            arg = n.args[0] if n.args else None
            imp |= (name in ("import_module", "__import__") and isinstance(arg, ast.Constant)
                    and str(arg.value).split(".")[0] == "ydf")
    return imp, wired


def index_ydf_installs(text):
    """[(line no, line, marked)] of pip installs that name the ydf package itself (not a ydf-*.whl path)."""
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        start, ln = i + 1, lines[i]
        while ln.rstrip().endswith("\\") and i + 1 < len(lines):  # shell / Dockerfile line continuation
            i += 1
            ln = ln.rstrip()[:-1] + " " + lines[i]
        m = PIP_LINE.search(ln.split(" #", 1)[0] if not ln.lstrip().startswith("#") else "")
        if m and YDF_REQ.search(m.group("args")):
            why = ln.partition(UPSTREAM_OK)[2].strip()
            out.append((start, ln.strip(), bool(why)))
        i += 1
    return out


def is_accuracy_csv(path, header):
    return "dataset" in header and any(m in header for m in METRICS) and "derived" not in path.split(os.sep)


def read_csv(path):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)


def _ctx(r):
    out = {}
    for name, cols in (("F", F_COLS), ("W", W_COLS)):
        for c in cols:
            try:
                out[name] = float(r[c])
                break
            except (KeyError, TypeError, ValueError):
                continue
    return out


class Gate:
    def __init__(self, root=REPO):
        self.root = os.path.abspath(root)
        self.specs, self.warnings, self.loud = {}, [], []
        self.pdb, self.edb = params.load_db(), evalsuite.load_db()

    def spec(self, name):
        if name not in self.specs:
            self.specs[name] = evalsuite.load_suite(name, self.edb)
        return self.specs[name]

    def rel(self, p):
        return os.path.relpath(p, self.root)

    # ------------------------------------------------------------ results CSVs
    def csv_problems(self, path):
        head, rows = read_csv(path)
        rows = [r for r in rows if (r.get("rc") or "0").strip() in ("0", "")]  # failed cells never reach a table
        label, probs = self.rel(path), []
        if not rows:
            return ["no successful rows"]
        pcol = "eff_profile" if "eff_profile" in head else "profile"
        for col, what in ((pcol, "profile"), ("eval_suite", "eval_suite")):
            if col not in head:
                probs.append(f"unstamped: no {what} column (run through a profile-stamping driver)")
            else:
                n = sum(1 for r in rows if not (r.get(col) or "").strip())
                if n:
                    probs.append(f"unstamped: {n} of {len(rows)} rows have an empty {what}")
        if pcol in head:
            probs += self._profile_problems(rows, head, pcol, label)
            probs += self._library_problems(rows, head, pcol, label)
        if "eval_suite" in head:
            probs += self._eval_problems(rows, label)
        return probs

    def _profile_problems(self, rows, head, pcol, label):
        out, groups = [], collections.defaultdict(list)
        for r in rows:
            v = (r.get(pcol) or "").strip()
            if v:
                groups[v].append(r)
        for name, grp in sorted(groups.items()):
            if params.DRIFT in name:
                out.append(f"profile {name}: {len(grp)} rows stamped as drifted")
                continue
            if name.startswith(YDFPY):  # ydf-package rows (ydf_runner.py): values checked against the named profile
                grp = [dict(r, **{pcol: name[len(YDFPY):]}) for r in grp]
            top, arm = params._split(name[len(YDFPY):] if name.startswith(YDFPY) else name)
            rc, err = _captured(params.check_rows, grp, top, [arm], label, ctx_of=_ctx, columns=head)
            if rc:
                why = [ln.strip() for ln in err if ln.startswith(("ERROR", "  row"))][:2]
                out.append(f"profile {name}: " + " | ".join(why))
        return out

    def _library_problems(self, rows, head, pcol, label):
        """ydfpy: rows name the package origin. Non-fork = problem plus a loud line (self.loud)."""
        py = [r for r in rows if (r.get(pcol) or "").strip().startswith(YDFPY)]
        if not py:
            return []
        if "library_source" not in head:
            return [f"ydf package: no library_source column on {len(py)} {YDFPY} rows (stamp through ydf_runner.YdfRun)"]
        src = [(r.get("library_source") or "").strip() for r in py]
        out = [f"ydf package: {n} of {len(py)} {YDFPY} rows have an empty library_source"
               for n in [src.count("")] if n]
        on, suites = [], set()
        for r, s in zip(py, src):
            if s and not s.startswith(FORK_PREFIX):
                on.append(s)
                suites.add((r.get("eval_suite") or "").strip() or "<empty>")
        if on:
            out.append(f"{PIP_WARN}: {len(on)} {YDFPY} rows on eval_suite {sorted(suites)} (library_source {on[0]!r})")
            self.loud.append(f"{PIP_WARN}: {label}: {len(on)} of {len(rows)} rows (library_source {on[0]!r})")
        return out

    def _eval_problems(self, rows, label):
        import transforms
        out, groups, dead = [], collections.defaultdict(list), collections.Counter()
        for r in rows:
            v = (r.get("eval_suite") or "").strip()
            if v.startswith(evalsuite.LEGACY_OFF_PAPER) or v == evalsuite.STUB:
                dead["legacy off-paper" if v != evalsuite.STUB else "argv-check stub"] += 1
            elif v:
                groups[v].append(r)
        out += [f"{k} stamp on {n} rows: no float may read them (--off_paper was removed 2026-11-29, use an "
                "appendix-tier transform or suite)" for k, n in sorted(dead.items())]
        for stamp, grp in sorted(groups.items()):
            suite, tr = evalsuite.split_stamp(stamp)
            try:
                spec = self.spec(suite)
            except KeyError as e:
                out.append(f"eval_suite {stamp}: {e.args[0]}")
                continue
            if tr and tr not in transforms.REGISTRY:
                out.append(f"eval_suite {stamp}: transform {tr} is not registered in transforms.py")
                continue
            rc, err = _captured(evalsuite.check_rows, grp, spec, label, max_lines=5, strict=True, coverage=False,
                                transforms=(tr,) if tr else ())
            # Legacy categorical-NaN folds warn in evalsuite but fail here: agents act on exit codes (user, 2026-11-29).
            legacy = [ln for ln in err if ln.startswith(evalsuite.PREFIX) and LEGACY_FOLDS in ln]
            out += [f"eval_suite {suite}: " + ln.split(f"{label}: ", 1)[-1].split(". ", 1)[0]
                    + " (pre-2026-11-29 categorical NaN = mean code, rerun on current folds)" for ln in legacy]
            if rc:
                out += [f"eval_suite {suite}: " + ln.split(f"{label}: ", 1)[-1] for ln in err
                        if ln.startswith(evalsuite.PREFIX) and "more dataset lines" not in ln and ln not in legacy][:5]
            out += self._sha_problems(grp, spec)
        return out

    def _sha_problems(self, rows, spec):
        """One data_sha per (dataset, fold), and the suite must record a hash for it."""
        out, seen = [], collections.defaultdict(set)
        for r in rows:
            seen[(r.get("dataset"), evalsuite._fold(spec, r, r.get("dataset")))].add((r.get("data_sha") or "").strip())
        for (ds, f), shas in sorted(seen.items(), key=str):
            if ds in spec["datasets"] and f in spec["datasets"][ds] and evalsuite.expected_sha(spec, ds, f) is None:
                out.append(f"eval_suite {spec['name']}: {ds} fold {f}: the suite records no file hash, data_sha unchecked")
            if len(shas - {""}) > 1:
                out.append(f"eval_suite {spec['name']}: {ds} fold {f}: {len(shas)} different data_sha values")
        return out

    # ------------------------------------------------------------ generators and floats
    def generator_problems(self, path):
        src, name, out = open(path).read(), os.path.basename(path), []
        if name not in self.pdb["_generators"]:
            out.append("not registered in kdd28_params.json _generators")
        suite = ("add_profile_arg" in src and name in self.edb["_generators"]) or re.search(
            r"_declare_eval\(|evalsuite\.check_(rows|csv)\(", src)
        if not suite:
            out.append("no eval-suite check (no eval_suites.json _generators entry, _declare_eval or evalsuite.check_*)")
        if not re.search(r"\bcheck_(csv|frame|rows|evals)\(", src):
            out.append("no profile check (check_csv / check_frame / check_rows / check_evals)")
        if not re.search(r"inputs\.txt|float_inputs\(", src):
            out.append("does not read its float's inputs.txt (input paths are free arguments)")
        return out

    def float_inputs(self):
        """{float inputs.txt: [existing accuracy CSVs it names]} plus problems per inputs.txt."""
        res, probs = {}, {}
        base = os.path.join(self.root, FLOATS)
        for dp, _, fns in sorted(os.walk(base)):
            if "inputs.txt" not in fns or "derived" in dp.split(os.sep):
                continue
            inp = os.path.join(dp, "inputs.txt")
            ents = [ln.split("#", 1)[0].strip() for ln in open(inp)]
            res[inp], probs[inp] = [], []
            for e in filter(None, ents):
                p = os.path.join(self.root, e)
                hits = glob.glob(p) if "*" in e else [p]
                if "*" in e and hits:
                    continue  # per-cell globs (cells/*.json): existence only
                if not os.path.exists(p) and e.startswith("benchmarks/results/"):
                    probs[inp].append(f"names {e}, which does not exist")
                elif not os.path.exists(p):  # gitignored data lives on some machines only
                    self.warnings.append(f"WARN gate {self.rel(inp)}: {e} not on this machine, unchecked")
                elif p.endswith(".csv") and is_accuracy_csv(p, read_csv(p)[0]):
                    res[inp].append(p)
        return res, probs

    def table_sha_problems(self, csvs):
        """Across one float's CSVs: one data_sha per (suite, dataset, fold)."""
        seen = collections.defaultdict(set)
        for p in csvs:
            head, rows = read_csv(p)
            if "data_sha" not in head:
                continue
            for r in rows:
                es, sha = (r.get("eval_suite") or "").strip(), (r.get("data_sha") or "").strip()
                if es and sha and not es.startswith(evalsuite.LEGACY_OFF_PAPER):
                    seen[(es, r.get("dataset"), (r.get("fold") or "").strip())].add(sha)
        return [f"{es}/{ds} fold {f}: {len(s)} different data_sha values across its inputs"
                for (es, ds, f), s in sorted(seen.items()) if len(s) > 1]

    # ------------------------------------------------------------ ydf package origin of run scripts and images
    def script_problems(self, path):
        """None if the script does not import ydf, else its problems (must construct ydf_runner.YdfRun)."""
        imp, wired = ydf_usage(open(path, errors="replace").read())
        if not imp:
            return None
        return [] if wired else ["imports ydf without ydf_runner.YdfRun (no fork-build check, no library stamps): "
                                 "build rows through params/ydf_runner.py"]

    def install_problems(self, path):
        """None if no pip install names ydf, else one problem per unmarked index install."""
        hits = index_ydf_installs(open(path, errors="replace").read())
        if not hits:
            return None
        return [f"line {n}: pip installs ydf from an index ({PIP_WARN}): {ln[:120]}" for n, ln, ok in hits if not ok]

    def install_files(self):
        """Dockerfiles and *.sh under INSTALL_ROOTS (results/ skipped) and under RUNS."""
        out = []
        for base, skip in [(os.path.join(self.root, r), "results") for r in INSTALL_ROOTS] + [
                (os.path.join(self.root, RUNS), None)]:
            for dp, dns, fns in os.walk(base):
                dns[:] = sorted(d for d in dns if d != skip and not d.startswith("."))
                out += [os.path.join(dp, f) for f in sorted(fns) if f.startswith("Dockerfile") or f.endswith(".sh")]
        return sorted(set(out))

    def generators(self):
        """make_*.py in GEN_DIRS, plus every .py under GEN_ROOTS whose source matches PAPER_MARK."""
        found = set()
        for g in GEN_DIRS:
            gd = os.path.join(self.root, g)
            found.update(os.path.join(gd, fn) for fn in (os.listdir(gd) if os.path.isdir(gd) else [])
                         if fn.startswith("make_") and fn.endswith(".py"))
        own = os.path.relpath(HERE, REPO)  # the gate's own dir names _body.tex in its checks
        for r in GEN_ROOTS:
            for dp, dns, fns in os.walk(os.path.join(self.root, r)):
                dns[:] = sorted(d for d in dns if d not in GEN_SKIP and self.rel(os.path.join(dp, d)) != own)
                for fn in fns:
                    p = os.path.join(dp, fn)
                    if fn.endswith(".py") and PAPER_MARK.search(open(p, errors="replace").read()):
                        found.add(p)
        return sorted(found)

    # ------------------------------------------------------------ run
    def items(self):
        """{repo-relative path: problems} for every checked item (empty list = passes)."""
        out, csvs = {}, set()
        for dp, dns, fns in os.walk(os.path.join(self.root, RUNS)):
            dns.sort()
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                if fn.endswith(".csv") and is_accuracy_csv(p, read_csv(p)[0]):
                    csvs.add(p)
                elif fn.endswith(".py") and (probs := self.script_problems(p)) is not None:
                    out[self.rel(p)] = probs
        for p in self.install_files():
            if (probs := self.install_problems(p)) is not None:
                out[self.rel(p)] = probs
        finputs, fprobs = self.float_inputs()
        for inp, lst in finputs.items():
            csvs.update(lst)
            out[self.rel(inp)] = fprobs[inp] + self.table_sha_problems(lst)
        for p in sorted(csvs):
            out[self.rel(p)] = self.csv_problems(p)
        for p in self.generators():  # a run-dir script can already hold ydf-import problems: keep both
            out[self.rel(p)] = out.get(self.rel(p), []) + self.generator_problems(p)
        out.update(self.dataset_list_pins())
        return out

    def dataset_list_pins(self):
        """Float READMEs: every --dataset_list pin in a recipe resolves (dataset_lists.json name@version)."""
        import dataset_lists
        out = {}
        for p in sorted(glob.glob(os.path.join(self.root, FLOATS, "**", "README.md"), recursive=True)):
            pins = [x.split("=", 1)[-1] for m in re.findall(r"--dataset_list[ =]([^\s`]+)", open(p).read())
                    for x in m.split(",") if x]
            if pins:
                probs = []
                for pin in dict.fromkeys(pins):
                    try:
                        dataset_lists.resolve(pin)
                    except ValueError as e:
                        probs.append(f"dataset list pin {pin}: {e}")
                out[self.rel(p)] = probs
        return out


def load_baseline(path):
    """{rel path: (sha16, reason)} from 'path  sha16  # reason' lines."""
    out = {}
    if os.path.exists(path):
        for ln in open(path):
            body, _, why = ln.partition("#")
            parts = body.split()
            if len(parts) == 2:
                out[parts[0]] = (parts[1], why.strip())
    return out


def evaluate(gate, baseline):
    """(problem lines, n items, n baselined)."""
    items, lines, n_base = gate.items(), [], 0
    for rel, probs in sorted(items.items()):
        if not probs:
            if rel in baseline:
                lines.append(f"GATE {rel}: baseline entry no longer applies (passes now), remove it from the baseline")
            continue
        if rel in baseline:
            sha = _sha16(os.path.join(gate.root, rel))
            if sha == baseline[rel][0]:
                n_base += 1
                continue
            lines.append(f"GATE {rel}: baselined file changed (sha {sha}, baseline {baseline[rel][0]}), problems:")
        lines += [f"GATE {rel}: {p}" for p in probs]
    lines += [f"GATE {rel}: baseline entry for a file the gate no longer sees, remove it"
              for rel in sorted(set(baseline) - set(items))]
    return lines, len(items), n_base


def require_inputs(paths, baseline_path=BASELINE):
    """Generator write gate (not wired in yet): exit 2 before a body is written from inputs the gate would refuse."""
    gate, base = Gate(), load_baseline(baseline_path)
    lines = [f"GATE {gate.rel(p)}: {q}" for p in paths
             if not (gate.rel(p) in base and _sha16(p) == base[gate.rel(p)][0]) for q in gate.csv_problems(p)]
    lines += [f"GATE inputs: {q}" for q in gate.table_sha_problems(paths)]
    shout(gate.loud)
    if lines:
        print("\n".join(lines) + f"\nSTOP output gate: {len(lines)} problem(s) in the generator's inputs", file=sys.stderr)
        sys.exit(2)


def shout(loud):
    """PIP YDF lines go to stdout and stderr, so neither a redirect nor a pipe hides them."""
    for ln in loud:
        print(ln, flush=True)
        print(ln, file=sys.stderr, flush=True)


def print_baseline(gate):
    for rel, probs in sorted(gate.items().items()):
        if probs:
            print(f"{rel}  {_sha16(os.path.join(gate.root, rel))}  # {probs[0]}"
                  + (f" (+{len(probs) - 1} more)" if len(probs) > 1 else ""))


def main(argv):
    if argv[1:2] == ["selftest"]:
        return selftest()
    if argv[1:2] == ["is-generator"]:
        gens = set(Gate().generators())  # basename match too: the hook cannot resolve a path after a `cd`
        names = {os.path.basename(g) for g in gens}
        return 0 if any(os.path.abspath(a) in gens or os.path.basename(a) in names for a in argv[2:]) else 1
    args = argv[1:]

    def opt(name, default=None):
        vals = [args[i + 1] for i, a in enumerate(args) if a == name and i + 1 < len(args)]
        return vals[-1] if vals else default
    known = {"--root", "--baseline", "--print-baseline"}
    unknown = [a for i, a in enumerate(args) if a.startswith("--") and a not in known]
    if unknown:
        sys.exit(f"output_gate.py: unknown flag(s) {unknown}\n{__doc__}")
    gate = Gate(opt("--root", REPO))
    if "--print-baseline" in args:
        print_baseline(gate)
        return 0
    lines, n, n_base = evaluate(gate, load_baseline(opt("--baseline", BASELINE)))
    shout(gate.loud)
    for w in gate.warnings:
        print(w, file=sys.stderr)
    for ln in lines:
        print(ln)
    state = "FAIL" if lines else "OK"
    pip = f", {len(gate.loud)} × {PIP_WARN} (top of output)" if gate.loud else ""
    print(f"{state} gate {gate.root}: {n} items checked, {n_base} baselined, {len(lines)} problems{pip}")
    return 1 if lines else 0


# ---------------------------------------------------------------- selftest
def selftest():
    """Synthetic repo tree: a good tree passes, each bad fixture gives its own GATE line."""
    import shutil
    import tempfile
    suite = "kdd28_cc18_fold0"
    spec = evalsuite.load_suite(suite)
    ds = sorted(spec["datasets"])[0]
    good_sha = evalsuite.expected_sha(spec, ds, 0)
    prof = params.load_profile("kdd28_ydf.cc18_spo")
    head = ["dataset", "fold", "test_auc", "profile", "trees", "seed", "eval_suite", "data_sha", "metric_impl"]
    good = [ds, "0", "0.9", "kdd28_ydf.cc18_spo", str(prof["trees"]), "1", suite, good_sha, spec["metric_impl"]]
    t = tempfile.mkdtemp()
    cases = []

    def put(rel, text):
        p = os.path.join(t, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(text)
        return p

    def table(rows, h=head):
        return ",".join(h) + "\n" + "".join(",".join(r) + "\n" for r in rows)

    def run(base=None):
        g = Gate(t)
        bl = os.path.join(t, "baseline.txt")
        open(bl, "w").write(base or "")
        lines, _, _ = evaluate(g, load_baseline(bl))
        return lines

    def build():
        shutil.rmtree(t, ignore_errors=True)
        put(f"{RUNS}/good/results.csv", table([good]))
        put(f"{RUNS}/good/derived/summary.csv", "dataset,test_auc\nx,1\n")  # derived: never gated
        put(f"{GEN_DIRS[0]}/make_paper_tables.py", "kdd28.add_profile_arg(ap, __file__)\nkdd28.check_frame(x)\n"
                                                    "kdd28.float_inputs('inputs.txt')\n")
    try:
        def has(mutate, text):
            build()
            mutate()
            return any(text in ln for ln in run())
        build()
        cases.append(("good tree passes", run(), []))
        bypass = "dataset,fold,arm,seed,test_auc\n" + f"{ds},0,spo_native,1,0.9\n"
        cases.append(("bypass CSV (no stamps) fails", has(lambda: put(f"{RUNS}/bad/results.csv", bypass),
                                                          "unstamped: no profile column"), True))
        cases.append(("wrong data_sha fails", has(lambda: put(f"{RUNS}/bad/results.csv", table(
            [good[:7] + ["0" * 16 + "+" + "1" * 16, good[8]]])), "data_sha="), True))
        cases.append(("profile drift fails", has(lambda: put(f"{RUNS}/bad/results.csv", table(
            [good[:4] + ["299"] + good[5:]])), "drift from profile"), True))
        cases.append(("empty profile on one row fails", has(lambda: put(f"{RUNS}/bad/results.csv", table(
            [good, good[:3] + [""] + good[4:]])), "rows have an empty profile"), True))
        cases.append(("two data_sha for one fold fails", has(lambda: put(f"{RUNS}/bad/results.csv", table(
            [good, good[:7] + [good_sha[:-1] + "0", good[8]]])), "different data_sha values"), True))
        cases.append(("other metric_impl fails", has(lambda: put(f"{RUNS}/bad/results.csv", table(
            [good[:8] + ["pandas_rank_auc"]])), "metric_impl=pandas_rank_auc"), True))
        cases.append(("legacy off-paper CSV fails", has(lambda: put(f"{RUNS}/off/results.csv", table(
            [good[:6] + ["off-paper:categorical screen", "", ""]])), "legacy off-paper stamp on 1 rows"), True))
        cases.append(("argv-check stub rows fail", has(lambda: put(f"{RUNS}/off/results.csv", table(
            [good[:6] + [evalsuite.STUB, "", ""]])), "argv-check stub stamp"), True))
        tab, lds = evalsuite.load_suite("kdd28_tabarena33"), "Diabetes130US"  # suite with legacy_data_sha
        lrow = lambda sha: table([[lds, "0"] + good[2:6] + ["kdd28_tabarena33", sha, tab["metric_impl"]]])
        cases.append(("legacy categorical-NaN fold rows fail", has(lambda: put(f"{RUNS}/leg/results.csv", lrow(
            tab["legacy_data_sha"][lds]["0"])), "1 rows on legacy folds"), True))
        build()
        put(f"{RUNS}/leg/results.csv", lrow(evalsuite.expected_sha(tab, lds, 0)))
        cases.append(("current-fold rows of a legacy dataset pass", run(), []))
        build()
        put(f"{RUNS}/der/results.csv", table([good[:6] + [suite + "~mean_label"] + good[7:]]))
        cases.append(("derived row (registered transform, source sha) passes", run(), []))
        cases.append(("derived row with an unregistered transform fails", has(lambda: put(f"{RUNS}/der/results.csv", table(
            [good[:6] + [suite + "~my_hack"] + good[7:]])), "transform my_hack is not registered"), True))
        cases.append(("derived row with a wrong source sha fails", has(lambda: put(f"{RUNS}/der/results.csv", table(
            [good[:6] + [suite + "~mean_label", "0" * 16 + "+" + "1" * 16, good[8]]])), "data_sha="), True))
        cases.append(("unregistered generator fails", has(lambda: put(f"{GEN_DIRS[1]}/make_x_fig.py", "pass\n"),
                                                          "not registered"), True))
        # paper writers outside GEN_DIRS are generators too, whatever their name
        def flagged(rel, src):
            build()
            put(rel, src)
            return any(ln.startswith(f"GATE {rel}: not registered") for ln in run())
        body = "open('tables/table_x_body.tex', 'w').write(t)\n"
        cases.append(("study-dir body writer fails", flagged("benchmarks/src/study/table_x.py", body), True))
        cases.append(("run-dir paper writer fails", flagged(
            f"{RUNS}/good/tab.py", "OUT = 'paper/distributed_spo_gbt_kdd27/tables'\n"), True))
        cases.append(("make_*.py that writes no paper output is not gated", flagged(
            "benchmarks/src/study/make_trunk_dataset.py", "print('rows')\n"), False))
        cases.append(("outdated/ body writer is not gated", flagged(
            "benchmarks/results/kdd28/outdated/old/make_t.py", body), False))
        build()
        put("benchmarks/src/study/make_trunk_dataset.py", "print('rows')\n")
        cases.append(("tree with a non-paper make_*.py passes", run(), []))
        # ydf package origin: run scripts, installs, ydfpy: rows
        unwired = "import numpy as np, pandas as pd, ydf\ndef cell():\n    return ydf.GradientBoostedTreesLearner\n"
        cases.append(("unwired `import ydf` run script fails", has(lambda: put(f"{RUNS}/r/run_cells.py", unwired),
                                                                  "imports ydf without ydf_runner.YdfRun"), True))
        cases.append(("`from ydf import` in a function fails", has(lambda: put(
            f"{RUNS}/r/run.py", "def f():\n    from ydf import Task\n"), "without ydf_runner"), True))
        build()
        put(f"{RUNS}/r/run_cells.py", "import ydf_runner\ndef cell():\n    import ydf\n    run = ydf_runner.YdfRun('p', 's', 'd')\n")
        put(f"{RUNS}/r/helper.py", "import ydf_runner\nprint(ydf_runner.auc([1], [1]))\n")  # no ydf import: not gated
        cases.append(("run script through YdfRun passes", run(), []))
        cases.append(("Dockerfile pip-installing ydf fails", has(lambda: put(
            "benchmarks/src/vb/Dockerfile", "FROM python:3.12\nRUN python3 -m pip install --no-cache-dir \\\n    ydf==0.16.1 pandas\n"),
            "pip installs ydf from an index"), True))
        cases.append(("run-dir setup.sh pip-installing ydf fails", has(lambda: put(
            f"{RUNS}/r/setup.sh", "pip install -q 'ydf' numpy\n"), "line 1: pip installs ydf"), True))
        build()
        put("benchmarks/src/vb/Dockerfile", "COPY --from=wheel /wheel/ydf-*.whl /tmp/\nRUN pip install /tmp/ydf-*.whl ydf_tools\n")
        put("benchmarks/src/up/setup.sh", "pip install ydf  # upstream-ydf-ok: upstream baseline arm\n")
        cases.append(("fork wheel path or marked upstream install passes", run(), []))
        yhead = head + ["library", "library_source", "library_so_sha"]
        yrow = good[:3] + ["ydfpy:" + good[3]] + good[4:]
        fork_src, pip_src = "fork:0123456789ab wheel:feedfacecafebeef", "PIP YDF: no fork build record matches (INSTALLER=pip)"
        build()
        put(f"{RUNS}/y/results.csv", table([yrow + ["ydf 0.16.1", fork_src, "ydf.so:00"]], yhead))
        cases.append(("ydfpy: row with a fork library_source passes", run(), []))
        cases.append(("ydfpy: rows without a library_source column fail", has(lambda: put(
            f"{RUNS}/y/results.csv", table([yrow])), "no library_source column"), True))
        cases.append(("ydfpy: row with an empty library_source fails", has(lambda: put(
            f"{RUNS}/y/results.csv", table([yrow + ["ydf 0.16.1", "", ""]], yhead)), "empty library_source"), True))
        cases.append(("pip origin on an on-paper suite fails", has(lambda: put(
            f"{RUNS}/y/results.csv", table([yrow + ["ydf 0.16.1", pip_src, ""]], yhead)),
            f"{PIP_WARN}: 1 ydfpy: rows on eval_suite ['{suite}']"), True))
        build()
        put(f"{RUNS}/y/results.csv", table([yrow + ["ydf 0.16.1", pip_src, ""]] * 2, yhead))
        open(os.path.join(t, "baseline.txt"), "w").write("")
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            rc = main(["output_gate.py", "--root", t, "--baseline", os.path.join(t, "baseline.txt")])
        first = out.getvalue().splitlines()[0]
        cases.append(("pip origin fails with a loud first line", (rc, first.startswith(PIP_WARN),
                      f"{RUNS}/y/results.csv: 2 of 2 rows" in first, err.getvalue().startswith(PIP_WARN)),
                      (1, True, True, True)))
        build()
        bad = put(f"{RUNS}/bad/results.csv", bypass)
        entry = f"{RUNS}/bad/results.csv  {_sha16(bad)}  # legacy\n"
        cases.append(("baselined legacy CSV passes", run(entry), []))
        put(f"{RUNS}/bad/results.csv", bypass + f"{ds},0,aa,1,0.8\n")
        cases.append(("changed baselined CSV fails", any("baselined file changed" in ln for ln in run(entry)), True))
        put(f"{RUNS}/bad/results.csv", table([good]))
        cases.append(("stale baseline entry fails", any("no longer applies" in ln for ln in run(entry)), True))
        put(f"{FLOATS}/accuracy/tab-x/inputs.txt", f"{RUNS}/good/results.csv\n{RUNS}/nope.csv\n")
        cases.append(("float input missing fails", any("nope.csv, which does not exist" in ln for ln in run()), True))
        put(f"{RUNS}/good2/results.csv", table([good[:7] + [good_sha[:-1] + "0", good[8]]]))
        put(f"{FLOATS}/accuracy/tab-x/inputs.txt", f"{RUNS}/good/results.csv\n{RUNS}/good2/results.csv\n")
        cases.append(("float mixing data_sha fails", any("across its inputs" in ln for ln in run()), True))
        good_p = os.path.join(t, RUNS, "good/results.csv")
        cases.append(("write gate passes good inputs", _captured(require_inputs, [good_p])[0], 0))
        byp = put(f"{RUNS}/bypass/results.csv", bypass)
        cases.append(("write gate stops on a bypass CSV", _captured(require_inputs, [good_p, byp])[0], 2))
        cases.append(("write gate stops on two data_sha", _captured(
            require_inputs, [good_p, os.path.join(t, RUNS, "good2/results.csv")])[0], 2))
    finally:
        shutil.rmtree(t, ignore_errors=True)
    bad = [c for c in cases if c[1] != c[2]]
    for n, got, want in cases:
        print(f"{'FAIL' if (n, got, want) in bad else 'PASS'} gate selftest {n}" + (f": {got} (want {want})" if got != want else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
