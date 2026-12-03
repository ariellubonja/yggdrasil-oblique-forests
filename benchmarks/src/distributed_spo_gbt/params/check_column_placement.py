#!/usr/bin/env python3
"""Column placement file checks through train_distributed_gbt (in-process workers, one small dataset, one seed).

  check_column_placement.py --bin <train_distributed_gbt> --out <dir> [--train_csv .. --test_csv .. --label ..]

1. Round trip: random W=4 r=0.3 + --dump_column_placement, rerun from the dump at r = 0.3, 0.05, 1.0: models identical
   to the random runs at the same r (one file serves the r grid, prefixes nest).
2. Owners: the r = 0 dump fed back (owner rows) == plain r = 0. A rotated owner assignment trains, its dump == input.
3. Zero-owner worker: every column on workers 0..W-2, at r = 0 and r = 0.3.
4. Each loader / config validation error exits non-zero with its message.
5. make_placement.py with both scorers on the r = 0 dump: the binary accepts the file and trains. Same for the
   strided / blocked files built from it, and owner_dump_random (the dump replayed) == random at r = 0.3.
   make_placement.py refuses another strategy's allocator and a dump that is not a random-path run's.
Exit 0 when every check passes, 1 otherwise. Models compare with benchmarks/src/compare_models.sh.
"""
import argparse
import math
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(HERE, "..", "colrep_strategies"))
import placement as pl  # noqa: E402

QSAR = os.path.join(REPO, "benchmarks/data/cc18_binary_csv/task_9957_qsar-biodeg/repeat0_fold0_sample0_{}.csv")
W = 4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=os.path.join(REPO, "bazel-bin/examples/train_distributed_gbt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_csv", default=QSAR.format("train"))
    ap.add_argument("--test_csv", default=QSAR.format("test"))
    ap.add_argument("--label", default="Class")
    ap.add_argument("--non_numerical_column", default="V24", help="a BOOLEAN column without --force_numerical_features")
    ap.add_argument("--trees", type=int, default=20)
    ap.add_argument("--show_model", default=os.path.join(REPO, "bazel-bin/yggdrasil_decision_forests/cli/show_model"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    results = []

    def run(tag, *extra, force_numerical=True, split="SPARSE_OBLIQUE"):
        model = os.path.join(a.out, "models", tag)
        argv = [a.bin, "--alsologtostderr", "--train_csv", a.train_csv, "--test_csv", a.test_csv, "--label", a.label,
                "--num_workers", str(W), "--num_threads", "2", "--num_trees", str(a.trees), "--split_axis", split,
                "--seed", "1", "--worker_logs=false", "--work_dir", os.path.join(a.out, "work", tag),
                "--model_out_dir", model] + (["--force_numerical_features"] if force_numerical else [])
        if split == "SPARSE_OBLIQUE":
            argv += ["--sparse_oblique_num_projections_exponent", "1", "--sparse_oblique_max_num_projections", "1000",
                     "--sparse_oblique_projection_density_factor", "1.5", "--sparse_oblique_weights", "BINARY"]
        argv += list(extra)
        log = os.path.join(a.out, "logs", tag + ".log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "w") as f:
            f.write("# " + " ".join(argv) + "\n")
            f.flush()
            rc = subprocess.call(argv, stdout=f, stderr=subprocess.STDOUT)
        return rc, model, open(log, errors="replace").read()

    def same(m1, m2):
        return subprocess.call([os.path.join(REPO, "benchmarks/src/compare_models.sh"), m1, m2],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0

    def record(name, ok, detail=""):
        results.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)

    def path(name):
        return os.path.join(a.out, "placements", name)

    os.makedirs(path(""), exist_ok=True)
    # ---- 1. round trip and nesting
    dump = path("random_w4_r0.30.tsv")
    rc, m_rand30, _ = run("random_r0.30", "--column_replication", "0.3", "--dump_column_placement", dump)
    record("random r=0.3 + dump trains", rc == 0 and os.path.exists(dump), dump)
    rc, m_plain30, _ = run("random_r0.30_nodump", "--column_replication", "0.3")
    record("dump does not change the random model (r=0.3)", rc == 0 and same(m_rand30, m_plain30))
    full, logs = pl.read(dump).rankings, {}
    for r in ("0.3", "0.05", "0.35", "1.0"):  # 0.35: float32 r rounds to 10 of 30, a double r to 11
        m_r = m_rand30 if r == "0.3" else run(f"random_r{r}", "--column_replication", r)[1]
        redump = path(f"file_w4_r{r}_redump.tsv")
        rc, m_f, log = run(f"file_r{r}", "--column_replication", r, "--column_placement_file", dump,
                           "--dump_column_placement", redump)
        record(f"file r={r} == random r={r}", rc == 0 and same(m_r, m_f), m_f)
        record(f"file r={r} dump == input rows", rc == 0 and pl.rows(pl.read(redump)) == pl.rows(pl.read(dump)))
        # Oracle: C++ lround of float32(r) * C_w (the proto field is a float), C_w = the dumped full ranking.
        r32 = struct.unpack("f", struct.pack("f", float(r)))[0]
        want = {w: math.floor(r32 * len(full[w]) + 0.5) for w in range(W)}
        got = {int(w): int(n) for w, n in re.findall(r"worker (\d+): \d+ owned \+ (\d+) replicated", log)}
        record(f"file r={r} replica counts == lround(float32 r * C_w)", got == want, f"{got} want {want}")
    # ---- 2. owners
    dump0 = path("random_w4_r0.tsv")
    rc, m0, _ = run("random_r0", "--dump_column_placement", dump0)
    record("random r=0 + dump trains", rc == 0 and os.path.exists(dump0), dump0)
    rc, m0f, _ = run("owners_r0", "--column_placement_file", dump0)
    record("owner rows of the r=0 dump == plain r=0", rc == 0 and same(m0, m0f), m0f)
    base = pl.read(dump0)
    cols = sorted(base.owners)
    rot = pl.Placement(W, {c: (w + 1) % W for c, w in base.owners.items()}, {})
    rot.rankings = {w: sorted(c for c in cols if rot.owners[c] != w) for w in range(W)}  # by name, all non-owned
    pl.write(path("rotated_owners_w4.tsv"), rot, comment="owners rotated by one worker, rankings by name")
    for r in ("0", "0.3"):
        redump = path(f"rotated_owners_r{r}_redump.tsv")
        rc, m_rot, log = run(f"rotated_owners_r{r}", "--column_replication", r, "--column_placement_file",
                             path("rotated_owners_w4.tsv"), "--dump_column_placement", redump)
        ok = rc == 0 and pl.rows(pl.read(redump)) == pl.rows(rot)
        record(f"rotated owners r={r} train, dump == input", ok, m_rot)
        if r == "0":
            record("rotated owners r=0 model differs from round-robin r=0", rc == 0 and not same(m0, m_rot))
    # ---- 3. zero-owner worker
    zero = pl.Placement(W, {c: i % (W - 1) for i, c in enumerate(cols)}, {})
    zero.rankings = {w: sorted(c for c in cols if zero.owners[c] != w) for w in range(W)}
    pl.write(path("zero_owner_worker3.tsv"), zero, comment="worker 3 owns no column")
    for r in ("0", "0.3"):
        rc, _, log = run(f"zero_owner_r{r}", "--column_replication", r, "--column_placement_file",
                         path("zero_owner_worker3.tsv"))
        record(f"worker owning zero columns trains (r={r})", rc == 0 and "Accuracy:" in log,
               f"rc={rc} " + next((l for l in log.splitlines() if "worker 3:" in l), "").strip())
    # ---- 5. make_placement.py end to end: both scorers on the r = 0 dump, file accepted, model trained
    mk = os.path.join(HERE, "..", "colrep_strategies", "make_placement.py")
    for strat, extra in (("column_correlation", []),
                         ("prior_model_gain", ["--model", m0, "--show_model", a.show_model, "--first_trees", "10"])):
        out = path(f"{strat}_w4.tsv")
        rc = subprocess.call([sys.executable, mk, "--strategy", strat, "--owners_dump", dump0, "--train_csv",
                              a.train_csv, "--out", out] + extra)
        ok = rc == 0 and os.path.exists(out + ".manifest.json")
        record(f"make_placement {strat} writes file + manifest", ok, out)
        rc, m_s, log = run(f"strategy_{strat}_r0.3", "--column_replication", "0.3", "--column_placement_file", out)
        sha = pl.sha256(out) if ok else "?"
        record(f"strategy {strat} r=0.3 accepted and trains", rc == 0 and "Accuracy:" in log and
               f"column_placement={sha}" in log, m_s)
    # Strategies built from that prior_model_gain file; owner_dump_random replays the dump and must equal random
    for strat in ("prior_model_gain_strided", "prior_model_gain_blocked", "owner_dump_random"):
        out = path(f"{strat}_w4.tsv")
        extra = [] if strat == "owner_dump_random" else ["--base_placement", path("prior_model_gain_w4.tsv")]
        rc = subprocess.call([sys.executable, mk, "--strategy", strat, "--owners_dump", dump0, "--train_csv",
                              a.train_csv, "--out", out] + extra)
        ok = rc == 0 and os.path.exists(out + ".manifest.json")
        record(f"make_placement {strat} writes file + manifest", ok, out)
        rc, m_s, log = run(f"strategy_{strat}_r0.3", "--column_replication", "0.3", "--column_placement_file", out)
        record(f"strategy {strat} r=0.3 accepted and trains", rc == 0 and "Accuracy:" in log and
               f"column_placement={pl.sha256(out) if ok else '?'}" in log, m_s)
        if strat == "owner_dump_random":
            record("owner_dump_random r=0.3 == random r=0.3", rc == 0 and same(m_plain30, m_s), m_s)
    # Refusals: another strategy's allocator, and a dump that is not a random-path run's
    out = path("refused_allocator_w4.tsv")
    rc = subprocess.call([sys.executable, mk, "--strategy", "prior_model_gain_strided", "--allocator", "rank_by_score",
                          "--owners_dump", dump0, "--train_csv", a.train_csv, "--out", out, "--base_placement",
                          path("prior_model_gain_w4.tsv")], stderr=subprocess.DEVNULL)
    record("make_placement refuses another strategy's allocator", rc != 0 and not os.path.exists(out))
    file_dump = path("dump_of_a_file_run_w4.tsv")
    with open(file_dump, "w") as f:
        f.write(re.sub(r"# source: random seed=-?\d+", "# source: placement file", open(dump0).read(), count=1))
    for strat in ("owner_dump_random", "prior_model_gain_blocked"):
        out = path(f"refused_dump_{strat}_w4.tsv")
        extra = [] if strat == "owner_dump_random" else ["--base_placement", path("prior_model_gain_w4.tsv")]
        rc = subprocess.call([sys.executable, mk, "--strategy", strat, "--owners_dump", file_dump, "--train_csv",
                              a.train_csv, "--out", out] + extra, stderr=subprocess.DEVNULL)
        record(f"make_placement {strat} refuses a dump that is not a random-path run's",
               rc != 0 and not os.path.exists(out))
    # ---- 4. validation errors: (case, file text or None, extra flags, expected message, force_numerical)
    text = open(dump).read()
    rows = text.splitlines()
    owner0 = next(r.split("\t")[2] for r in rows if r.startswith("owner\t0\t"))
    rep0 = [r for r in rows if r.startswith("replica\t0\t")]

    def edit(old, new):
        assert old in text, old
        return text.replace(old, new, 1)

    def drop_rows(pred):
        return "\n".join(r for r in rows if not pred(r)) + "\n"

    first_owner = next(r for r in rows if r.startswith("owner\t"))
    nn = a.non_numerical_column
    cases = [
        ("bad version line", text.replace(pl.HEADER, "# column_placement v2", 1), [], "bad version line"),
        ("unknown column name", edit(rep0[0], "replica\t0\t0\tno_such_column"), [], "unknown column"),
        ("worker out of range", edit(rep0[0], rep0[0].replace("replica\t0\t", "replica\t9\t", 1)), [], "out of range"),
        ("replica column not NUMERICAL", edit(rep0[0], f"replica\t0\t0\t{nn}"), ["--nf"], "only NUMERICAL"),
        ("duplicate column in a ranking", edit(rep0[1], rep0[1].rsplit("\t", 1)[0] + "\t" + rep0[0].rsplit("\t", 1)[1]),
         [], "duplicate column"),
        ("worker ranks a column it owns", edit(rep0[0], f"replica\t0\t0\t{owner0}"), [], "which it owns"),
        ("ranking shorter than the prefix", drop_rows(lambda r: r in rep0[-3:]), ["--column_replication", "1.0"],
         "needs lround"),
        ("duplicate rank", edit(rep0[1], rep0[1].replace("\t1\t", "\t0\t", 1)), [], "is duplicated"),
        ("rank gap", drop_rows(lambda r: r == rep0[1]), [], "skips rank"),
        ("duplicate owner", text + first_owner.replace("owner\t0\t", "owner\t1\t", 1) + "\n", [], "duplicate owner"),
        ("missing owner", drop_rows(lambda r: r == first_owner), [], "has no owner"),
        ("num_workers mismatch", edit(f"num_workers\t{W}", "num_workers\t8"), [], "file is for 8 workers"),
        ("missing num_workers row", drop_rows(lambda r: r.startswith("num_workers")), [], "missing num_workers"),
        ("unknown row kind", text + "replicas\t0\tV1\n", [], "expected \"num_workers"),
        ("no owner rows and r = 0", drop_rows(lambda r: r.startswith("owner")), ["--column_replication", "0"],
         "would have no effect"),
        ("with ship_foreign_columns", text, ["--column_replication", "0", "--sparse_oblique_ship_columns"],
         "ship_foreign_columns cannot be combined"),
        ("split type not sparse oblique", text, ["--axis"], "flags have no effect"),
        ("unreadable placement file", None, [], "--column_placement_file"),
    ]
    table = []
    for name, body, flags, want in cases:
        tag = "err_" + "".join(ch if ch.isalnum() else "_" for ch in name)
        f = path(tag + ".tsv")
        if body is not None:
            with open(f, "w") as fh:
                fh.write(body)
        extra = [x for x in flags if x not in ("--nf", "--axis")]
        if "--column_replication" not in extra and "--axis" not in flags:
            extra = ["--column_replication", "0.3"] + extra
        rc, _, log = run(tag, "--column_placement_file", f if body is not None else f + ".missing", *extra,
                         force_numerical="--nf" not in flags, split="AXIS_ALIGNED" if "--axis" in flags else "SPARSE_OBLIQUE")
        msg = next((l for l in log.splitlines() if want in l and not l.startswith("# ")), "")
        msg = msg.split("Bad StatusOr access: ", 1)[-1].split("] ", 1)[-1].strip()[:240]
        ok = rc != 0 and bool(msg)
        table.append((name, rc, msg))
        record(f"error: {name}", ok, f"rc={rc} {msg}")
    with open(os.path.join(a.out, "validation_errors.tsv"), "w") as fh:
        fh.write("case\trc\tmessage\n" + "".join(f"{n}\t{rc}\t{m}\n" for n, rc, m in table))
    bad = [n for n, ok, _ in results if not ok]
    print(f"\nCOLUMN PLACEMENT CHECKS: {len(results) - len(bad)}/{len(results)} pass"
          + (f", FAILED: {'; '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
