#!/usr/bin/env python3
"""Writes a column placement file for train_distributed_gbt --column_placement_file, plus <out>.manifest.json.

  make_placement.py --strategy column_correlation --owners_dump <dump.tsv> --train_csv <fold train> --out <file>
  make_placement.py --strategy prior_model_gain --owners_dump <dump.tsv> --train_csv <fold train> \\
      --model <model dir trained on that fold> --show_model <bazel-bin/.../show_model> [--first_trees T0] --out <file>
  make_placement.py --strategy prior_model_gain_strided|prior_model_gain_blocked --owners_dump <dump.tsv> \\
      --train_csv <fold train> --base_placement <prior_model_gain file of that fold, seed, W> --out <file>
  make_placement.py --strategy owner_dump_random --owners_dump <dump.tsv> --train_csv <fold train> --out <file>

The owners dump comes from the binary (--dump_column_placement, same data, W and seed as the target runs). The
file ranks every candidate C_w, the binary keeps the first lround(r * C_w): one file serves the whole r grid.
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import allocators  # noqa: E402
import placement as pl  # noqa: E402

STRATEGIES = {"prior_model_gain": "prior_model_gain", "column_correlation": "column_correlation",
              "prior_model_gain_strided": "base_placement_rank", "prior_model_gain_blocked": "base_placement_rank",
              "owner_dump_random": None}
ALLOCATORS = {"rank_by_score": allocators.rank_by_score, "strided": allocators.strided,
              "blocked_on_worker0": allocators.blocked_on_worker0, "dump_rankings": allocators.dump_rankings}
# Each strategy has exactly one allocator, so a file's rankings always are what its strategy label says.
ALLOCATOR_OF = {"prior_model_gain": "rank_by_score", "column_correlation": "rank_by_score",
                "prior_model_gain_strided": "strided", "prior_model_gain_blocked": "blocked_on_worker0",
                "owner_dump_random": "dump_rankings"}
# Allocators that replay the owners dump's rankings as the random arm's: the dump must be a random-path run's.
REPLAYS_DUMP = {"blocked_on_worker0", "dump_rankings"}


def _sha_dir(path):
    """sha256 per file of a model dir (sorted names)."""
    return {f: pl.sha256(os.path.join(path, f)) for f in sorted(os.listdir(path))
            if os.path.isfile(os.path.join(path, f))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    ap.add_argument("--allocator", default="", choices=[""] + sorted(ALLOCATORS),
                    help="optional, must be the strategy's own allocator (any other is refused)")
    ap.add_argument("--owners_dump", required=True, help="train_distributed_gbt --dump_column_placement output")
    ap.add_argument("--train_csv", required=True, help="the training fold (never the test fold)")
    ap.add_argument("--model", default="", help="prior_model_gain: prior model dir, trained on --train_csv")
    ap.add_argument("--show_model", default="", help="prior_model_gain: show_model binary built from this fork")
    ap.add_argument("--first_trees", type=int, default=0, help="prior_model_gain: only trees [0, T0) (0 = all)")
    ap.add_argument("--base_placement", default="", help="prior_model_gain_{strided,blocked}: the prior_model_gain "
                    "file of the same dataset, fold, seed and W (its manifest beside it)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.allocator and a.allocator != ALLOCATOR_OF[a.strategy]:
        ap.error(f"--allocator {a.allocator} does not belong to --strategy {a.strategy} "
                 f"(its allocator is {ALLOCATOR_OF[a.strategy]})")
    a.allocator = ALLOCATOR_OF[a.strategy]
    if (STRATEGIES[a.strategy] == "base_placement_rank") != bool(a.base_placement):
        ap.error("--base_placement is required with, and only with, " +
                 ", ".join(s for s, m in STRATEGIES.items() if m == "base_placement_rank"))
    if a.strategy == "prior_model_gain" and not (a.model and a.show_model):
        ap.error("--strategy prior_model_gain needs --model and --show_model")
    if a.strategy != "prior_model_gain" and (a.model or a.show_model or a.first_trees):
        ap.error(f"--model / --show_model / --first_trees have no effect with --strategy {a.strategy}")

    dump, numerical = pl.load_dump(a.owners_dump)
    ctx = argparse.Namespace(train_csv=a.train_csv, columns=numerical, model=a.model, show_model=a.show_model,
                             first_trees=a.first_trees, base_placement=a.base_placement, owners=dump.owners,
                             num_workers=dump.num_workers, owners_dump=a.owners_dump)
    scores = __import__(STRATEGIES[a.strategy]).score(ctx) if STRATEGIES[a.strategy] else {}
    placement = ALLOCATORS[a.allocator](scores, dump)
    comment = f"strategy={a.strategy} allocator={a.allocator} owners_dump_sha256={pl.sha256(a.owners_dump)}"
    sha = pl.write(a.out, placement, comment)
    inputs = {"owners_dump": {"path": os.path.abspath(a.owners_dump), "sha256": pl.sha256(a.owners_dump)},
              "train_csv": {"path": os.path.abspath(a.train_csv), "sha256": pl.sha256(a.train_csv)}}
    if a.allocator in REPLAYS_DUMP:
        inputs["owners_dump"]["source"] = allocators.random_source(dump)
    if a.strategy == "prior_model_gain":
        inputs["model"] = {"path": os.path.abspath(a.model), "sha256": _sha_dir(a.model)}
        inputs["show_model"] = {"path": os.path.abspath(a.show_model), "sha256": pl.sha256(a.show_model)}
    if a.base_placement:
        inputs["base_placement"] = {"path": os.path.abspath(a.base_placement), "sha256": pl.sha256(a.base_placement),
                                    "manifest_sha256": pl.sha256(a.base_placement + ".manifest.json")}
    manifest = {"strategy": a.strategy, "allocator": a.allocator, "params": {"first_trees": a.first_trees}
                if a.strategy == "prior_model_gain" else {}, "inputs": inputs,
                "num_workers": dump.num_workers, "num_candidates": {str(w): len(placement.rankings[w])
                                                                    for w in range(dump.num_workers)},
                "placement": {"path": os.path.abspath(a.out), "sha256": sha},
                "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(a.out + ".manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    print(f"wrote {a.out} (sha256 {sha}) and {a.out}.manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
