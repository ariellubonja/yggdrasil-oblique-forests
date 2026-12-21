"""Shared helpers for the loop-fusion microbenchmark analysis (pure python, no numpy)."""
from __future__ import annotations

import csv
import math
import random
import re
from collections import defaultdict


def read_csv(paths):
    rows = []
    for p in paths if isinstance(paths, (list, tuple)) else [paths]:
        with open(p, newline="") as f:  # '#' lines are metadata (nodewise chrono header)
            rows.extend(csv.DictReader(line for line in f if not line.startswith("#")))
    return rows


def sqrt2_bin(n: float) -> int:
    """Bank bin: floor(2 log2 n), as BinOf in loop_fusion_microbench.cc."""
    return int(math.floor(2.0 * math.log2(n) + 1e-9)) if n >= 1 else -1


def sqrt2_lo(b: int) -> float:
    return 2.0 ** (b / 2.0)


def sqrt2_hi(b: int) -> float:
    return 2.0 ** ((b + 1) / 2.0)


def octave_bin(n: float) -> int:
    return int(math.floor(math.log2(n) + 1e-9)) if n >= 1 else -1


def median(v):
    s = sorted(v)
    if not s:
        return float("nan")
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def node_hist_per_tree(paths):
    """{sqrt2 bin: mean node count per tree} from node_hist CSVs (tree,is_leaf,num_examples,count)."""
    counts = defaultdict(float)
    trees = set()
    for p in paths if isinstance(paths, (list, tuple)) else [paths]:
        for r in read_csv(p):
            trees.add((p, r["tree"]))
            counts[sqrt2_bin(int(r["num_examples"]))] += float(r["count"])
    nt = max(1, len(trees))
    return {b: c / nt for b, c in counts.items()}, nt


_PER_DEPTH = re.compile(
    r"thread\s+(0x[0-9a-fA-F]+|\d+)\s+tree\s+(\d+)\s+depth\s+(\d+)\s+nodes\s+(\d+)\s+samples\s+(\d+)([^\n]*)")
_PAIR = re.compile(r"([A-Za-z_]\w*)\s+(-?[0-9.eE+-]+)s")
_TRAIN = re.compile(r"(?:random_forest|gradient_boosted_trees)\.cc Training block took:\s*([0-9.eE+-]+)\s*s")


def parse_chrono_log(path, per_tree=False):
    """Sums of every coarse chrono token over all (thread, tree, depth) lines and the tree count.
    per_tree=True also returns {tree: {token: seconds}}."""
    tot = defaultdict(float)
    tree_tot = defaultdict(lambda: defaultdict(float))
    with open(path, errors="replace") as f:
        text = f.read()
    for m in _PER_DEPTH.finditer(text):
        t = int(m.group(2))
        for tok, val in _PAIR.findall(m.group(6)):
            tot[tok] += float(val)
            tree_tot[t][tok] += float(val)
    if not tree_tot:
        raise ValueError(f"no per-depth chrono lines in {path}")
    if per_tree:
        return dict(tot), len(tree_tot), {t: dict(v) for t, v in tree_tot.items()}
    return dict(tot), len(tree_tot)


def parse_train_block(path):
    with open(path, errors="replace") as f:
        m = _TRAIN.search(f.read())
    if not m:
        raise ValueError(f"no 'Training block took' line in {path}")
    return float(m.group(1))


def bootstrap(fn, groups, reps=1000, seed=1):
    """Percentile CI of fn(resampled groups). groups: list of lists, each resampled with replacement."""
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        vals.append(fn([[g[rng.randrange(len(g))] for _ in g] if g else [] for g in groups]))
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]
