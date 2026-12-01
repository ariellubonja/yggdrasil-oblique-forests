"""Scorer base_placement_rank: the global ranking G of an existing prior_model_gain placement file, as scores -rank.
Every worker's ranking in such a file is G restricted to its C_w, so G is rebuilt by merging them and checked.
ctx: base_placement (file), train_csv, owners (the dump's), num_workers, columns."""
import json
import os

import placement as pl


def global_ranking(base):
    """G (best first) from a file whose rankings all restrict one total order. Unique merge or ValueError."""
    cols = sorted({c for r in base.rankings.values() for c in r})
    succ, indeg = {c: set() for c in cols}, {c: 0 for c in cols}
    for r in base.rankings.values():
        for a, b in zip(r, r[1:]):
            if b not in succ[a]:
                succ[a].add(b)
                indeg[b] += 1
    g, ready = [], [c for c in cols if indeg[c] == 0]
    while ready:
        if len(ready) > 1:
            raise ValueError(f"base placement does not fix one global order (ties at rank {len(g)}: {ready[:3]})")
        c = ready.pop()
        g.append(c)
        for b in succ[c]:
            indeg[b] -= 1
            if indeg[b] == 0:
                ready.append(b)
    if len(g) != len(cols):
        raise ValueError("base placement rankings contradict each other (cycle)")
    pos = {c: i for i, c in enumerate(g)}
    for w, r in base.rankings.items():
        if r != sorted(r, key=pos.get):
            raise ValueError(f"worker {w}'s base ranking is not G restricted to its candidates")
    return g


def score(ctx):
    base = pl.read(ctx.base_placement)
    man = json.load(open(ctx.base_placement + ".manifest.json"))
    if man.get("strategy") != "prior_model_gain" or man["placement"]["sha256"] != pl.sha256(ctx.base_placement):
        raise ValueError(f"{ctx.base_placement}: manifest is not a prior_model_gain manifest of this file")
    if man["inputs"]["train_csv"]["sha256"] != pl.sha256(ctx.train_csv):
        raise ValueError(f"{ctx.base_placement}: scored on another training fold than {ctx.train_csv}")
    if base.num_workers != ctx.num_workers or base.owners != ctx.owners:
        raise ValueError(f"{ctx.base_placement}: num_workers / owners differ from the owners dump")
    if man["inputs"]["owners_dump"]["sha256"] != pl.sha256(ctx.owners_dump):
        raise ValueError(f"{ctx.base_placement}: made from another owners dump than {os.path.basename(ctx.owners_dump)}")
    g = global_ranking(base)
    if sorted(g) != sorted(ctx.columns):
        raise ValueError("base placement ranks other columns than the owners dump")
    return {c: -float(i) for i, c in enumerate(g)}
