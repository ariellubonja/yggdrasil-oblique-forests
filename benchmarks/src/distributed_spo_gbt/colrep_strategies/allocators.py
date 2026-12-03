"""Allocators: scores -> per-worker replica rankings over each worker's candidates C_w (from the binary's dump)."""
import math
import re

import placement as pl


def random_source(dump):
    """"random seed=N" from the dump's source line. ValueError unless the dump is a random-path run's: only then
    are its rankings the random arm's draws."""
    src = [c for c in dump.comments if c.startswith("source:")]
    if len(src) != 1 or not re.fullmatch(r"source: random seed=-?[0-9]+", src[0]):
        raise ValueError(f"owners dump is not from a random-path run (source line: {src[0] if src else 'none'})")
    return src[0][len("source: "):]


def rank_by_score(scores, dump):
    """Per worker, its C_w sorted by score descending, ties by column name. Ranks all of C_w, so the binary's
    lround(r * C_w) prefix serves every r. Owners are the dump's (unchanged)."""
    out = pl.Placement(dump.num_workers, owners=dump.owners)
    for w in range(dump.num_workers):
        cand = pl.candidates(dump, w)
        missing = [c for c in cand if c not in scores]
        if missing:
            raise ValueError(f"scorer gave no score to {len(missing)} candidates of worker {w}: {missing[:5]}")
        bad = [c for c in cand if not math.isfinite(scores[c])]
        if bad:
            raise ValueError(f"non-finite score for {len(bad)} candidates of worker {w}: {bad[:5]}")
        out.rankings[w] = sorted(cand, key=lambda c: (-scores[c], c))
    return out


def strided(scores, dump):
    """G = all columns by score. Worker w ranks G[w], G[w+W], G[w+2W], ... (minus its own) first, then the rest of
    C_w in G order: each top column sits on about one worker besides its owner."""
    by_score = rank_by_score(scores, dump)
    g = sorted(scores, key=lambda c: (-scores[c], c))
    out = pl.Placement(dump.num_workers, owners=dump.owners)
    for w in range(dump.num_workers):
        cand = set(pl.candidates(dump, w))
        first = [c for c in g[w::dump.num_workers] if c in cand]
        taken = set(first)
        out.rankings[w] = first + [c for c in by_score.rankings[w] if c not in taken]
    return out


def blocked_on_worker0(scores, dump):
    """Worker 0 ranks by score (the base strategy's ranking), workers 1..W-1 keep the dump's (random path) ranking:
    the top columns are held together on one worker."""
    random_source(dump)
    out = pl.Placement(dump.num_workers, owners=dump.owners)
    out.rankings = {w: list(dump.rankings.get(w, [])) for w in range(dump.num_workers)}
    out.rankings[0] = rank_by_score(scores, dump).rankings[0]
    return out


def dump_rankings(scores, dump):
    """Every worker keeps the dump's ranking (control: a random-path dump replayed through a file)."""
    random_source(dump)
    out = pl.Placement(dump.num_workers, owners=dump.owners)
    out.rankings = {w: list(dump.rankings.get(w, [])) for w in range(dump.num_workers)}
    return out
