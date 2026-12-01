"""Allocators: scores -> per-worker replica rankings over each worker's candidates C_w (from the binary's dump)."""
import math

import placement as pl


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
