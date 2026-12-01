"""Column placement files (format: README.md): read, write, validate, sha256, owner dumps of train_distributed_gbt.

Owners and replica candidates always come from a binary dump (--dump_column_placement), never re-derived here.
Python 3 stdlib only.
"""
import hashlib
import os
import re

HEADER = "# column_placement v1"


class PlacementError(ValueError):
    pass


class Placement:
    """num_workers, owners {column: worker} ({} = no owner rows), rankings {worker: [column, ...]} in rank order."""

    def __init__(self, num_workers, owners=None, rankings=None, comments=()):
        self.num_workers, self.owners, self.rankings = num_workers, dict(owners or {}), dict(rankings or {})
        self.comments = list(comments)


def _int(s):
    """Plain decimal integers only, as the binary's SimpleAtoi (int() also takes "1_0" and " 7")."""
    if not re.fullmatch(r"-?[0-9]+", s):
        raise ValueError(f"{s!r} is not an integer")
    return int(s)


def _name(s):
    if not s:
        raise ValueError("empty column name")
    return s


def parse(text, where="<text>"):
    """Placement from file text. Checks the rules that need no dataspec (README.md "Validation")."""
    lines = text.split("\n")
    if lines[0].rstrip("\r") != HEADER:
        raise PlacementError(f"{where}:1: bad version line {lines[0]!r}, expected {HEADER!r}")
    num_workers, owners, ranked, seen, comments = None, {}, {}, set(), []
    for no, line in enumerate(lines[1:], 2):
        line = line.rstrip("\r")
        if not line:
            continue
        if line.startswith("#"):
            comments.append(line[1:].strip())
            continue
        f = line.split("\t")
        try:
            if f[0] == "num_workers" and len(f) == 2:
                if num_workers is not None:
                    raise PlacementError("duplicate num_workers row")
                num_workers = _int(f[1])
                if num_workers < 1:
                    raise PlacementError(f"num_workers {num_workers} < 1")
            elif f[0] == "owner" and len(f) == 3:
                if f[2] in owners:
                    raise PlacementError(f"duplicate owner of {f[2]!r}")
                owners[_name(f[2])] = _int(f[1])
            elif f[0] == "replica" and len(f) == 4:
                w, rank, col = _int(f[1]), _int(f[2]), _name(f[3])
                r = ranked.setdefault(w, {})
                if (w, col) in seen:
                    raise PlacementError(f"duplicate column {col!r} in worker {w}'s ranking")
                if rank in r:
                    raise PlacementError(f"worker {w} rank {rank} is duplicated")
                r[rank] = col
                seen.add((w, col))
            else:
                raise PlacementError("expected num_workers / owner / replica row")
        except ValueError as e:
            raise PlacementError(f"{where}:{no}: {line!r}: {e}") from None
    if num_workers is None:
        raise PlacementError(f"{where}: missing num_workers row")
    for w in list(owners.values()) + list(ranked):
        if not 0 <= w < num_workers:
            raise PlacementError(f"{where}: worker {w} out of range [0, {num_workers})")
    rankings = {}
    for w, r in ranked.items():
        if sorted(r) != list(range(len(r))):
            raise PlacementError(f"{where}: worker {w} ranks are not 0..{len(r) - 1}")
        rankings[w] = [r[i] for i in range(len(r))]
    return Placement(num_workers, owners, rankings, comments)


def read(path):
    with open(path) as f:
        return parse(f.read(), path)


def format_text(p, comment=""):
    for c in list(p.owners) + [c for r in p.rankings.values() for c in r]:
        if any(ch in c for ch in "\t\r\n"):
            raise PlacementError(f"column name {c!r} holds a tab or newline")
    out = [HEADER] + [f"# {line}" for line in comment.splitlines() if comment] + [f"num_workers\t{p.num_workers}"]
    out += [f"owner\t{w}\t{c}" for w in range(p.num_workers) for c in sorted(x for x, o in p.owners.items() if o == w)]
    out += [f"replica\t{w}\t{i}\t{c}" for w in sorted(p.rankings) for i, c in enumerate(p.rankings[w])]
    return "\n".join(out) + "\n"


def write(path, p, comment=""):
    """Writes the file (owners sorted by name per worker, rankings in order), returns its sha256."""
    validate(p)
    text = format_text(p, comment)
    parse(text, path)  # what we write must read back
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return sha256(path)


def rows(p):
    """Canonical content (comments and row order ignored, rank order kept): compares a file with a dump."""
    return (p.num_workers, tuple(sorted(p.owners.items())),
            tuple((w, tuple(p.rankings[w])) for w in sorted(p.rankings) if p.rankings[w]))


def validate(p, columns=None):
    """Structural checks; with `columns` (input feature names) also unknown names and owner coverage."""
    for w, r in p.rankings.items():
        if not 0 <= w < p.num_workers:
            raise PlacementError(f"worker {w} out of range [0, {p.num_workers})")
        if len(set(r)) != len(r):
            raise PlacementError(f"duplicate column in worker {w}'s ranking")
        own = [c for c in r if p.owners.get(c) == w]
        if own:
            raise PlacementError(f"worker {w} ranks columns it owns: {own[:5]}")
    if columns is not None:
        unknown = sorted((set(p.owners) | {c for r in p.rankings.values() for c in r}) - set(columns))
        if unknown:
            raise PlacementError(f"unknown columns: {unknown[:5]}")
        if p.owners and set(p.owners) != set(columns):
            raise PlacementError(f"owner rows miss columns: {sorted(set(columns) - set(p.owners))[:5]}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_dump(path):
    """A binary's --dump_column_placement: owners of every input feature and the full candidate ranking C_w of
    every worker (any source). Returns (placement, numerical columns = union of the C_w)."""
    p = read(path)
    if not p.owners:
        raise PlacementError(f"{path}: no owner rows: not a train_distributed_gbt dump")
    numerical = set(c for r in p.rankings.values() for c in r)
    if p.num_workers > 1:  # every numerical column is a candidate of some worker, so the union is complete
        for w in range(p.num_workers):
            want = numerical - {c for c, o in p.owners.items() if o == w}
            if set(p.rankings.get(w, [])) != want:
                raise PlacementError(f"{path}: worker {w}'s ranking is not its full candidate set: not a dump")
    return p, sorted(numerical)


def candidates(dump, worker):
    """C_w of the dump: the numerical input columns worker does not own (its dumped ranking, as a set)."""
    return sorted(dump.rankings.get(worker, []))
