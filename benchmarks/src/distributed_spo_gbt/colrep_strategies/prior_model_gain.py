"""Scorer prior_model_gain: per column, sum over a prior model's splits of gain (s * n) / #split columns.
Port of colgain + dump_splits.py (ariel_notes/results/2026-11-23_informative_columns_*). Prior model: same training
fold only. ctx: model, show_model (binary), first_trees (0 = all, else trees [0, T0)), columns."""
import re
import subprocess

NAME = re.compile(r'"([^"]+)"x')  # oblique terms: "col"x<weight>
AXIS = re.compile(r'─?\s*"([^"]+)"\s*(?:>=|in |is )')  # axis-aligned condition: "col">=thr
STAT = re.compile(r'\[s:([\d.e+-]+) n:(\d+)')


def splits(model, show_model):
    """[(tree, (columns...), gain)] of every split of a saved model."""
    txt = subprocess.run([show_model, f"--model={model}", "--full_definition"], capture_output=True, text=True,
                         check=True).stdout
    out, tree = [], -1
    for line in txt.splitlines():
        if line.startswith("Tree #"):
            tree += 1
            continue
        s = STAT.search(line)
        if tree >= 0 and not s and "[s:" in line:
            raise ValueError(f"split with unparsable stats (nan/inf score?): {line.strip()[:120]}")
        if tree < 0 or not s:
            continue
        names = NAME.findall(line) or AXIS.findall(line)
        if not names:
            raise ValueError(f"split without a parsable column: {line.strip()[:120]}")
        out.append((tree, tuple(sorted(set(names))), float(s.group(1)) * int(s.group(2))))
    if tree < 0:
        raise ValueError(f"{model}: show_model printed no trees")
    return out


def score(ctx):
    gain = {c: 0.0 for c in ctx.columns}
    t0 = getattr(ctx, "first_trees", 0) or 0
    for tree, cols, g in splits(ctx.model, ctx.show_model):
        if t0 and tree >= t0:
            continue
        for c in cols:
            if c in gain:  # a split column outside ctx.columns (non-numerical) earns nothing here
                gain[c] += g / len(cols)
    return gain
