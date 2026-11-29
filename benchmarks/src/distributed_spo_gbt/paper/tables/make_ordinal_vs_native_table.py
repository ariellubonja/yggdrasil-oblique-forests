#!/usr/bin/env python3
"""tab:ordinal-vs-native body (appendix tier): single-machine GBT test AUC (fold mean, seed 1) per categorical-handling
arm, AA-GBT and SPO-GBT side by side, on every SPAA-eval dataset with categorical columns (cat_columns.json of the run).
Inputs: the results.csv files and the cat_columns.json listed in the float's inputs.txt, rows of the EC2 driver's
cathandling table (fork harness, profile kdd28_hao). Dropped / mean-label rows are on registered fold transforms
(eval_suite kdd28_tabarena33~<transform>, eval_suites.json _generators). A (dataset, arm) with missing folds prints a gray
k/n placeholder (folds present / expected), the Mean row likewise counts complete datasets. Run from the repo root."""
import argparse
import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "params"))
import make_paper_tables as mpt  # noqa: E402  (ds_label: "Name (rows, cols, cat=X)", sources)
import params as kdd28  # noqa: E402  (profile + eval-suite checks)

ROOT = pathlib.Path(__file__).resolve().parents[5]
FLOAT = ROOT / "benchmarks/results/kdd28/floats/accuracy/tab-ordinal-vs-native"
OUT = ROOT / "paper/distributed_spo_gbt_kdd28/tables/table_ordinal_vs_native_body.tex"
ALLOWED = ["distacc_single_aa", "distacc_single_spo"]  # arms of the generator's profile the rows must match
SEED = 1
NFOLDS = {"TabArena": 5, "TabReD": 1}  # TabReD datasets are chronological: one holdout fold
# columns grouped by method, AA then SPO: (method header, [(arm or None for an em dash, family header)]).
# Native SPO = --- : SPO cannot split on CATEGORICAL columns
GROUPS = [("Dropped", [("aa_dropped", "AA"), ("spo_dropped", "SPO")]),
          ("Ordinal", [("aa_ordinal", "AA"), ("spo_ordinal", "SPO")]),
          ("Mean label", [("aa_meanlabel", "AA"), ("spo_meanlabel", "SPO")]),
          (r"\shortstack{Out-of-fold\\mean label}", [("aa_meanlabel_oof", "AA"), ("spo_meanlabel_oof", "SPO")]),
          ("Native", [("aa_native", "AA"), (None, "SPO")]),
          (r"\shortstack{SPO +\\AA-native CAT}", [("spo_native_cat", "SPO")])]
REF = "aa_native"  # every cell is colored against YDF's native AA categorical handling
ARMS = [a for _, g in GROUPS for a, _ in g if a]


def load(csvs, profile):
    """rc = 0 rows of seed SEED from the inputs' results.csv files, checked against the profile and the eval suite."""
    frames = []
    for p in csvs:
        df = pd.read_csv(p, keep_default_na=False, dtype=str)
        df = df[df.rc == "0"]
        kdd28.check_frame(df, profile, ALLOWED, str(p.relative_to(ROOT)))
        frames.append(df)
    r = pd.concat(frames, ignore_index=True)
    r = r[r.seed.astype(int) == SEED].astype({"fold": int, "test_auc": float})
    dup = r[r.duplicated(["dataset", "fold", "arm"], keep=False)]
    if len(dup):
        sys.exit(f"ERROR: duplicate cells {dup[['dataset', 'fold', 'arm']].values.tolist()}")
    if bad := set(r.arm) - set(ARMS):
        sys.exit(f"ERROR: unknown arms {sorted(bad)}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    kdd28.add_profile_arg(ap, __file__)
    args = ap.parse_args()
    ins = [pathlib.Path(p) for p in kdd28.float_inputs(FLOAT / "inputs.txt")]
    csvs, cat_json = [p for p in ins if p.name == "results.csv"], [p for p in ins if p.name == "cat_columns.json"]
    if len(cat_json) != 1 or not csvs:
        sys.exit(f"ERROR: {FLOAT / 'inputs.txt'} must list results.csv file(s) and exactly one cat_columns.json")

    sh = pd.read_csv(ROOT / mpt.SHAPES_CSV).drop_duplicates("dataset").set_index("dataset")
    mpt.SHAPES = {d: (int(r.rows), int(r.features)) for d, r in sh.iterrows()}
    ca = pd.read_csv(ROOT / mpt.CATS_CSV).set_index("dataset")
    mpt.CATS = {d: (int(r.categorical), int(r.features)) for d, r in ca.iterrows()}
    mpt.SHAPE_BELOW = True  # (rows, cols, cat) on a second gray line, as in tab:accuracy-hao-vs-ydf-params-distributed

    datasets = sorted(json.loads(cat_json[0].read_text()), key=str.lower)
    groups = mpt.sources(datasets)
    nf = {d: NFOLDS[src] for src, dss in groups for d in dss}  # KeyError = a benchmark without a fold count
    r = load(csvs, args.profile)
    src = ", ".join(str(p.relative_to(ROOT)) for p in csvs)
    if bad := set(r.dataset) - set(datasets):
        sys.exit(f"ERROR: datasets not in cat_columns.json: {sorted(bad)}")
    if len(bad := r[(r.fold < 0) | (r.fold >= r.dataset.map(nf))]):
        sys.exit(f"ERROR: fold out of range: {bad[['dataset', 'fold', 'arm']].values.tolist()}")

    f4 = lambda v: f"{v:.4f}".lstrip("0")  # noqa: E731
    ph = lambda k, n: r"\textcolor{black!35}{%d/%d}" % (k, n)  # noqa: E731
    means, cell = {}, {}
    for d in datasets:
        for a in ARMS:
            g = r[(r.dataset == d) & (r.arm == a)]
            if len(g) == nf[d]:
                means[d, a] = g.test_auc.mean()
                const = a.endswith("_dropped") and mpt.CATS[d][0] == mpt.CATS[d][1]  # every feature categorical: none left
                cell[d, a] = f4(means[d, a]) + (r"$^\dagger$" if const else "")
            else:
                cell[d, a] = ph(len(g), nf[d])

    # color vs AA Native (AUC delta in 1e-3, blue = better), bold = row best, as tab:accuracy-where-spo-outperforms-aa

    def paint(vals, txt):
        """vals: arm -> rounded value (complete cells only), txt: arm -> printed cell. Returns arm -> styled cell."""
        top = max(vals.values()) if vals else None
        out = {}
        for a in ARMS:
            if a not in vals:
                out[a] = txt[a]
                continue
            rv = vals.get(REF) if a != REF else None
            out[a] = (mpt._delta_color((vals[a] - rv) * 1e3) if rv is not None else "") + (
                r"\textbf{%s}" % txt[a] if vals[a] == top else txt[a])
        return out

    for d in datasets:
        styled = paint({a: round(means[d, a], 4) for a in ARMS if (d, a) in means}, {a: cell[d, a] for a in ARMS})
        cell.update({(d, a): v for a, v in styled.items()})
    full = {a: round(sum(means[d, a] for d in datasets) / len(datasets), 4)
            for a in ARMS if all((d, a) in means for d in datasets)}
    mtxt = {a: f4(full[a]) if a in full else ph(sum((d, a) in means for d in datasets), len(datasets)) for a in ARMS}
    mstyled = paint(full, mtxt)

    def mean_cell(a):
        return mstyled[a]

    cols = [a for _, g in GROUPS for a, _ in g]
    nc = len(cols) + 1
    row = lambda name, f: name + " & " + " & ".join("---" if a is None else f(a) for a in cols) + r" \\"  # noqa: E731
    # no @{} after the last column: colortbl paints its full width plus \tabcolsep, the rules must reach that far
    spec = "@{}l" + r"@{\hspace{10pt}}".join("r" * len(g) for _, g in GROUPS)
    starts = [2 + sum(len(g) for _, g in GROUPS[:i]) for i in range(len(GROUPS))]
    top = " & ".join(r"\multicolumn{%d}{c}{%s}" % (len(g), h) for h, g in GROUPS)
    rules = "".join(r"\cmidrule(lr){%d-%d}" % (s0, s0 + len(g) - 1) for s0, (_, g) in zip(starts, GROUPS) if len(g) > 1)
    lines = [r"% auto-generated by benchmarks/src/distributed_spo_gbt/paper/tables/make_ordinal_vs_native_table.py -- regenerate, do not hand-edit",
             f"% source: {src} (seed {SEED})",
             r"% gray k/n: folds present / expected, not yet complete (Mean row: complete datasets / all). dagger: no feature left"
             r" after dropping categoricals, AUC .5. --- = SPO has no native categorical splits",
             r"% color: AUC minus AA Native (blue better, red worse, full at 0.015), bold = row best",
             r"\begin{tabular}{%s}" % spec, r"\toprule",
             " & " + top + r" \\", rules,
             "Dataset & " + " & ".join(f for _, g in GROUPS for _, f in g) + r" \\", r"\midrule"]
    for s, dss in groups:  # by benchmark
        lines.append(mpt.source_row(s, nc))
        lines += [row(mpt.ds_label(d), lambda a, d=d: cell[d, a]) for d in dss]
    lines += [r"\midrule", row("Mean", mean_cell), r"\bottomrule", r"\end{tabular}"]
    text = kdd28.add_setup("\n".join(lines) + "\n", kdd28.setup_line(args.profile, ALLOWED))
    pathlib.Path(args.out).write_text(text)
    print(f"{args.out}: {len(means)}/{len(datasets) * len(ARMS)} (dataset, arm) cells complete, from {src}")


if __name__ == "__main__":
    main()
