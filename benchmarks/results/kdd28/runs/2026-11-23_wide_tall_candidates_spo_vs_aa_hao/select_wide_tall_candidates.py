#!/usr/bin/env python3
# Rule F of select_spo_clearly_beats_aa.py on the wide-and-tall candidates (kdd28_hao SPO vs kdd28_ydf AA), trimmed copy of
# runs/2026-11-30_beyondarena_candidates_spo_vs_aa_hao/select_beyondarena_candidates.py. BH (a) over the new rows only,
# (b) pooled with the kdd28_hao rows of the float's spo_clearly_beats_aa_per_dataset.csv. Also writes derived/what_changed.csv
# from the fold builds' meta.json (--meta <dir of <dataset>/folds/<dataset>/meta.json>). Reads results only. Run from the repo root.
import argparse, csv, glob, json, math, os, statistics as st
from scipy import stats

H = os.path.dirname(os.path.abspath(__file__))
OLD = "benchmarks/results/kdd28/floats/accuracy/tab-accuracy-hao-vs-ydf-params-single-machine/derived/spo_clearly_beats_aa_per_dataset.csv"
AUC_FLOOR, REG_FLOOR = 0.005, 0.01
read = lambda p: list(csv.DictReader(open(p, newline="")))  # noqa: E731


def tstats(x):  # copied from select_spo_clearly_beats_aa.py: mean, sd, t, one-sided p (H1 mean > 0)
    n = len(x); m = st.mean(x)
    if n < 2: return m, None, None, None
    sd = st.stdev(x); se = sd / math.sqrt(n)
    if se == 0 and m == 0: return m, sd, 0.0, 1.0
    t = m / se if se > 0 else math.copysign(math.inf, m)
    return m, sd, t, float(stats.t.sf(t, n - 1))


def bh(items, q=0.05):  # items: [(p, key)], same step-up as select_spo_clearly_beats_aa.py
    ps = sorted(((p, k) for p, k in items if p is not None), key=lambda x: x[0]); n = len(ps)  # p ties: keys differ in type
    kmax = max([i + 1 for i, (p, _) in enumerate(ps) if p <= q * (i + 1) / n], default=0)
    return {k for _, k in ps[:kmax]}, n, (ps[kmax - 1][0] if kmax else None)


def load(table, arm, metric, prof):
    out, sha = {}, {}
    for p in glob.glob(f"{H}/cells/{prof}/seed*/*/{table}/results.csv"):
        for r in read(p):
            if r["rc"] == "0" and r["arm"] == arm:
                out.setdefault(r["dataset"], {}).setdefault(int(r["seed"]), {})[r["fold"]] = float(r[metric])
                sha[r["dataset"], r["fold"]] = r["data_sha"]
    return out, sha


ap = argparse.ArgumentParser()
ap.add_argument("--meta", help="fold build root with <dataset>/folds/<dataset>/meta.json (rewrites derived/what_changed.csv)")
a = ap.parse_args()
rows = []
for table, metric in (("distacc_stamped", "test_auc"), ("reg", "test_rmse")):
    spo, sha_s = load(table, "single:SPO", metric, "kdd28_hao")
    aa, sha_a = load(table, "single:AA", metric, "kdd28_ydf")
    assert all(sha_s[k] == sha_a[k] for k in sha_s), table  # same fold files in both arms
    reg = metric == "test_rmse"
    for d in sorted(spo, key=str.lower):
        seeds = sorted(s for s in spo[d] if s in aa.get(d, {}))
        assert seeds == [1, 2, 3, 4, 5], (d, seeds)
        folds = sorted(spo[d][seeds[0]])
        assert all(sorted(spo[d][s]) == folds == sorted(aa[d][s]) for s in seeds), d
        eff = {s: {f: ((aa[d][s][f] - spo[d][s][f]) / aa[d][s][f] if reg else spo[d][s][f] - aa[d][s][f]) for f in folds} for s in seeds}
        es = [st.mean(eff[s].values()) for s in seeds]
        m, fsd, t, p = tstats([st.mean(eff[s][f] for s in seeds) for f in folds])
        _, ssd, ts, ps = tstats(es)
        k, ns = len(folds), len(seeds)
        r = dict(suite="wide_tall_candidates", metric="rel_rmse_red" if reg else "auc_edge", dataset=d, folds=k, seeds=ns,
                 aa_mean=st.mean(st.mean(aa[d][s].values()) for s in seeds), spo_mean=st.mean(st.mean(spo[d][s].values()) for s in seeds),
                 effect=m, effect_seed1=es[0], floor=REG_FLOOR if reg else AUC_FLOOR, seed_min=min(es), seed_max=max(es),
                 seeds_pos=sum(e > 0 for e in es), seeds_over=sum(e > (REG_FLOOR if reg else AUC_FLOOR) for e in es),
                 se=(fsd / math.sqrt(k) if k > 1 else (ssd / math.sqrt(ns) if ns > 1 else None)),
                 noise="folds" if k > 1 else ("seeds" if ns > 1 else "none"), p_rule=p if k > 1 else ps,
                 cells_won=sum(v > 0 for s in seeds for v in eff[s].values()), cells=k * ns)
        r["valid"] = reg or min(r["aa_mean"], r["spo_mean"]) > 0.5
        rows.append(r)

old = [r for r in read(OLD) if r["profile"] == "kdd28_hao"]
for r in old:
    r["p_rule"] = float(r["p_rule"]) if r["p_rule"] else None
ok_old, _, _ = bh([(r["p_rule"], ("old", r["suite"], r["dataset"])) for r in old])
assert all((("old", r["suite"], r["dataset"]) in ok_old) == (r["bh"] == "True") for r in old), "BH reimplementation drift"
floor_ok = lambda r: r["valid"] and r["effect"] > r["floor"]  # noqa: E731
ok_a, n_a, pmax_a = bh([(r["p_rule"], r["dataset"]) for r in rows])
ok_b, n_b, pmax_b = bh([(r["p_rule"], r["dataset"]) for r in rows] + [(r["p_rule"], ("old", r["suite"], r["dataset"])) for r in old])
for r in rows:
    r["bh_a"], r["bh_b"] = r["dataset"] in ok_a, r["dataset"] in ok_b
    allpos = r["seeds_pos"] == r["seeds"]
    r["pass_a"], r["pass_b"] = floor_ok(r) and r["bh_a"] and allpos, floor_ok(r) and r["bh_b"] and allpos
    r["selected_a"], r["selected_b"] = r["pass_a"], r["pass_b"]
flips = [f"{r['dataset']}[{r['suite']}] {r['pass_rec'] == 'True'}->{not r['pass_rec'] == 'True'}" for r in old
         if (r["pass_rec"] == "True") != (r["valid"] == "True" and float(r["effect"]) > float(r["floor"])
                                          and ("old", r["suite"], r["dataset"]) in ok_b and int(r["seeds_pos"]) == int(r["seeds"]))]

os.makedirs(os.path.join(H, "derived"), exist_ok=True)
cols = ["suite", "metric", "dataset", "folds", "seeds", "aa_mean", "spo_mean", "effect", "effect_seed1", "floor", "valid", "noise",
        "se", "p_rule", "seed_min", "seed_max", "seeds_over", "seeds_pos", "cells_won", "cells", "bh_a", "bh_b", "pass_a", "pass_b",
        "selected_a", "selected_b"]
with open(os.path.join(H, "derived", "candidates_per_dataset.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
    for r in rows: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items()})
L = ["Rule F (floor AND BH q=0.05 on the one-sided paired t AND effect > 0 in every seed). SPO = kdd28_hao.distacc_single_spo, AA = kdd28_ydf.distacc_single_aa.",
     f"(a) BH over the {n_a} new rows with a p-value: largest accepted p {pmax_a}. (b) pooled with {len(old)} existing kdd28_hao rows ({n_b} p-values): largest accepted p {pmax_b}.",
     f"BH reimplementation reproduces the stored kdd28_hao bh column on all {len(old)} existing rows.",
     f"Existing kdd28_hao rows whose rule-F verdict flips under pooling: {', '.join(flips) or 'none'}.", "",
     f"{'dataset':20s} {'metric':12s} k s {'AA':>10s} {'SPO':>10s} {'effect':>8s} {'seed1':>8s} {'SE':>7s} {'p':>7s} pos  (a)  (b)"]
for r in sorted(rows, key=lambda r: -r["effect"]):
    L.append(f"{r['dataset'][:20]:20s} {r['metric']:12s} {r['folds']} {r['seeds']} {r['aa_mean']:10.4f} {r['spo_mean']:10.4f} {r['effect']:+8.4f} "
             f"{r['effect_seed1']:+8.4f} {('-' if r['se'] is None else format(r['se'], '.4f')):>7s} {('-' if r['p_rule'] is None else format(r['p_rule'], '.4f')):>7s} "
             f"{r['seeds_pos']}/{r['seeds']}  {'YES' if r['pass_a'] else ' - '}  {'YES' if r['pass_b'] else ' - '}{'' if r['valid'] else '  INVALID (AUC <= .5)'}")
L += ["", "Selected (rule F): (a) " + ", ".join(r["dataset"] for r in rows if r["selected_a"])
      + ". (b) " + ", ".join(r["dataset"] for r in rows if r["selected_b"]) + "."]
open(os.path.join(H, "derived", "candidates_report.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

if a.meta:  # shapes for the table: rows and features after ID drops, categorical columns encoded, label std (regression)
    out = []
    for d in sorted({r["dataset"] for r in rows}, key=str.lower):
        m = json.load(open(glob.glob(f"{a.meta}/{d}/folds/{d}/meta.json")[0]))
        out.append(dict(dataset=d, task=m["task"], rows=m["rows"], features=m["features"], categorical_encoded=m["categorical_encoded"],
                        nan_cells=m["nan_cells"], n_train="" if m["n_train"] is None else m["n_train"],
                        label_std=m["label"]["std"] if m["task"] == "regression" else "", folds=m["folds"]))
    with open(os.path.join(H, "derived", "what_changed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
