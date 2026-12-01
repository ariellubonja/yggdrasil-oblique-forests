#!/usr/bin/env python3
# Rule F (select_spo_clearly_beats_aa.py) on the 23-trunk mixture screen, BH pooled with the 78 rows of the 2026-11-23 trunk
# screen (user 2026-12-01). Same effect/t-test code as that screen's select_trunk_screen.py. Writes derived/. Run from repo root.
import csv, glob, math, os, re, statistics as st
from scipy import stats

H = os.path.dirname(os.path.abspath(__file__))
OLD = "benchmarks/results/kdd28/runs/2026-11-23_trunk_shape_and_generator_screen_spo_vs_aa_hao"
AUC_FLOOR = 0.005
NAME = re.compile(r"trunk_(shift|mix)_n(\d+)_f(\d+)_k(\d+)_auc(\d+)_rho(\d+)$")
read = lambda p: list(csv.DictReader(open(p, newline="")))


def tstats(x):  # mean, sd, t, one-sided p (H1 mean > 0), as select_trunk_screen.py
    n = len(x); m = st.mean(x)
    if n < 2: return m, None, None, None
    sd = st.stdev(x); se = sd / math.sqrt(n)
    if se == 0 and m == 0: return m, sd, 0.0, 1.0
    t = m / se if se > 0 else math.copysign(math.inf, m)
    return m, sd, t, float(stats.t.sf(t, n - 1))


def bh(items, q=0.05):  # BH step-up, as select_trunk_screen.py
    ps = sorted((p, k) for p, k in items if p is not None); n = len(ps)
    kmax = max([i + 1 for i, (p, _) in enumerate(ps) if p <= q * (i + 1) / n], default=0)
    return {k for _, k in ps[:kmax]}, n, (ps[kmax - 1][0] if kmax else None)


def load(base, arm, prof, suite):
    out, sha = {}, {}
    for p in glob.glob(f"{base}/{prof}/seed*/distacc_stamped/results.csv"):
        for r in read(p):
            if r["arm"] != arm:
                continue
            assert r["rc"] == "0" and r["eval_suite"] == suite, (p, r["dataset"], r["rc"], r["eval_suite"])
            out.setdefault(r["dataset"], {}).setdefault(int(r["seed"]), {})[r["fold"]] = float(r["test_auc"])
            sha.setdefault((r["dataset"], r["fold"]), set()).add(r["data_sha"])
    return out, sha


def rows_of(base, suite, screen):
    spo, sha_s = load(base, "single:SPO", "kdd28_hao", suite)
    aa, sha_a = load(base, "single:AA", "kdd28_ydf", suite)
    assert sha_s.keys() == sha_a.keys() and all(len(sha_s[k] | sha_a[k]) == 1 for k in sha_s), "cells read different fold files"
    rows = []
    for d in sorted(spo):
        assert set(spo[d]) == set(aa.get(d, {})), f"{d}: SPO and AA seeds differ"
        seeds = sorted(spo[d]); folds = sorted(spo[d][seeds[0]])
        assert all(sorted(spo[d][s]) == folds == sorted(aa[d][s]) for s in seeds), d
        eff = {s: {f: spo[d][s][f] - aa[d][s][f] for f in folds} for s in seeds}
        es = [st.mean(eff[s].values()) for s in seeds]
        m, fsd, t, p = tstats([st.mean(eff[s][f] for s in seeds) for f in folds])
        sim, n, F, k, auc, rho = NAME.match(d).groups()
        r = dict(dataset=d, screen=screen, sim=sim, rows=int(n), cols=int(F), k=int(k), bayes_auc=int(auc) / 100,
                 rho=int(rho) / 10, folds=len(folds), seeds=len(seeds),
                 aa_mean=st.mean(st.mean(aa[d][s].values()) for s in seeds),
                 spo_mean=st.mean(st.mean(spo[d][s].values()) for s in seeds), effect=m, se=fsd / math.sqrt(len(folds)),
                 p_rule=p, seed_min=min(es), seeds_pos=sum(e > 0 for e in es))
        r["valid"] = min(r["aa_mean"], r["spo_mean"]) > 0.5
        rows.append(r)
    return rows


new = rows_of(H, "kdd28_trunk_mix_screen", "mix_screen_2026-12-01")
old = rows_of(OLD, "kdd28_trunk_generator_screen", "trunk_screen_2026-11-23")
assert len(new) == 23 and len(old) == 78, (len(new), len(old))
prev = {r["dataset"]: r for r in read(f"{OLD}/derived/trunk_per_dataset.csv")}
assert all(abs(float(prev[r["dataset"]]["p_rule"]) - r["p_rule"]) <= 1e-5 * r["p_rule"] + 1e-12 for r in old), "old p values drift"
ok, n, pmax = bh([(r["p_rule"], r["dataset"]) for r in old + new])
for r in old + new:
    r["bh_pooled"] = r["dataset"] in ok
    r["pass"] = r["valid"] and r["effect"] > AUC_FLOOR and r["seeds_pos"] == r["seeds"] and r["bh_pooled"]
os.makedirs(f"{H}/derived", exist_ok=True)
with open(f"{H}/derived/mix_screen_per_dataset.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(new[0])); w.writeheader()
    for r in new + old: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
L = ["Rule F (effect > 0.005 AUC AND BH q=0.05 on the one-sided paired t over seed-averaged folds AND effect > 0 in every seed).",
     "SPO = kdd28_hao.distacc_single_spo, AA = kdd28_ydf.distacc_single_aa.",
     f"BH pooled over {n} rows (23 mixture screen + 78 trunk screen): largest accepted p {pmax}.",
     f"Passers: mixture screen {sum(r['pass'] for r in new)}/23, trunk screen {sum(r['pass'] for r in old)}/78 "
     f"(was {sum(prev[d]['pass_a'] == 'True' for d in prev)}/78 under BH over the 78 alone).", "",
     f"{'dataset':42s} s {'AA':>7s} {'SPO':>7s} {'effect':>8s} {'SE':>7s} {'p':>8s} pos  pass"]
for r in sorted(new, key=lambda r: -r["effect"]):
    L.append(f"{r['dataset']:42s} {r['seeds']} {r['aa_mean']:7.4f} {r['spo_mean']:7.4f} {r['effect']:+8.4f} {r['se']:7.4f} "
             f"{r['p_rule']:8.2g} {r['seeds_pos']}/{r['seeds']}  {'Y' if r['pass'] else '-'}")
flip = [r["dataset"] for r in old if r["pass"] != (prev[r["dataset"]]["pass_a"] == "True")]
L += ["", "Trunk-screen rows whose pass changes under the pooled BH: " + (", ".join(flip) or "none")]
open(f"{H}/derived/mix_screen_report.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
