#!/usr/bin/env python3
# Rule F of select_spo_clearly_beats_aa.py (floor 0.005 AUC, BH q = 0.05 on the one-sided paired t, effect > 0 in every
# seed) for MORF (kdd28_hao.distacc_single_morf, this run) vs AA (kdd28_ydf.distacc_single_aa) and vs SPO
# (kdd28_hao.distacc_single_spo), both from runs/2026-12-01_higgs_susy_youtube8m_spo_vs_aa_hao (same folds, data_sha
# checked). One fold, so the noise term is seeds only. BH over the comparisons in this file. Reads results only.
import csv, glob, math, os, statistics as st
from scipy import stats

H = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(os.path.dirname(H), "2026-12-01_higgs_susy_youtube8m_spo_vs_aa_hao")
FLOOR, DS = 0.005, "youtube8m"


def load(root, prof, arm):
    out, sha = {}, set()
    for p in glob.glob(f"{root}/cells/{prof}/seed*/{DS}/distacc_stamped/results.csv"):
        for r in csv.DictReader(open(p, newline="")):
            if r["rc"] == "0" and r["arm"] == arm and r["dataset"] == DS:
                assert int(r["seed"]) not in out, (p, r["seed"])
                out[int(r["seed"])] = float(r["test_auc"])
                sha.add(r["data_sha"])
    return out, sha


def tstats(x):  # as select_spo_clearly_beats_aa.py: mean, sd, t, one-sided p (H1 mean > 0)
    n, m = len(x), st.mean(x)
    sd = st.stdev(x); se = sd / math.sqrt(n)
    if se == 0 and m == 0: return m, sd, 0.0, 1.0
    t = m / se if se > 0 else math.copysign(math.inf, m)
    return m, sd, t, float(stats.t.sf(t, n - 1))


arms = {"MORF": load(H, "kdd28_hao_morf", "single:MORF"), "SPO": load(OLD, "kdd28_hao", "single:SPO"),
        "AA": load(OLD, "kdd28_ydf", "single:AA")}
assert len(set.union(*(s for _, s in arms.values()))) == 1, "fold files differ between arms"
for k, (v, _) in arms.items():
    assert sorted(v) == [1, 2, 3, 4, 5], (k, sorted(v))
rows = []
for a, b in (("MORF", "AA"), ("MORF", "SPO"), ("SPO", "AA")):
    e = [arms[a][0][s] - arms[b][0][s] for s in range(1, 6)]
    m, sd, t, p = tstats(e)
    rows.append(dict(compare=f"{a} vs {b}", a_mean=st.mean(arms[a][0].values()), b_mean=st.mean(arms[b][0].values()),
                     effect=m, se=sd / math.sqrt(5), p=p, seeds_pos=sum(x > 0 for x in e), seed_min=min(e), seed_max=max(e)))
ps = sorted((r["p"], i) for i, r in enumerate(rows))
kmax = max([j + 1 for j, (p, _) in enumerate(ps) if p <= 0.05 * (j + 1) / len(ps)], default=0)
for j, (_, i) in enumerate(ps):
    rows[i]["bh"] = j < kmax
for r in rows:
    r["rule_f"] = r["bh"] and r["effect"] > FLOOR and r["seeds_pos"] == 5
os.makedirs(f"{H}/derived", exist_ok=True)
with open(f"{H}/derived/morf_rule_f.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
L = [f"YouTube-8M test AUC, seeds 1-5. Rule F: effect > {FLOOR}, BH q = 0.05 over these {len(rows)} comparisons, > 0 in 5/5 seeds.",
     "per seed: " + "  ".join(f"{k} " + " ".join(f"{arms[k][0][s]:.4f}" for s in range(1, 6)) for k in arms), "",
     f"{'compare':12s} {'A':>8s} {'B':>8s} {'effect':>8s} {'SE':>7s} {'p':>8s} pos  BH  rule F"]
for r in rows:
    L.append(f"{r['compare']:12s} {r['a_mean']:8.4f} {r['b_mean']:8.4f} {r['effect']:+8.4f} {r['se']:7.4f} {r['p']:8.2g} "
             f"{r['seeds_pos']}/5  {'Y' if r['bh'] else '-':2s}  {'YES' if r['rule_f'] else 'no'}")
open(f"{H}/derived/morf_rule_f.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
