#!/usr/bin/env python3
"""Trunk shape x generator screen (kdd28_trunk_generator_screen, 2026-11-23): where single SPO-GBT beats AA-GBT.
Gaussian trunk, signal on the first k <= 256 columns along mu_j = 1/sqrt(j), AR(1) correlation rho among them, the rest
N(0,1) noise. sim=shift: classes at +-m*mu (linear oblique boundary). sim=mix: class 0 at 0, class 1 at +m*mu or -m*mu
(two parallel oblique boundaries). m is solved so the Bayes (oracle) test AUC equals the trunk's target. Balanced labels
(0/1, tie rule keeps 0 = majority). Folds: run_suite.make_folds, 5 StratifiedKFold folds, seed 0, unchanged.
  python prep_trunk_generator_screen_folds.py <out_dir> [--only a,b] [--jobs N] [--plan] [--suite mix_screen]
--suite mix_screen (2026-12-01): the 23-trunk mixture screen (grid_mix), own manifest kdd28_trunk_mix_screen_manifest.sha256.
Writes <out_dir>/src/<name>/train.csv (deleted after folds), <out_dir>/folds/<name>/{fold<k>_*.csv,folds.json,meta.json},
<out_dir>/what_changed.csv. Fold sha256 checked against (or first recorded in) kdd28_trunk_generator_screen_manifest.sha256."""
import argparse, csv, hashlib, json, math, os, sys, zlib
from multiprocessing import Pool

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(D))
sys.path.insert(0, os.path.join(REPO, "benchmarks/src/spaa27_experiments"))
SHAS = {"generator_screen": os.path.join(D, "kdd28_trunk_generator_screen_manifest.sha256"),
        "mix_screen": os.path.join(D, "kdd28_trunk_mix_screen_manifest.sha256")}
FOLDS = 5


def name_of(sim, n, f, k, auc, rho):
    return f"trunk_{sim}_n{n}_f{f}_k{k}_auc{round(auc * 100)}_rho{round(rho * 10)}"


def grid():
    # ~80 trunks. Baseline generator: shift, k=256, Bayes AUC 0.90, rho 0. Every block varies one or two knobs.
    g = {}
    def add(sim, n, f, k=256, auc=0.90, rho=0.0):
        g[name_of(sim, n, f, k, auc, rho)] = dict(sim=sim, rows=n, cols=f, k=k, bayes_auc=auc, rho=rho)
    for n in (1000, 4000, 16000, 100000):          # A: shape, baseline generator
        for f in (256, 1024, 4096):
            add("shift", n, f)
    for n in (4000, 16000):
        for f in (512, 2048):
            add("shift", n, f)
    for n, f in ((4000, 1024), (16000, 256)):      # B: informative count x signal strength (k=1 = axis-aligned control)
        for k in (1, 4, 16, 64, 256):
            for auc in (0.75, 0.90, 0.97):
                add("shift", n, f, k, auc)
    for n, f in ((4000, 1024), (16000, 256)):      # C: correlated informative columns
        for rho in (0.5, 0.9):
            for k in (16, 256):
                add("shift", n, f, k, rho=rho)
    for n, f in ((4000, 1024), (16000, 256)):      # D: mixture (non-monotone in the oblique direction)
        for k in (16, 256):
            for auc in (0.75, 0.90):
                add("mix", n, f, k, auc)
    for n in (1000, 16000, 100000):                # E: signal strength across shapes
        for f in (256, 4096):
            for auc in (0.75, 0.97):
                add("shift", n, f, auc=auc)
    for n, f in ((1000, 4096), (100000, 256), (100000, 4096)):  # F: few informative columns at the extreme shapes
        for k in (1, 16):
            add("shift", n, f, k)
    add("mix", 100000, 256)
    add("shift", 100000, 256, rho=0.9)
    return g


def grid_mix():
    # Mixture screen (user request 2026-12-01): rows x cols x k x auc, rho 0, minus the 3 mixes already in grid(),
    # plus k64 auc .75 at 256 cols. 23 trunks.
    g, old = {}, grid()
    for n in (16000, 100000):
        for f in (256, 512):
            for k in (16, 64, 256):
                for auc in (0.90, 0.97):
                    g[name_of("mix", n, f, k, auc, 0.0)] = dict(sim="mix", rows=n, cols=f, k=k, bayes_auc=auc, rho=0.0)
        g[name_of("mix", n, 256, 64, 0.75, 0.0)] = dict(sim="mix", rows=n, cols=256, k=64, bayes_auc=0.75, rho=0.0)
    return {k: v for k, v in g.items() if k not in old}


def mu_dir(k):
    return 1.0 / np.sqrt(np.arange(1, k + 1, dtype=np.float64))


def maha2(k, rho):  # mu^T Sigma^-1 mu, Sigma = AR(1) correlation
    i = np.arange(k)
    return float(mu_dir(k) @ np.linalg.solve(rho ** np.abs(i[:, None] - i[None, :]), mu_dir(k)))


def bayes_auc(sim, d):
    # d = m * sqrt(maha2): class separation along the whitened oracle direction z
    from scipy import integrate, stats
    if sim == "shift":  # z ~ N(-d, 1) vs N(+d, 1)
        return float(stats.norm.cdf(2 * d / math.sqrt(2)))
    # mix: class 0 z ~ N(0,1), class 1 z ~ N(+-d, 1), oracle score |z|
    f = lambda t: (stats.norm.pdf(t - d) + stats.norm.pdf(t + d)) * (2 * stats.norm.cdf(t) - 1)
    return float(integrate.quad(f, 0, d + 15, points=[d], epsabs=1e-13, epsrel=1e-12, limit=200)[0])


def solve_m(sim, k, rho, auc):
    # Not in treeple (0.10.3, datasets/hyppo.py): it takes mu_0/mu_1 directly, so separability grows with k.
    # Here m is solved so the Bayes AUC equals the target, then used as treeple's mu_0 = -m, mu_1 = +m.
    from scipy import optimize
    q = maha2(k, rho)
    d = optimize.brentq(lambda d: bayes_auc(sim, d) - auc, 1e-9, 20, xtol=1e-14)
    return round(d / math.sqrt(q), 9), q   # rounded so the data bytes do not depend on solver noise


def generate(name, e):
    # treeple equivalent: shift = make_trunk_classification(n, F, k, mu_0=-m, mu_1=m, rho=rho, band_type="ar").
    # Same distribution, different bytes: own RNG stream, float32 (treeple float64), labels shuffled
    # (treeple stacks class 0 then class 1). scaling_factor is fixed at 1.
    n, F, k, rho, sim = e["rows"], e["cols"], e["k"], e["rho"], e["sim"]
    m, q = solve_m(sim, k, rho, e["bayes_auc"])
    seed = zlib.crc32(name.encode())
    rng = np.random.default_rng(seed)
    y = np.zeros(n, np.int8)
    y[n // 2:] = 1
    y = rng.permutation(y)
    X = rng.standard_normal((n, F), dtype=np.float32)
    if rho:
        c = np.float32(math.sqrt(1 - rho * rho))
        # = treeple band_type="ar" (cov rho^|i-j|), built recursively instead of multivariate_normal.
        # treeple's default band_type="ma" (neighbours only) is not used.
        for j in range(1, k):  # AR(1): unit variance, corr rho^|i-j|
            X[:, j] = np.float32(rho) * X[:, j - 1] + c * X[:, j]
    shift = (m * mu_dir(k)).astype(np.float32)
    if sim == "shift":
        sign = (2 * y.astype(np.float32) - 1)
    else:
        # = make_trunk_mixture_classification(mu_0=-m, mu_1=m, mix=0.5, band_type="ar"): class 0 at N(0, cov),
        # class 1 at +-m*mu with probability 1/2 each, drawn per row.
        sign = np.where(y == 1, rng.choice(np.array([-1, 1], np.float32), n), 0).astype(np.float32)
    X[:, :k] += sign[:, None] * shift[None, :]
    return X, y, dict(m=m, maha2=q, seed=seed)


def oracle_auc(X, y, e, m):
    # empirical AUC of the Bayes score on the generated rows (calibration check)
    from sklearn.metrics import roc_auc_score
    k, rho = e["k"], e["rho"]
    i = np.arange(k)
    w = np.linalg.solve(rho ** np.abs(i[:, None] - i[None, :]), mu_dir(k))
    z = X[:, :k].astype(np.float64) @ w
    return float(roc_auc_score(y, z if e["sim"] == "shift" else np.abs(z)))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(args):
    name, e, out = args
    import pandas as pd
    from run_suite import make_folds
    fdir = os.path.join(out, "folds", name)
    meta_p = os.path.join(fdir, "meta.json")
    if not os.path.isfile(meta_p):
        X, y, gen = generate(name, e)
        src = os.path.join(out, "src", name)
        os.makedirs(src, exist_ok=True)
        df = pd.DataFrame(X, columns=[f"f{j}" for j in range(X.shape[1])])
        df["label"] = y.astype(int)
        df.to_csv(os.path.join(src, "train.csv"), index=False, float_format="%.9g")
        emp = oracle_auc(X, y, e, gen["m"])
        del df, X
        make_folds(name, os.path.join(src, "train.csv"), "label", FOLDS, 0, os.path.join(out, "folds"))
        os.remove(os.path.join(src, "train.csv"))
        meta = dict(dataset=name, **e, **gen, bayes_auc_empirical=emp, rows_label1=int(y.sum()),
                    folds="5 CV folds, StratifiedKFold(shuffle=True, random_state=0)", numpy=np.__version__,
                    pandas=pd.__version__)
        json.dump(meta, open(meta_p, "w"), indent=1)
    meta = json.load(open(meta_p))
    hs = {f"folds/{name}/fold{i}_{s}.csv": sha256(os.path.join(fdir, f"fold{i}_{s}.csv"))
          for i in range(FOLDS) for s in ("train", "test")}
    print(f"built {name}: m={meta['m']} target AUC {meta['bayes_auc']} oracle {meta['bayes_auc_empirical']:.4f}", flush=True)
    return meta, hs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir")
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--plan", action="store_true", help="print the grid with m and a cost estimate, build nothing")
    ap.add_argument("--suite", choices=sorted(SHAS), default="generator_screen")
    a = ap.parse_args()
    g = grid() if a.suite == "generator_screen" else grid_mix()
    SHA = SHAS[a.suite]
    only = set(filter(None, a.only.split(",")))
    todo = sorted(((k, v) for k, v in g.items() if not only or k in only), key=lambda kv: -kv[1]["rows"] * kv[1]["cols"])
    if a.plan:
        tot = 0
        for k, e in todo:
            m, _ = solve_m(e["sim"], e["k"], e["rho"], e["bayes_auc"])
            # cell seconds at 4 threads, fitted on the 2026-11-22 screen (Fashion-MNIST): AA 7.4 us, SPO 4.4 us per row x col
            c = 0.8 * e["rows"] * (7.4e-6 * e["cols"] + 4.4e-6 * min(e["cols"], 1000))
            tot += c
            print(f"{k:45s} m={m:.6f} est AA+SPO {c:7.0f} s per fold-seed")
        print(f"{len(todo)} trunks, est {tot * FOLDS / 3600:.1f} cell-hours per seed")
        return
    out = os.path.abspath(a.out_dir)
    have = dict(reversed(l.split()) for l in open(SHA)) if os.path.isfile(SHA) else {}
    with Pool(a.jobs) as p:
        res = p.map(build, [(k, e, out) for k, e in todo], chunksize=1)
    ok = bad = new = 0
    for _, hs in res:
        for k, h in hs.items():
            if k not in have:
                have[k], new = h, new + 1
            elif have[k] == h:
                ok += 1
            else:
                bad += 1
                print("MISMATCH", k)
    if os.path.isfile(os.path.join(out, "what_changed.csv")):
        old = list(csv.DictReader(open(os.path.join(out, "what_changed.csv"))))
    else:
        old = []
    rows = {r["dataset"]: r for r in old}
    for meta, _ in res:
        rows[meta["dataset"]] = {"dataset": meta["dataset"], "sim": meta["sim"], "rows": meta["rows"], "features": meta["cols"],
                                 "informative": meta["k"], "rho": meta["rho"], "bayes_auc_target": meta["bayes_auc"],
                                 "bayes_auc_empirical": round(meta["bayes_auc_empirical"], 6), "m": meta["m"], "seed": meta["seed"],
                                 "nan_cells_imputed": 0, "categorical_encoded": 0, "label_rule": "balanced 0/1, tie keeps 0 = majority"}
    with open(os.path.join(out, "what_changed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    if new:
        with open(SHA, "w") as f:
            for k in sorted(have):
                f.write(f"{have[k]}  {k}\n")
    print(f"sha256 vs {os.path.relpath(SHA, REPO)}: {ok} match, {bad} mismatch, {new} new (recorded)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
