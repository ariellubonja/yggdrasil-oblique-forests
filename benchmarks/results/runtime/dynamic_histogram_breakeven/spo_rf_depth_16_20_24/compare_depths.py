"""compare_depths.py: time lost against each curve's best tau, per depth. Full depth = the 2026-09-22 sweep (other commit and box). Run from this dir."""
import re, glob, os, collections
c = collections.defaultdict(dict)
here = os.path.dirname(os.path.abspath(__file__))
for d in (here, os.path.dirname(here)):
    for f in glob.glob(f"{d}/dynamic_threshold_sweep_natural_*.csv"):
        m = re.fullmatch(r"dynamic_threshold_sweep_natural_(\w+?)_avx\d+_(\d+)(?:_depth(\d+))?\.csv", os.path.basename(f))
        if not m: continue
        for l in open(f):
            if l.startswith('"'): p = l.split(","); c[m[1], m[2], m[3] or "full"][int(p[1])] = float(p[3])
print("loss in % vs the best tau on the shared 100-10000 grid: tau100 / tau10000 (at our tau: 64 bins = mean of 200 and 300, 256 bins = 1000)")
for b in ("64", "256"):
    for ds in ("higgs", "susy", "epsilon", "youtube8m"):
        r = []
        for d in ("16", "20", "24", "full"):
            t = c[ds, b, d]; g = {k: v for k, v in t.items() if k >= 100}; assert len(g) == 26, (ds, b, d, len(g))
            m = min(g.values()); o = (g[200] + g[300]) / 2 if b == "64" else g[1000]; x = lambda v: 100 * (v / m - 1)
            r.append(f"d{d} {x(g[100]):4.1f} /{x(g[10000]):5.1f} ({x(o):.1f})")
        print(f"{b:>3s} {ds:9s} " + "  ".join(r))
