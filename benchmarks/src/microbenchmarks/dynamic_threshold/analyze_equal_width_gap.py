"""analyze_equal_width_gap.py <results dir>: fit ns_per_call = a + b * n per arm, split the Random - Equal Width gap."""
import csv, glob, sys, collections
import numpy as np

def fit(n, y):  # least squares on relative error (weights 1/y), so small and large nodes count alike
    A = np.stack([np.ones_like(n), n], 1) / y[:, None]
    (a, b), *_ = np.linalg.lstsq(A, np.ones_like(y), rcond=None)
    return a, b, np.abs((a + b * n) / y - 1).max()

rows = []
for d in sys.argv[1:]:
    for f in glob.glob(d + '/**/finder_microbench_bins_*.csv', recursive=True):
        rows += list(csv.DictReader(open(f)))
cells = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    cells[(r['dataset'].replace('_with_header', '').replace('_normalized_train', ''), int(r['threads']))][r['arm']].append(
        (float(r['n_mean']), float(r['ns_per_call'])))
out = [['dataset', 'threads', 'arm', 'setup_ns_per_histogram', 'ns_per_value', 'max_rel_residual', 'ns_per_call_n256', 'ns_per_call_n4096', 'ns_per_call_n65536']]
print('%-10s %3s %-8s %10s %9s %7s | %s' % ('dataset', 'T', 'arm', 'setup ns', 'ns/value', 'resid', 'ns per call at n = 256, 4096, 65536 (interpolated bins)'))
F = {}
for (ds, t), arms in sorted(cells.items()):
    for arm in ['exact', 'hist64', 'ew64', 'hist256', 'ew256']:
        if arm not in arms: continue
        n, y = map(np.array, zip(*sorted(arms[arm])))
        a, b, res = fit(n, y)
        at = [float(np.exp(np.interp(np.log(q), np.log(n), np.log(y)))) for q in (256, 4096, 65536)]
        F[(ds, t, arm)] = (a, b, at)
        out.append([ds, t, arm, '%.0f' % a, '%.3f' % b, '%.3f' % res] + ['%.0f' % v for v in at])
        print('%-10s %3d %-8s %10.0f %9.3f %7.2f | %9.0f %10.0f %11.0f' % (ds, t, arm, a, b, res, *at))
print('\nRandom over Equal Width (same bins): time ratio at n, and the gap split into setup (a) and per-value (b) parts')
gap = [['dataset', 'threads', 'bins', 'setup_gap_ns', 'per_value_gap_ns', 'ratio_n256', 'ratio_n4096', 'ratio_n65536', 'n_where_setup_gap_equals_lookup_gap']]
for (ds, t), arms in sorted(cells.items()):
    for bins in (64, 256):
        h, e = F.get((ds, t, 'hist%d' % bins)), F.get((ds, t, 'ew%d' % bins))
        if not h or not e: continue
        da, db = h[0] - e[0], h[1] - e[1]
        rat = [h[2][i] / e[2][i] for i in range(3)]
        cross = da / db if db > 0 else float('nan')
        gap.append([ds, t, bins, '%.0f' % da, '%.3f' % db] + ['%.3f' % r for r in rat] + ['%.0f' % cross])
        print('%-10s T=%-3d %3d bins: setup gap %6.0f ns, per-value gap %6.3f ns | ratio %.2f %.2f %.2f | setup = lookup gap at n = %.0f' % (ds, t, bins, da, db, *rat, cross))
for name, tab in (('fit_setup_and_per_value.csv', out), ('gap_random_vs_equal_width.csv', gap)):
    csv.writer(open(sys.argv[1] + '/' + name, 'w')).writerows(tab)
