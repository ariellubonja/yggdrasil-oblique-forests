"""curves.py <status file>: per curve, speedup over the same box's Exact at tau = 1, best and the largest tau, from collect.sh output."""
import re, sys, collections
ex, c = {}, collections.defaultdict(dict)
for l in open(sys.argv[1]):
    m = re.match(r'(\w+?)_exact_depth(\d+) "[^"]*",\d+,Exact,\d+,([\d.]+)', l)
    if m: ex[m[1], int(m[2])] = float(m[3]); continue
    m = re.match(r'(\w+?)_avx\d+_(\d+)_depth(\d+)\w* "[^"]*",(\d+),240,([\d.]+)', l)
    if m: c[m[1], int(m[3]), int(m[2])][int(m[4])] = float(m[5])
for k in sorted(c):
    d, e = c[k], ex.get(k[:2])
    if not e: print(k, "no Exact yet"); continue
    b = min(d, key=d.get); hi = max(d)
    print(f"{k[0]:9s} d{k[1]} {k[2]:3d} bins n={len(d):2d} exact {e:6.1f}s | tau1 {e/d[1]:.2f}x | best {e/d[b]:.2f}x at {b} | tau{hi} {e/d[hi]:.2f}x | loss tau1 {100*(d[1]/d[b]-1):.1f}% hi {100*(d[hi]/d[b]-1):.1f}%")
