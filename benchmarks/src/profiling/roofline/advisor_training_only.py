"""Keep only training-block loops in an Advisor roofline HTML's data (no CSV loading, data spec, harness setup).
Same rule as roofline_analysis.py: a loop stays if >= 50 % of its self time lies in the training block.
With call stacks the report's own tree decides; without, the run's <prefix>.topdown.csv."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roofline_analysis as R


def keep_tree_nodes(rd, keep):
    """Keep the node positions in `keep` (plus their ancestors). Tree links are array positions, so remap them."""
    L = rd['loops']; keep = set(keep)
    for i in list(keep):
        j = L[i].get('parent')
        while j is not None and 0 <= j < len(L) and j not in keep: keep.add(j); j = L[j].get('parent')
    order = sorted(keep); pos = {old: new for new, old in enumerate(order)}
    out = []
    for old in order:
        n = dict(L[old])
        if n.get('parent') is not None: n['parent'] = pos.get(n['parent'])
        if 'children' in n: n['children'] = [pos[c] for c in n['children'] if c in pos]
        out.append(n)
    rd['loops'] = out
    return order


def _drop_tree(rd):
    """--with-stack report: drop loading subtrees (tree links are positions in rd['loops'])."""
    L = rd['loops']
    def loading(i):
        learner = False
        while i is not None and 0 <= i < len(L):
            nm, loc = L[i]['name'], str(L[i].get('locat', ''))
            if R.LOAD_RE.search(nm) or R.LOAD_SRC.match(loc): return True
            if R.TRAIN_ROOT.search(nm): learner = True
            if nm == '_start' and not learner: return True
            i = L[i].get('parent')
        return False
    keep = [i for i, n in enumerate(L) if n['name'] == 'Total' or not loading(i)]
    ks = set(keep)
    for i in range(len(L)):   # shared roots (start_thread) are inclusive of loading threads: subtract dropped subtrees
        p = L[i].get('parent')
        if i in ks or p is None or p not in ks: continue
        while p is not None and 0 <= p < len(L):
            for k in ('totalTime', 'totalElapsedTime'): L[p][k] = L[p].get(k, 0) - L[i].get(k, 0)
            p = L[p].get('parent')
    before = len(L); keep_tree_nodes(rd, keep)
    return before - len(rd['loops'])


def _drop_flat(rd, topdown_csv):
    t = R.build_tree(topdown_csv); t['key'] = t['node'].map(R.short) + '|' + t['srcloc']
    frac = (t[t.in_train].groupby('key').self.sum() / t.groupby('key').self.sum()).fillna(0)
    key = lambda l: R.short(l['name'].strip()) + '|' + str(l.get('locat', ''))
    before = len(rd['loops'])
    # loops the tree never saw fall back to the loading patterns
    def keep(l):
        k = key(l)
        if k in frac.index: return frac[k] >= 0.5
        return not (R.LOAD_RE.search(l['name']) or R.LOAD_SRC.match(str(l.get('locat', ''))))
    rd['loops'] = [l for l in rd['loops'] if keep(l)]
    return before - len(rd['loops'])


def training_only(rd, html_path):
    """Mutates rd; returns the number of loops dropped."""
    if rd.get('withCallstacks'): return _drop_tree(rd)
    td = re.sub(r'\.roofline_(mixed|float)\.html$', '.topdown.csv', html_path)
    if not os.path.exists(td): raise SystemExit(f'no call tree for {html_path}: need {td}')
    return _drop_flat(rd, td)


def rebase_program_total(rd, html_path):
    """Advisor weighs dots as a share of whole-program time, loading included. Rebase to the training block:
    elapsed = the run's first 'Training block took' (survey pass), CPU = sum of the kept loops' self time."""
    log = re.sub(r'\.roofline_(mixed|float)(\.\w+)?\.html$', '.log', html_path)
    m = re.search(r'Training block took: ([0-9.]+) s', open(log).read()) if os.path.exists(log) else None
    if not m: raise SystemExit(f'no training block time in {log}')
    pt = rd['programTotal'][0]
    if rd.get('withCallstacks'):   # inclusive time of the remaining roots: the report omits tiny nodes' self time
        L = rd['loops']; root = next(n for n in L if n['name'] == 'Total')
        cpu = sum(L[c].get('totalTime', 0) for c in root.get('children', []))
    else:
        cpu = sum(l.get('selfTime', 0) for l in rd['loops'])
    pt['selfElapsedTime'] = pt['totalElapsedTime'] = float(m.group(1)); pt['selfTime'] = pt['totalTime'] = cpu
    rd['selfElapsedTime'] = rd['totalElapsedTime'] = float(m.group(1)); rd['selfTime'] = rd['totalTime'] = cpu
    for n in rd['loops']:   # the call tree's root is the viewer's colour denominator: rebase it too
        if n['name'] == 'Total': n['totalElapsedTime'] = float(m.group(1)); n['totalTime'] = cpu
    return float(m.group(1)), cpu
