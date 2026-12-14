"""Keep only training-block loops in an Advisor roofline HTML's data (no CSV loading, data spec, harness setup).
Same rule as roofline_analysis.py: a loop stays if >= 50 % of its self time lies in the training block.
With call stacks the report's own tree decides; without, the run's <prefix>.topdown.csv."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roofline_analysis as R


def _drop_tree(rd):
    """--with-stack report: drop loading subtrees, prune children lists."""
    L = rd['loops']; byid = {n['id']: n for n in L}
    def loading(n):
        learner = False
        while n is not None:
            nm, loc = n['name'], str(n.get('locat', ''))
            if R.LOAD_RE.search(nm) or R.LOAD_SRC.match(loc): return True
            if R.TRAIN_ROOT.search(nm): learner = True
            if nm == '_start' and not learner: return True
            n = byid.get(n.get('parent'))
        return False
    gone = {n['id'] for n in L if n['name'] != 'Total' and loading(n)}
    for n in L:
        if 'children' in n: n['children'] = [c for c in n['children'] if c not in gone]
    rd['loops'] = [n for n in L if n['id'] not in gone]
    return len(gone)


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
    pt = rd['programTotal'][0]; cpu = sum(l.get('selfTime', 0) for l in rd['loops'])
    pt['selfElapsedTime'] = pt['totalElapsedTime'] = float(m.group(1)); pt['selfTime'] = pt['totalTime'] = cpu
    return float(m.group(1)), cpu
