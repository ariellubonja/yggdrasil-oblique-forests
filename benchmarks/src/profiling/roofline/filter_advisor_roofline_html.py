#!/usr/bin/env python3
"""Drop loops below a self-time share from an Advisor `--report=roofline` HTML, keeping Advisor's own viewer.
Usage: filter_advisor_roofline_html.py in.html out.html [--min-pct 0.5]   (% of the program's total self time)"""
import argparse, json

p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst'); p.add_argument('--min-pct', type=float, default=0.5)
a = p.parse_args()
s = open(a.src).read()
start = s.index('({"rooflineData"') + 1
obj, end = json.JSONDecoder().raw_decode(s, start)
rd = obj['rooflineData']
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from advisor_training_only import training_only, rebase_program_total
print(f'dropped {training_only(rd, a.src)} non-training loops (data loading, setup)')
rebase_program_total(rd, a.src)
total = rd['programTotal'][0]['selfTime']
keep = [l for l in rd['loops'] if l.get('selfTime', 0) >= a.min_pct / 100 * total]
print(f"{len(keep)} of {len(rd['loops'])} loops kept (self time >= {a.min_pct}% of {total:.1f} s), "
      f"covering {sum(l['selfTime'] for l in keep) / total * 100:.1f}% of self time")
rd['loops'] = keep
open(a.dst, 'w').write(s[:start] + json.dumps(obj, separators=(',', ':')) + s[end:])
