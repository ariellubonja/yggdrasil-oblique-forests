#!/usr/bin/env python3
"""Pre-collapse kernel functions in an Advisor `--report=roofline --with-stack` HTML (needs `--collect=roofline --stacks`).
A collapsed node is drawn by Advisor's own viewer at its inclusive (total) metrics, as the GUI's collapse button does.
Usage: collapse_advisor_roofline_html.py in.html out.html [--pattern REGEX]   (default: the SPO kernel functions)"""
import argparse, json, re

KERNELS = (r'(ProjectionEvaluator::Evaluate|FindSplitLabel\w*FeatureNumerical(Cart|Histogram)\w*|internal::SampleProjection)(<.*>)?$')
p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst'); p.add_argument('--pattern', default=KERNELS)
a = p.parse_args()
s = open(a.src).read()
start = s.index('({"rooflineData"') + 1
obj, end = json.JSONDecoder().raw_decode(s, start)
rd = obj['rooflineData']
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from advisor_training_only import training_only, rebase_program_total
training_only(rd, a.src)   # never chart data loading
rebase_program_total(rd, a.src)
assert rd.get('withCallstacks'), 'report has no call stacks: collect with --stacks, report with --with-stack'
pat = re.compile(a.pattern); n = 0
for node in rd['loops']:
    if node.get('children') and not node['name'].startswith('[') and pat.search(node['name']):
        node['state'] = '+'; n += 1
print(f'collapsed {n} function nodes')
open(a.dst, 'w').write(s[:start] + json.dumps(obj, separators=(',', ':')) + s[end:])
