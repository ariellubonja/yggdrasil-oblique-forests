#!/usr/bin/env python3
# Inserts the two placement r0_to_50pct profiles (profiles_r0_to_50pct.txt) after colrep_column_correlation_w16_r0_to_25pct.
import json, sys
p, ins = sys.argv[1], open(sys.argv[2]).read()
L = open(p).read().split("\n")
if "colrep_prior_model_gain_w16_r0_to_50pct" in "\n".join(L): sys.exit("already patched")
i = next(k for k, l in enumerate(L) if l.startswith('        "colrep_column_correlation_w16_r0_to_25pct": {'))
assert L[i + 1].rstrip().endswith("},"), L[i + 1][-40:]
L[i + 2:i + 2] = ins.rstrip("\n").split("\n")
open(p, "w").write("\n".join(L)); json.load(open(p)); print("patched", p)
