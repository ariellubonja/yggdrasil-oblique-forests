"""42 GBT Equal Width cells, longest first, over the boxes. Weight = recorded Vec. Random time x 0.82 (RF binning share x GBT split loop share)."""
import csv, json, sys
from collections import defaultdict
OUT = sys.argv[1]; TRUNK = sys.argv[2].split(",")
HOME = {"CLIMSIM": "ariel-spaa-ew-3", "SHIFTS_WEATHER": "ariel-spaa-ew-3"}
VEC = {"spo_gbt_rand_vec_fullproj": "spo_gbt_ew64_fullproj", "spo_gbt_rand256_vec_fullproj": "spo_gbt_ew256_fullproj"}
rows = [r for r in csv.DictReader(open("benchmarks/results/runtime/speedup_map_by_dataset/speedup_map.csv"))
        if r["status"] == "OK" and r["max_depth"] == "6" and r["arm"] in VEC and r["min_examples"] == "5"]
cells = [(float(r["train_s"]) * .82, r["dataset"], VEC[r["arm"]]) for r in rows]; assert len(cells) == 42 == len(set(c[1:] for c in cells))
q, load = defaultdict(list), defaultdict(float)
fixed = lambda d: not d.startswith("trunk_")
for w, d, a in sorted(cells, key=lambda c: (not fixed(c[1]), -c[0])):
    b = HOME.get(d, "ariel-ydf-3") if fixed(d) else min(TRUNK, key=lambda x: load[x])
    q[b].append((w, d, a)); load[b] += w
for b, cs in q.items():
    py = "/home/ubuntu/gbt_venv/bin/python" if b == "ariel-ydf-3" else "python3"
    cs.sort(key=(lambda c: (c[1], c[2])) if b == "ariel-ydf-3" else (lambda c: -c[0]))
    L = ["#!/usr/bin/env bash", "set -uo pipefail", f"B={b}; PY={py}; WT=/home/ubuntu/wt/ew_inlined; RD=/home/ubuntu/ew_gbt; NEW=/home/ubuntu/spo_vs_gbt/bin_gbt_ew_vectorized; OLD=/home/ubuntu/spo_vs_gbt/bin_ew_inlined",
         "S=$WT/benchmarks/src/spaa27_experiments; REC=$WT/benchmarks/results/runtime/speedup_map_by_dataset; OUT=$RD/speedup_map_ew_$B.csv",
         "exec 9>/home/ubuntu/spo_vs_gbt/run_all.lock; flock 9; echo \"lock $(date -u +%FT%TZ)\"",
         "echo '[{\"csv\": \"'$REC'/speedup_map.csv\", \"match\": {\"dataset\": \"trunk_1000000_x_32\", \"max_depth\": 6, \"arm\": \"spo_gbt_rand_vec_fullproj\"}}]' > $RD/calib.json",
         "$PY $S/spaa_head_check.py --cells $RD/calib.json --base-bin-dir $OLD --head-bin-dir $OLD --skip-base --out-dir $RD/calibration --compare /bin/true"]
    L += [f"$PY $S/run_equal_width.py --source $REC/speedup_map.csv --datasets {d} --depths=6 --arms {a} --out $OUT --bin-dir $NEW --log-dir $RD/logs" for _, d, a in cs]
    L += [f"echo \"QUEUE_DONE $(date -u +%FT%TZ) ok=$(grep -c ',OK,' $OUT)/{len(cs)} kernel=$(grep -al 'EW_HWY_REG target=AVX3' $RD/logs/*.log | wc -l)\"", "sudo shutdown -h +20"]
    open(f"{OUT}/queue_{b}.sh", "w").write("\n".join(L) + "\n")
print(json.dumps({b: [len(q[b]), round(load[b] / 3600, 2)] for b in sorted(q)}), "h total", round(sum(load.values()) / 3600, 1), "$", round(sum(load.values()) / 3600 * 4.84))
