"""Split the 252 recorded EW cells over boxes (longest first, recorded train_s as weight) and write one queue per box."""
import csv, json, sys
from collections import defaultdict
REC = "benchmarks/results/runtime/speedup_map_by_dataset/equal_width/speedup_map_equal_width_rf.csv"
OUT = sys.argv[1]
TRUNK_BOXES = sys.argv[2].split(",")
HOME = {"CLIMSIM": "ariel-spaa-ew-3", "SHIFTS_WEATHER": "ariel-spaa-ew-3"}
rows = list(csv.DictReader(open(REC)))
q = defaultdict(list); load = defaultdict(float)
for r in sorted(rows, key=lambda r: -float(r["train_s"])):
    d = r["dataset"]
    if d.startswith("trunk_"):
        b = min(TRUNK_BOXES, key=lambda x: load[x])
    else:
        b = HOME.get(d, "ariel-ydf-3")
    q[b].append(r); load[b] += float(r["train_s"])
CAL = {"ariel-spaa-ew-3": [("CLIMSIM", "6")], "ariel-ydf-3": [("JANE_STREET", "6")]}
for b, cells in q.items():
    if not b.startswith("ariel-spaa-ew") or b == "ariel-spaa-ew-3":
        cells.sort(key=lambda r: r["dataset"])  # csv sets: dataset outer (warm page cache)
    py = "/home/ubuntu/gbt_venv/bin/python" if b == "ariel-ydf-3" else "python3"
    cal = [{"csv": "@REC@/speedup_map.csv", "match": {"dataset": d, "max_depth": int(m), "arm": "spo_rf_exact_hwy"}}
           for d, m in CAL.get(b, [("trunk_1000000_x_512", "10")])]
    L = ["#!/usr/bin/env bash", f"# SPO-RF Equal Width rerun (inlined lookup) on {b}: {len(cells)} cells. Holds run_all.lock.",
         "set -uo pipefail", f"B={b}; PY={py}; WT=/home/ubuntu/wt/ew_inlined; BIN=/home/ubuntu/spo_vs_gbt/bin_ew_inlined",
         "RD=/home/ubuntu/ew_rerun; S=$WT/benchmarks/src/spaa27_experiments; REC=$WT/benchmarks/results/runtime/speedup_map_by_dataset",
         "OUT=$RD/speedup_map_ew_$B.csv", 'SRC="--source $REC/speedup_map.csv --source $REC/speedup_map_d20_box2.csv --source $REC/speedup_map_d20_box3.csv"',
         "exec 9>/home/ubuntu/spo_vs_gbt/run_all.lock; flock 9; echo \"[ew] lock $(date -u +%FT%TZ)\"",
         "cat > $RD/calib.json <<J", json.dumps(cal).replace("@REC@", "$REC"), "J",
         "$PY $S/spaa_head_check.py --cells $RD/calib.json --base-bin-dir $BIN --head-bin-dir $BIN --skip-base --out-dir $RD/calibration --compare /bin/true"]
    for r in cells:
        L.append(f"$PY $S/run_equal_width.py $SRC --datasets {r['dataset']} --depths={r['max_depth']} --arms {r['arm']} --out $OUT --bin-dir $BIN --log-dir $RD/logs")
    L += ["echo \"[ew] QUEUE_DONE $(date -u +%FT%TZ) ok=$(grep -c ',OK,' $OUT)/" + str(len(cells)) + "\""]
    L.append("sudo shutdown -h +20  # time to mirror, results stay on EBS")
    open(f"{OUT}/queue_{b}.sh", "w").write("\n".join(L) + "\n")
print(json.dumps({b: [len(q[b]), round(load[b] / 3600, 2)] for b in sorted(q)}), sum(map(len, q.values())))
