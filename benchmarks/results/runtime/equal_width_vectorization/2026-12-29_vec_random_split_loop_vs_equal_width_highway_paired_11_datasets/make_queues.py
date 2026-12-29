"""Paired queues: per cell, Vec. Random with the split loop, vectorized Equal Width (same binary) and, on some sets, stock Vec. Random. Order rotates per cell."""
import csv, json, sys
R = "benchmarks/results/runtime/speedup_map_by_dataset/"
OUT = sys.argv[1]
BOX = {"ariel-spaa-ew-2": ["trunk_1000000_x_2048", "trunk_15000_x_1600000", "trunk_150000_x_4096"],
       "ariel-spaa-ew-7": ["trunk_1000000_x_512", "trunk_150000_x_40000", "trunk_15000_x_400000", "trunk_1000000_x_32"],
       "ariel-ydf-3": ["EPSILON", "SUSY", "GiveMeSomeCredit", "higgs_10500000"]}
DEPTHS = {"higgs_10500000": [6, 10]}  # full HIGGS is most of its box's cost
STOCK = {"trunk_150000_x_4096", "trunk_15000_x_400000", "trunk_1000000_x_32", "EPSILON", "GiveMeSomeCredit"}
rec = {f: list(csv.DictReader(open(R + f))) for f in ("speedup_map.csv", "speedup_map_d20_box2.csv", "speedup_map_d20_box3.csv")}
tot = {}
for b, dss in BOX.items():
    py = "/home/ubuntu/gbt_venv/bin/python" if b == "ariel-ydf-3" else "python3"
    L = ["#!/usr/bin/env bash", "set -uo pipefail",
         f"PY={py}; WT=/home/ubuntu/wt/ew_inlined; RD=/home/ubuntu/ew_loop_test; NEW=/home/ubuntu/spo_vs_gbt/bin_ew_vectorized; OLD=/home/ubuntu/spo_vs_gbt/bin_ew_inlined",
         "S=$WT/benchmarks/src/spaa27_experiments; REC=$WT/benchmarks/results/runtime/speedup_map_by_dataset",
         'SRC="--source $REC/speedup_map.csv --source $REC/speedup_map_d20_box2.csv --source $REC/speedup_map_d20_box3.csv"',
         "exec 9>/home/ubuntu/spo_vs_gbt/run_all.lock; flock 9; echo \"lock $(date -u +%FT%TZ)\""]
    nr = ns = ne = 0; sec = 0.0
    n = 0
    for d in dss:
        for dep in DEPTHS.get(d, [6, 10, 16, 20, 24, -1]):
            for bins, arm in ((64, "spo_rf_rand_vec"), (256, "spo_rf_rand256_vec")):
                m = {"dataset": d, "max_depth": dep, "min_examples": 1, "arm": arm}
                f, r = next((f, r) for f, rs in rec.items() for r in rs
                            if r["status"] == "OK" and all(r[k] == str(v) for k, v in m.items()))
                c = f"$RD/cell_{n}.json"
                L.append(f"echo '" + json.dumps([{"csv": "@REC@/" + f, "match": m}]) + f"' | sed \"s#@REC@#$REC#\" > {c}")
                rnd = lambda B, o: f"$PY $S/spaa_head_check.py --cells {c} --base-bin-dir ${B} --head-bin-dir ${B} --skip-base --out-dir $RD/{o} --compare /bin/true"
                run = [rnd("NEW", "random_split"),
                       f"$PY $S/run_equal_width.py $SRC --datasets {d} --depths={dep} --arms spo_rf_ew{bins} --out $RD/ew_vectorized.csv --bin-dir $NEW --log-dir $RD/logs_ew"]
                nr += 1; ne += 1
                if d in STOCK:
                    run.append(rnd("OLD", "random_stock")); ns += 1
                # bins alternate inside a depth, so shift by the depth index too
                k = (n % 2 + n // 2) % len(run)
                L += run[k:] + run[:k]
                sec += float(r["train_s"]) * (0.95 + 0.9 + (1 if d in STOCK else 0)); n += 1
    ok = lambda o: f"$($PY -c \"import csv;print(sum(r['head_rc']=='0' for r in csv.DictReader(open('$RD/{o}/spaa_head_check.csv'))))\")"
    L += [f"echo \"QUEUE_DONE $(date -u +%FT%TZ) split {ok('random_split')}/{nr} ew $(grep -c ',OK,' $RD/ew_vectorized.csv)/{ne} stock {ok('random_stock')}/{ns}\"",
          "sudo shutdown -h +20"]
    open(f"{OUT}/queue_{b}.sh", "w").write("\n".join(L) + "\n"); tot[b] = (nr, ne, ns, round(sec / 60))
print(tot, "box-hours incl 15 min overhead each", round(sum(v[3] + 15 for v in tot.values()) / 60, 2), "$", round(sum(v[3] + 15 for v in tot.values()) / 60 * 4.84, 1))
