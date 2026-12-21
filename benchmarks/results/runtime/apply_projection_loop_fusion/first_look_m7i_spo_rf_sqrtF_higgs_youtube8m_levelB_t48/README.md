# First look: ApplyProjection loop fusion at sqrt(F), SPO-RF, HIGGS + YouTube-8M (2026-12-19 UTC, ariel-ydf-2)

Stage `quick` of `benchmarks/src/microbenchmarks/apply_projection_loop_fusion/run_loop_fusion_microbench.sh`, origin/main
779d30dd plus that directory, m7i.metal-24xl, 48 pinned threads, Level B (AP + real finder), arm-blocked, rotated and
reversed order. Run 01:14-01:53 UTC, exit 4 (bridge failed, by design the arm cells still ran). Box self-stopped, then
restarted about 5 min to mirror. About 1 box-hour, about 5 USD. Box probe: `blk4_revrem_keep0`. V1/V2 passed. S-copy drift <= 0.24 %.

## Gates (measured, `s2a/*_bridge.txt`, `s2a/*_closure.txt`)

| | bridge gated bins failing | weighted mean | coverage | closure | AP share f | AP + finder f_B |
|---|---|---|---|---|---|---|
| HIGGS (P = 6) | 7 (32-1024 rows: cold 1.25-2.24x, self_warm 0.23-0.41x) | 1.235 | 0.910 | 0.875 PASS | 0.311 | 0.725 |
| YouTube-8M (P = 34) | 1 (root bin, 2 % of AP time) | 0.957 | 0.868 | 1.072 PASS | 0.501 | 0.910 |

## Arms (Level B node time / S-lib, reversed-order pass, `prediction_*.txt`)

| arm | HIGGS | YouTube-8M | best node-size gate |
|---|---|---|---|
| S-copy | 1.040 | 1.033 | none |
| S-sorted | 1.054 | 1.051 | none |
| F-anchor | 1.332 | 1.399 | none (never helps) |
| F-batch(P) | 1.311 | 1.334 | none |
| T-tile(auto) | 1.015 | 1.082 | HIGGS >= 370k rows, S_a 0.25 % |

Fused arms are 1.3-1.5x slower at every node size from 8 rows to 262k (per-octave breakdown recomputed from
`s2r/nodes_*`). Reruns are <= 6 % of fused node time. S-copy is 4-7 % slower than S-lib even AP-only (Level A diag),
a codegen cost of the local precise-fp build (measured), which every local arm carries.

Reading (hypothesis, untested): T-tile also materializes all P outputs before the finder and costs only 0-15 %, so the
fused penalty is mostly in the fused kernels themselves, not output materialization. Level A cells with the fused arms
(stage `all`) would test it. Either way, at sqrt(F) register fusion buys nothing and costs 30-50 % of AP + finder time.
