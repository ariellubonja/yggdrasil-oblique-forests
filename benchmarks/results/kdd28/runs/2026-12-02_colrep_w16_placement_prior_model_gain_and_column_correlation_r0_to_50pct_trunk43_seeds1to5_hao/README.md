# runs/2026-12-02_colrep_w16_placement_prior_model_gain_and_column_correlation_r0_to_50pct_trunk43_seeds1to5_hao

Measurement, stored once. Index and rules: `benchmarks/results/kdd28/README.md`.

- **What:** column placement arms prior_model_gain and column_correlation at W = 16, r = 0.01..0.5 (profiles
  `kdd28_hao.colrep_{prior_model_gain,column_correlation}_w16_r0_to_50pct`, added 2026-12-02), on the 43 trunks of
  `trunk_table_selected@1` (22 of eval suite `kdd28_trunk_generator_screen`, 21 of `kdd28_trunk_mix_screen`), seeds 1-5, 5 folds.
  User request 2026-12-02: "run mixture on full and the col-rep for the others" (placement to r = 0.5 on all 43 trunks).
  Random-replication counterparts: `runs/2026-12-02_trunk43_spo_w1_aa_w4_and_mix21_colrep_w16_r0_to_50pct_hao` (mixture) and the
  sources of fig:column-replication-w16-trunk (the 22).
- **Steps per group and seed** (`launch/run_placement.sh`, copy of the trunk34 run's): r = 0 W = 16 SPO priors with owner dumps
  (`launch/run_prior_r0.py`, profile `kdd28_hao.distacc_spo`, `--only` now matches exact dataset names), `make_placement.py` per dump
  (prior_model_gain via `show_model` on the r = 0 model), then the driver's `colrep_placement` table with `--dataset_list
  trunk_table_selected@1 --colrep_grid w16_r0_to_50pct`. No `--skip_duplicate_replica_counts`: with F >= 256 every r of the grid
  gives a different per-worker count.
- **Data:** folds of the trunk34 run (`folds34`, the 22) and of the mixture screen (the 21) on ariel-ydf-4, mixture folds rebuilt on
  ariel-ydf-5 for the trunk43 shard. Hashes checked by the driver's eval-suite pre-flight.
- **Code:** the trunk43 run's checkout on each box (origin/main d0d93299 + dataset_lists.{py,json}) plus kdd28_params.json with the
  two new profiles (`launch/incoming/patch_params.py`). Rows stamped `git = d0d93299-dirty`. Binaries built on each box:
  train_distributed_gbt f171a9eec46b, train_oblique_forest 2cd6aad5a290, show_model 4f79a84e8237 (same shas on both boxes).
- **Machines:** ariel-ydf-4 (m8i.metal-96xl): trunk seeds 1-5 (one stream, 240 slots), mixture seeds 1-2 (one stream, 240 slots).
  ariel-ydf-5 (m8i.96xlarge): mixture seeds 3, 4, 5 (one stream each, 160 slots). In-process MULTI_THREAD, 2 threads per worker,
  `--max_weight 16`, memory guard 650 GB per stream (0.7 GB per copy + 3 GB per cell). SMT and turbo on.
- **Dates:** launched 2026-12-02 19:28Z (ydf-4) and 19:30Z (ydf-5). Done 2026-12-03 01:33Z (ydf-5) and 02:27Z (ydf-4). Both boxes stopped (01:37Z, 02:41Z).
- **Expected:** 1,075 priors + 34,400 placement cells (43 x 25 x 16 r x 2 strategies). Estimate ~500 cell-hours, ~8-9 h on the two
  boxes (from the random arm's wall time on the same trunks, hypothesis until measured).
- **Launchers, logs:** `launch/` here, logs mirrored to `ariel_notes/results/<this run>/box/` at the end.

## Efficiency review at 1 h (2026-12-02 20:30Z, Opus high)

- Throughput: ydf-4 place-trunk 48 cells/min, place-mix12 9.8. ydf-5 about 13.5 for the box. Both boxes 93–96 % CPU busy.
- Projected finish: ydf-5 about 01:45–02:00Z, ydf-4 about 03:30Z. About $250 left.
- Acted: `launch/rebalance_trunk_tail.sh` (unit `place-rebal` on ydf-4). Whichever of ydf-4's groups exits first (trunk 1–5 or mix 1 2), it stops the other unit and restarts its unfinished seeds as `<unit>-480` at 480 slots (was 240), so the tail does not leave half the box idle. Widened at 22:10Z from trunk-only, since mix cells run slower than the review projected (ydf-5 at 575–627 of 3,360 per seed after 2 h 17 min). Expected saving 35–45 min, $12–15 (hypothesis, untested).
- Not acted: c8i ($17.99/h vs $20.32/h) is for the next run. Serial make_placement (about $8 in all) gets `xargs -P` next time.
- prior_model_gain and column_correlation give identical models on 73 of 1,335 pairs so far, mostly at r = 0.01–0.02 (likely identical replica sets, hypothesis, untested).

## Prior identity check (2026-12-02 21:10Z)

The r = 0 W = 16 priors equal the earlier cells on test AUC and logloss: trunk seed 1 110/110 vs
`runs/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao/seed1/colrep_distacc_stamped` (r = 0, W = 16), and mix
seeds 1, 3, 4, 5 105/105 each vs `runs/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao/kdd28_hao/seed<s>` (16:SPO).

## ydf-5 done (2026-12-03 01:33Z)

Mix seeds 3, 4, 5: 3,360 placement cells each, all rc = 0, no duplicate keys. Outputs except trained models are in
`ariel_notes/results/<run>/box_ydf5/ydf5_outputs.tgz` (740 MB). Run models (about 4 GB per seed) stay on the stopped box's EBS.
ydf-5 stopped 01:37Z.

## Done (2026-12-03 02:27Z)

- 34,400 placement cells (trunk 17,600, mix 16,800), all rc = 0, one row per (dataset, fold, strategy, r), test AUC on every row.
  One git (d0d93299-dirty), one train_distributed_gbt sha (f171a9eec46b), profiles `kdd28_hao.colrep_{prior_model_gain,column_correlation}_w16_r0_to_50pct`.
- Files here: `<trunk|mix>/seed<s>/colrep_placement/results.csv` (placement cells), `<trunk|mix>/seed<s>/prior_r0/results.csv`
  (r = 0 W = 16 priors), `logs/queue_placement_ydf{4,5}.log`, `launch/`.
- Placement files and owner dumps (114 MB compressed, too big for git) plus per-cell logs and prior models are in
  `ariel_notes/results/<run>/box_ydf{4,5}/ydf{4,5}_outputs.tgz`. Each cell's `placement_sha` column names its placement file.
  Run models stay on the stopped boxes' EBS.
- `params.py check-eval --suite <kdd28_trunk_generator_screen|kdd28_trunk_mix_screen>`: only the "not comparable with
  tab:accuracy-hao-vs-ydf-params-single-machine" line, the same as the committed mixture colrep CSVs.
- Cost: about 7.2 box-hours on ydf-4 and 6.1 on ydf-5, about $270 on demand. Sum of train_s: 322 h.
- Used by fig:column-replication-w16-trunk (placement mean lines, Overleaf 9c4a98b, 2026-12-03).
