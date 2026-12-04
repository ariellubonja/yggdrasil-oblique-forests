# runs/2026-12-02_trunk43_spo_w1_aa_w4_and_mix21_colrep_w16_r0_to_50pct_hao

Measurement, stored once. Read by the trunk block of tab:naive-dist-spo-accuracy-diminishes and fig:accuracy-where-spo-outperforms-aa-trunk.
Index and rules: `benchmarks/results/kdd28/README.md`.

- **What (user request 2026-12-02):** on the 43 trunks of dataset list `trunk_table_selected@1` (eval suite
  `kdd28_trunk_table_selected`): SPO-GBT at W = 1 and distributed AA-GBT at W = 4, the table's empty cells. Distributed AA
  is run at one W and shown at every W. Plus W = 16 random column replication r = 0.01..0.5 on the 21 mixture-screen trunks
  (the 22 trunk-screen trunks have it in `runs/2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao` and
  `runs/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao`): status in the colrep bullet below
- **Why AA at one W:** distributed AA test AUC does not depend on W. Measured 2026-12-02 over every recorded kdd28_ydf
  `W:AA` cell with more than one W: 550 of 550 (dataset, fold, seed) keys identical at W = 1, 4, 8, 16, 32. Here AA W = 4 is
  also identical across the 5 seeds on all 215 (dataset, fold) pairs
- **Files:** `<member>/<arm>/seed<s>/distacc_stamped/results.csv`, member `trunk_screen` (22 trunks, suite
  kdd28_trunk_generator_screen, folds of the 2026-11-23 screen) or `mix_screen` (21, suite kdd28_trunk_mix_screen), arm
  `kdd28_hao_w1` (1:SPO, profile kdd28_hao.distacc_spo, 2 threads) or `kdd28_ydf_aa_w4` (4:AA, kdd28_ydf.distacc_aa, 8 threads).
  1,075 + 1,075 cells, all rc = 0
- **Code:** git clone at `origin/main` d0d93299 + uncommitted `dataset_lists.{py,json}` (list trunk_table_selected@1, committed
  later as f3ba2855), stamped `d0d93299-dirty`. Built on the run box: `train_distributed_gbt` f171a9eec46b, `train_oblique_forest`
  2cd6aad5a290 (the same shas as the c8i builds of the 2026-11-30 and 2026-12-01 trunk runs)
- **Machine:** EC2 ariel-ydf-4 retyped c8i.metal-96xl -> m8i.metal-96xl (no c8i.metal capacity 2026-12-02, same Xeon 6975P-C),
  SMT + turbo on. Colrep seeds 4-5 sharded to ariel-ydf-5 (m8i.96xlarge, same CPU model, toolchain from SETUP_FRESH_BOX.md, binaries
  built there with the same shas, mixture folds rebuilt there: 210/210 match the manifest)
- **Checks:** `params.py check-eval` per row OK (coverage flags only the suites' datasets outside the list, by design).
  `dataset_lists.py check trunk_table_selected@1`: W = 1 and AA rows cover the 43 trunks exactly. Profile checks in the table
  generator OK. No duplicate keys
- **Result:** table means over 43 trunks: SPO single .8276, W = 1 .8276, W = 4/8/16/32 .8260/.8241/.8192/.8126, AA single .8034,
  AA distributed .8033
- **Colrep W = 16 (mixture trunks):** profile `kdd28_hao.colrep_w16_r0_to_50pct`, 8,400 cells + 10 r = 0 cross-machine identity cells
  (seed 1). Done 2026-12-02 19:21Z: 8,410 rows, all rc = 0. Seeds 1-3 on ariel-ydf-4, seeds 4-5 on ariel-ydf-5 (m8i.96xlarge: its
  rows say `m8i.metal-96xl-ondemand-smt-turbo` because the shard reused run.sh's machine label. Same CPU and binaries). The 10 seed-1
  r = 0 cells (m8i) equal the 2026-12-01 16:SPO cells (c8i) in test AUC and logloss, 10 of 10
- **Launch:** `launch/` (run.sh: one driver per seed x member x arm, `ONLY=colrep`, `SEEDS`). The first fill unit ended with a bash
  syntax error after all its drivers finished (run.sh edited while it ran): no cells affected
