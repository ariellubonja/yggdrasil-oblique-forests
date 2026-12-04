# runs/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao

Measurement, stored once. Read by tab:naive-dist-spo-accuracy-diminishes (trunk block) and fig:accuracy-where-spo-outperforms-aa-trunk.
Index and rules: `benchmarks/results/kdd28/README.md`.

- **Question:** which mixture trunks (sim = mix, the generator where naive distributed SPO-GBT loses most) pass rule F
  (single SPO beats AA), and how much does SPO lose at W = 4/8/16/32, r = 0 on them (user request 2026-12-01: swap linear
  trunks for mixture trunks so the distributed loss is plain in the table)
- **Files:** `kdd28_hao/seed<s>/distacc_stamped/results.csv` (single:SPO on all 23 trunks, SPO W = 4/8/16/32 on the 21
  passers) and `kdd28_ydf/seed<s>/distacc_stamped/results.csv` (single:AA, 23 trunks), s = 1-5, as the driver wrote them.
  3,250 cells, all rc = 0. `derived/` = `select_mix_screen.py` output. `what_changed.csv` + `fold_meta/` = generator settings.
  `identity_check/` = binary identity check (below). `launch/` = box scripts
- **Data:** `benchmarks/data/prep_trunk_generator_screen_folds.py --suite mix_screen` (`grid_mix()`): rows {16k, 100k} x
  cols {256, 512} x k {16, 64, 256} x Bayes AUC {.90, .97}, rho 0, minus the 3 mixes already in the 2026-11-23 screen, plus
  k64 auc .75 at 256 cols: 23 trunks. Fold sha256 recorded on the box in `benchmarks/data/kdd28_trunk_mix_screen_manifest.sha256`
  (230 files). Eval suite `kdd28_trunk_mix_screen`
- **Rule F:** effect > 0.005 AUC, BH q = 0.05 on the one-sided paired t over seed-averaged folds, effect > 0 in every seed.
  BH pooled over 101 rows (these 23 + the 78 of `runs/2026-11-23_trunk_shape_and_generator_screen_spo_vs_aa_hao`, user
  2026-12-01). 21/23 pass. Fail: 512-col k16 auc .97 at 16k and 100k (+0.0046, +0.0048, under the floor). The 78 old rows
  keep exactly their 44 passers under the pooled BH. The selector reproduces the old screen's p values (rel. diff < 5e-6)
- **Profiles:** SPO `kdd28_hao.distacc_single_spo` / `kdd28_hao.distacc_spo` (W = 4/8/16/32, `--workers`), AA
  `kdd28_ydf.distacc_single_aa`. In-process MULTI_THREAD workers, 2 threads per worker, single 4 threads. 300 trees, depth 6,
  EXACT, no validation, no early stopping
- **Code:** git clone at `origin/main` aecdb0ce + uncommitted prep script and `eval_suites.json`, stamped `aecdb0ce-dirty`.
  `bazel build -c opt` (icx) on the box: `train_oblique_forest` sha256 2cd6aad5a290 (same as the 2026-11-30 trunk run),
  `train_distributed_gbt` f171a9eec46b (new: 0ebe391e/d26b55d9 touched distributed_gradient_boosted_trees.cc)
- **Identity check (new distributed binary):** W = 4/8/16/32 (arm distacc_spo) on trunk_mix_n16000_f256_k16_auc90_rho0 and
  trunk_shift_n4000_f1024_k64_auc90_rho0, seed 1, 5 folds: 40/40 cells equal the 2026-11-30 run's colrep r = 0 cells (old
  binary 5fc8f745) in test AUC, logloss and data_sha. So distacc_spo here and colrep r = 0 there are the same models
- **Checks:** `params.py check-eval --suite kdd28_trunk_mix_screen` OK on all 10 CSVs. Profile checks in the table generator
  OK. threads = 2W (4 single). No duplicate keys
- **Result:** mean over the 21 passers, SPO W minus single SPO: W = 4 -0.22, W = 8 -0.49, W = 16 -1.16, W = 32 -2.07 AUC pts
  (AA -2.78). 8/21 fall below single AA at W = 32. Table mean over 43 trunks: single .8276, W = 32 .8126 (-1.50 pts), AA
  .8034. Over the previous 34: -0.66 pts
- **Machine:** EC2 ariel-ydf-4 (c8i.metal-96xl, on-demand, SMT + turbo on), stopped after the run. 2026-12-01 13:39Z-15:18Z
- **Raw cells:** gitignored `ariel_notes/results/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao/box/`
  (`box_all_but_fold_data.tar.zst`, CSVs + cell and driver logs, no models, sha256 104e63a4...). Models and folds (31 GB) on
  ariel-ydf-4 `~/results/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao/`
