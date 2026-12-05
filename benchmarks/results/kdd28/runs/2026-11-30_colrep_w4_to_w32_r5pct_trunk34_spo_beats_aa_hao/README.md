# runs/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao

Measurement, stored once. Read by fig:column-replication-trunk. Index and rules: `benchmarks/results/kdd28/README.md`.

- **What:** column replication at W = 4/8/16/32, r = 0, 0.05, ..., 0.5, 0.6, ..., 1.0 (r = 0 run here), plus single-machine
  SPO, on the 34 trunks where single SPO beats AA in the 2026-11-23 trunk screen (rule F (a) and pooled (b), k = 1 dropped,
  the 4k/16k x 512/2048 k256 auc90 column sweeps thinned, user 2026-11-30)
- **Files:** `seed<s>/colrep_distacc_stamped/results.csv` (10,880 rows each) and `seed<s>/distacc_stamped/results.csv`
  (single:SPO, 170 each), s = 1-5, as the driver wrote them. 55,250 cells, all rc = 0
- **Profile:** `kdd28_hao.colrep_distacc_spo` (P = min(F, 1000), density 1.5, exponent 1, BINARY, split budget), single
  `kdd28_hao.distacc_single_spo`. In-process MULTI_THREAD workers, 2 threads per worker, single 4 threads
- **Settings:** 300 trees, depth 6, min_examples 5, EXACT, no validation, no early stopping
- **Eval suite:** rows stamped `kdd28_trunk_generator_screen` (same fold files, data_sha equal to the manifest on all 55,250).
  `kdd28_trunk_colrep_selected` (new, union of the 34 trunks) passes `params.py check-eval` on all 5 seeds
- **Machine:** EC2 ariel-ydf-4 (c8i.metal-96xl, i-07de26fdf094924be, on demand, SMT + turbo on, stopped after the run).
  Toolchain installed on the box with `benchmarks/SETUP_FRESH_BOX.md` (SKIP_DATASETS, SKIP_SMT). Shared-box timing
- **Date:** 2026-11-30 12:43Z to 2026-12-01 03:22Z (first launch at 12:03Z OOM-killed, see below)
- **Code:** git clone at `origin/main` 550acbbf + uncommitted `eval_suites.json` (the new suite), stamped `550acbbf-dirty`.
  `bazel build -c opt` (icx) on the box: `train_distributed_gbt` sha256 5fc8f745415b, `train_oblique_forest` 2cd6aad5a290
  (the same shas as the 4fc82eab wide-tall build). Launcher: `ariel_notes/results/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao/`
  (`run.sh`, `run_all.sh`, `check.sh`)
- **Scheduling:** 5 driver processes (one per seed). Phase 1 = trunk_shift_n100000_f1024_k256_auc90_rho0 alone (RAM guard
  1.3 GB per column copy: its W = 32 r = 1 cell peaks at 42 GB RSS, 15-tree probe), phase 2 = the other 33 (0.85 GB/copy).
  Slots 5 x 96, raised to 5 x 128 at 21:32Z and 5 x 160 at 01:32Z (CPU 20-43 % idle). Each raise restarted the drivers,
  which resumed from their CSVs (in-flight cells rerun). Run as a systemd unit with OOMPolicy=continue
- **Failed first launch:** 12:03Z with 0.33 GB/copy, 30 concurrent W = 32 cells of the 100k x 1024 trunk exceeded 755 GB.
  The OOM kill tore down the login session and every driver. No rows were written. Relaunched 12:43Z as above
- **Checks:** (1) 55,250 unique (dataset, fold, seed, W, r) and (dataset, fold, seed) single, all rc = 0 with an AUC.
  (2) data_sha equal to the suite manifest on every row. (3) profiles, bin shas, seeds, threads = 2W (4 single) as
  expected, no DRIFT/STOP. (4) held_cols: owned sums = F, spread <= 1 on all r > 0 cells (r = 0 logs print no ownership
  line). (5) smoke (1k trunk, W = 4, 85 cells) rc = 0. (6) single SPO: 850/850 cells equal the trunk screen's (d43e0809
  build) in test AUC and logloss
- **Raw cells:** box `~/results/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao/` on ariel-ydf-4 (EBS, kept
  when stopped): `cells/` (models 65 GB, cell logs), `cell_logs.tar.zst` (4.9 GB, sha256 c0a77d19...). Mirrored to the
  Mac: `csvs_and_driver_logs.tar.zst` (sha256 8fa3ef5e...) in gitignored `ariel_notes/results/.../box/`. Cell logs and
  models stay on the box (Mac disk had 12 GB free)
- **Read by:** fig:column-replication-trunk (`floats/appendix/fig-column-replication-trunk/`)

- **Trunk folds deleted on ariel-ydf-4 (2026-12-04, user request, 160 GB):** `~/results/2026-11-23_trunk_shape_and_generator_screen_spo_vs_aa_hao/data/folds`
  (78 trunks, 780 files). Symlinks into it (2026-11-23 and 2026-11-30 trunk runs) dangle. Rebuild: `benchmarks/data/prep_trunk_generator_screen_folds.py
  <out> --only <trunks>` (seed = crc32(name), folds seed 0), sha256-checked against `kdd28_trunk_generator_screen_manifest.sha256`. Note on the box:
  `data/FOLDS_DELETED.md`.
