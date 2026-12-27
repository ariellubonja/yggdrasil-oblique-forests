# Single-machine virtual workers vs distributed random colrep, W = 16, r = 0..1, 23 sets, seeds 1-5 (kdd28_hao)

- **What:** `train_oblique_forest --virtual_workers 16 --virtual_column_replication r` (profile
  `kdd28_hao.colrep_vw_w16_r0_to_100pct`, driver tables `colrep_vw_distacc`, `colrep_vw_cc18`, `colrep_vw_reg`), r = the 17 values
  of `colrep_w16_r0_to_100pct`. Datasets: where_spo_beats_aa_cls_w16@1 and _reg_w16 without prostate, top_tagging, loan_default.
  11,390 cells, all rc = 0, eval-suite pre-flight OK on every driver.
- **Code and box:** origin/main d9977482, built on ariel-ydf-4 (m8i.metal-96xl, icx 2025.2.1), `train_oblique_forest` sha256 00ba8bbbde13.
  4 threads per cell (as the recorded single SPO cells). Run 2026-12-10 21:54Z to 23:19Z. Scripts: setup.sh, run.sh,
  watch_eps_then_restart_small.sh (+20 min review). Results `box/<group>/seed<s>/<table>/results.csv`, logs `box/logs_all.tgz`.
- **Cost (on-demand, estimate from box hours):** ariel-ydf-4 ~1.6 h ≈ $32, ariel-ydf-8 ~5 min idle (no data there) ≈ $1.5.
- **Comparison:** `compare_vw_vs_dist.py box compare`, paired on (dataset, fold, seed, r) against the float's derived CSVs
  (`tab-naive-dist-spo-accuracy-diminishes/derived/hao_{cls,reg}_w16_r0_to_100pct/`). 11,390 of 11,390 cells paired.
- **Result:** mean VW - dist gap over the 21 classification sets within ±0.08 AUC pts at every r (median within ±0.06).
  AUC loss vs single SPO at r = 0: dist 1.139 pts, VW 1.108 pts, Pearson 0.972 across datasets. r = 1 VW equals single SPO
  on every dataset (checked mean, same folds and seeds).
- **Tracked copy (2026-12-27):** copied from `ariel_notes/results/<this name>/`. Per-cell logs (`box/logs_all.tgz`, 18 MB) are not
  tracked, they stay in that gitignored folder and on ariel-ydf-4 (`~/results/<this name>/`). `compare_vw_vs_dist.py` rerun here
  gives a byte-identical `compare/per_dataset_r.csv`. These cells predate `3db9a005` (job cap removed), as do their references.
