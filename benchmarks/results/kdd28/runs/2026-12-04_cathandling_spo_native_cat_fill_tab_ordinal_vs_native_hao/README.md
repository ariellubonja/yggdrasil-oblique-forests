# runs/2026-12-04_cathandling_spo_native_cat_fill_tab_ordinal_vs_native_hao

Measurement, stored once. tab:ordinal-vs-native reads it through `floats/accuracy/tab-ordinal-vs-native/inputs.txt`.
The table's "SPO + AA-native CAT" column (`spo_native_cat`: SPO projections over the numerical columns, axis-aligned
CATEGORICAL splits on the categorical ones) for the 37 sets outside the SPAA paper eval. Every other arm of those sets is in
`runs/2026-12-03_cathandling_table_arms_multiclass_cc18_wide_widetall_beyondarena_widereal_aa_spo_gbt_hao`.

- **Files:** `run/cathandling_{multiclass,cc18,wide,wide_tall,beyondarena,wide_real}/results.csv` (207 rows, all rc = 0) +
  `logs/` (argv on line 1), `driver.log`, `launch.sh`, `mem.log` (once a minute: used RAM, largest cell RSS),
  `derived/<suite>/codes_check.json` (code check of the trained sets, all clean). `driver_try*.log`: launch attempts that
  stopped in pre-flight (missing `--derived_root`, missing code check, check-codes needing `--only`), no cell ran.
- **Sets:** multiclass 7 x 5 folds, CC18 10 x 10 (incl. bank-marketing, churn, credit-g, shown as "(CC18)" rows), wide
  christine and dota2, wide-tall 7 sets, BeyondArena 9, wide-real jasmine and sylva_agnostic. Not run: adult,
  credit-approval, cylinder-bands, dresses-sales, hcdr_main (non-integer categorical codes on their mean-imputed folds),
  newsgroups_drift (invalid data), pascal_dna (dropped from the table, user 2026-12-04).
- **Settings:** profile `kdd28_hao`, 300 trees, depth 6, seed 1, 4 threads per cell, no validation, no early stopping.
- **Machine:** EC2 r8i.24xlarge `ariel-ydf-big-disc` (i-0a0cf01e612fff17b), 24 cells at a time. 2026-12-04 23:37 to
  2026-12-05 01:10 UTC. Peak cell RSS 15.4 GB (bosch), peak box RAM 93 GB.
- **Code:** `~/wt/main-20261204` at origin/main `100a41f3`, built on the box (`bazel build -c opt`), `train_oblique_forest`
  sha256[:12] `2cd6aad5a290` (same as the 2026-11-29 run). Folds: the suites' own files, copied to the same paths.
