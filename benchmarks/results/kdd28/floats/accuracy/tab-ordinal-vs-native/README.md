# tab:ordinal-vs-native

Results behind the KDD28 float below. Rebuild the body with the generator command. Index and rules:
`benchmarks/results/kdd28/README.md`.

- **Labels:** `tab:ordinal-vs-native`, `tab:ordinal-vs-native-part2`
  - `tab:ordinal-vs-native`: caption: see main.tex. Full-width float page, AA-GBT and SPO-GBT side by side
  - `tab:ordinal-vs-native-part2`: `\ContinuedFloat` page, body `table_ordinal_vs_native_part2_body.tex` (groups from CC18 on, Mean row)
- **Status:** current (appendix tier, Evaluation Setup). Rerun on this fork through the harness, 2026-11-29. The stashed
  PyPI-ydf runs are under `outdated/2026-11-29_categorical_handling_*`
- **Runs:** `runs/2026-11-29_categorical_handling_ordinal_vs_native_aa_spo_gbt_hao_fork_harness_spaa_eval/` (1020 cells, 10 arms, 22 datasets, seed 1)
- **Planned rows (2026-12-03):** `derived/planned_datasets.json` (41 classification sets of `params/cat_columns.json` from the CC18,
  wide, TabArena multiclass, wide-tall, BeyondArena and wide-real suites) prints gray 0/n rows, outside the Mean. Not run yet.
  Regression sets are left out (AUC table)
- **Profile:** `kdd28_hao` arms `distacc_single_aa`, `distacc_single_spo` (generator default, `kdd28_params.json` `_generators`)
- **Settings:** see the run README. AA = `--ydf_defaults`, SPO = Hao (exponent 1, max 1000, density 1.5, BINARY, EXACT),
  300 trees, no validation, no early stopping, 4 threads. Native: `--categorical_columns`. SPO + AA-native CAT:
  `--categorical_columns --oblique_categorical_axis_aligned`
- **Eval suite:** `kdd28_tabarena33`, appendix tier (`eval_suites.json` `_generators`): rows on the suite's folds plus
  the registered transforms `drop_categoricals`, `mean_label`, `mean_label_oof` (`params/transforms.py`), dataset subset
  = the 22 sets with categorical columns
- **Machine:** EC2 c8i.96xlarge ariel-ydf-1
- **Date:** 2026-11-29
- **Code:** `benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py --tables cathandling`
- **Other suites (2026-12-03):** the same driver has one table per (suite, task): `cathandling_multiclass`, `_reg`, `_cc18`,
  `_wide`, `_wide_tall`, `_wide_tall_reg`, `_beyondarena`, `_beyondarena_reg`, `_wide_real` (`CAT_TABLES`). Datasets and folds
  come from the eval suite, columns from `params/cat_columns.json` (`benchmarks/data/build_cat_columns.py`, 86 suite entries).
  Fold roots: `--cat_folds table=root,...` (a root may hold `{dataset}`, BeyondArena). Derived folds:
  `transforms.py apply <t> --suite <suite> --folds <root> --out <derived_root>/<suite>`. Regression tables report test RMSE.
  Smoke (Mac, default build): `ariel_notes/results/2026-12-03_cathandling_all_suites_harness_smoke/`
- **Run order per suite (2026-12-03):** `transforms.py check-codes --suite <s> --folds <root> --out <derived dir>`, then
  `transforms.py apply <t>` for the dropped / mean-label arms, then the driver. The driver stops a table when a fold it would
  run is not recorded with integer categorical codes for its current files (`codes_check.json`). Measured on the local CC18
  folds: adult, credit-approval, cylinder-bands, dresses-sales carry mean-imputed categorical NaN (folds older than the
  2026-11-29 mode rule). They stay blocked until rebuilt, or run the rest with `--exclude`. transforms.py now streams files
  (code sha c53a89786ca387ad -> 1131530b40781c33, classification output byte-identical): the 2026-11-29 derived folds need `apply` again
  before the driver accepts them.
- **Planned rows left out:** CC18 bank-marketing, churn and credit-g (their TabArena versions are rows). The generator reads
  the SPAA paper eval only: rows of the other suites need a generator change once they land
- **Generator:** run from the repo root, writes into the paper dir. Checks every row against the profile and the eval
  suite (exit 2 on mismatch)

```
python3 benchmarks/src/distributed_spo_gbt/paper/tables/make_ordinal_vs_native_table.py
```
- **Inputs:** `inputs.txt`
- **Raw cells:** `runs/2026-11-29_categorical_handling_ordinal_vs_native_aa_spo_gbt_hao_fork_harness_spaa_eval/cathandling/logs/`
