# tab:ordinal-vs-native

Results behind the KDD28 float below. Rebuild the body with the generator command. Index and rules:
`benchmarks/results/kdd28/README.md`.

- **Labels:** `tab:ordinal-vs-native`
  - `tab:ordinal-vs-native`: caption: see main.tex. Full-width float page, AA-GBT and SPO-GBT side by side (2026-11-29)
- **Status:** pending rerun on this fork (user directive 2026-11-29). Every run below used PyPI ydf 0.16.1, not the fork,
  and is stashed under `outdated/`. The Overleaf table still shows those numbers until the rerun lands
- **Runs:** `outdated/2026-11-29_categorical_handling_aa_spo_gbt_spaa_eval_categorical_datasets_linux/` (replaces the macOS runs `2026-11-19_ordinal_vs_native` and
  `2026-11-22_categorical_dropped_vs_ordinal_aa_spo_gbt`, 2026-11-29). Run facts: `outdated/2026-11-29_categorical_handling_aa_spo_gbt_spaa_eval_categorical_datasets_linux/run_cells.py`
- **Profile:** none (the ydf Python package, not a `kdd28_params.json` profile)
- **Settings:** AA-GBT and SPO-GBT, ydf defaults, 300 trees, no validation, no early stopping, seed 1, 4 threads per cell.
  Arms: categoricals dropped, ordinal codes (NUMERICAL), mean label (pending), native (CATEGORICAL, AA only), SPO + native
  cat (SPO projections on numeric columns, native AA splits on categorical columns). SPO = SPARSE_OBLIQUE, BINARY weights,
  proto defaults
- **Eval suite:** `kdd28_tabarena33` folds of the 22 datasets in `outdated/2026-11-29_categorical_handling_aa_spo_gbt_spaa_eval_categorical_datasets_linux/cat_columns.json`
  (20 TabArena, 5 folds. homecredit-default, homesite-insurance from TabReD, 1 fold)
- **Machine:** Linux (run dir name). Details in the run's cell JSONs (host, platform, ydf_version)
- **Date:** 2026-11-29
- **Code:** `outdated/2026-11-29_categorical_handling_aa_spo_gbt_spaa_eval_categorical_datasets_linux/run_cells.py`
- **Generator:** run from the repo root, writes into the paper dir. Reads `results.csv` if present, else `cells/*.json`.
  `--run_dir` points it elsewhere (tests), `--out` writes elsewhere

```
python3 benchmarks/src/distributed_spo_gbt/paper/tables/make_ordinal_vs_native_table.py
```
- **Inputs:** `inputs.txt`
- **Raw cells:** `outdated/2026-11-29_categorical_handling_aa_spo_gbt_spaa_eval_categorical_datasets_linux/cells/`
