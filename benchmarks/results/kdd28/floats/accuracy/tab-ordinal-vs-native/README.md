# tab:ordinal-vs-native

Results behind the KDD28 float below. Rebuild the body with the generator command. Index and rules:
`benchmarks/results/kdd28/README.md`.

- **Labels:** `tab:ordinal-vs-native`
  - `tab:ordinal-vs-native`: caption: see main.tex. Full-width float page, AA-GBT and SPO-GBT side by side
- **Status:** current (appendix tier, Evaluation Setup). Rerun on this fork through the harness, 2026-11-29. The stashed
  PyPI-ydf runs are under `outdated/2026-11-29_categorical_handling_*`
- **Runs:** `runs/2026-11-29_categorical_handling_ordinal_vs_native_aa_spo_gbt_hao_fork_harness_spaa_eval/` (1020 cells, 10 arms, 22 datasets, seed 1)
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
- **Generator:** run from the repo root, writes into the paper dir. Checks every row against the profile and the eval
  suite (exit 2 on mismatch)

```
python3 benchmarks/src/distributed_spo_gbt/paper/tables/make_ordinal_vs_native_table.py
```
- **Inputs:** `inputs.txt`
- **Raw cells:** `runs/2026-11-29_categorical_handling_ordinal_vs_native_aa_spo_gbt_hao_fork_harness_spaa_eval/cathandling/logs/`
