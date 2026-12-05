# runs/2026-12-03_cathandling_table_arms_multiclass_cc18_wide_widetall_beyondarena_widereal_aa_spo_gbt_hao

Measurement, stored once. tab:ordinal-vs-native reads it through `floats/accuracy/tab-ordinal-vs-native/inputs.txt`.
Recovered 2026-12-04 from the box disks of the stopped run `2026-12-03_cathandling_all_suites_spo_ordinal_aa_cat_hao`
(its local copy was deleted). Only the table's arms and datasets are kept: the `spo_ordinal_aa_cat` arm (code reverted in
`8c8d97dc`), the regression suites, and the `_full` wide-tall cells are dropped.
bank-marketing, churn and credit-g of CC18 show as "<name> (CC18)" rows. Models not kept.

- **Files:** `run/cathandling_{multiclass,cc18,wide,wide_tall,beyondarena,wide_real}/results.csv` + `logs/`, all rc = 0.
  9 arms each (`aa_/spo_` x dropped, ordinal, meanlabel, meanlabel_oof, plus `aa_native`). `spo_native_cat` was not run.
  `box_<ip>/`: launch scripts and driver logs of ydf-1 (multiclass, CC18, wide) and big-disc (wide-tall).
- **Boxes:** multiclass/CC18/wide on ariel-ydf-1 (c8i.96xlarge), wide-tall on ariel-ydf-big-disc (r8i.48xlarge, then
  r8i.24xlarge), BeyondArena on ariel-ydf-7, wide-real on ariel-ydf-4. 4 threads per cell, seed 1, profile `kdd28_hao`.
- **Code:** box checkouts at `97699933` (ydf-1, -7, -4) and `5cd30470` (big-disc), rows' `git`/`bin_sha` columns. Both include
  `ceb72b34` (axis_aligned_features, empty for these arms: identity check PASS, 8 arms).
- **Not run (refused or excluded):** adult, credit-approval, cylinder-bands, dresses-sales, hcdr_main (code check:
  non-integer categorical codes on their older mean-imputed folds), newsgroups_drift (invalid data), pascal_dna (dropped from the table, user 2026-12-04).
- **Eval suite:** union `kdd28_cathandling_classification` (appendix tier), rows keep their member suite's stamp.
