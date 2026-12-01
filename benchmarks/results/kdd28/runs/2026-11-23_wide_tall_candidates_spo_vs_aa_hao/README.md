# Wide-and-tall candidates: single SPO-GBT (Hao) vs AA-GBT, seeds 1-5

- **What:** public sets with F >= 100 features and >= 100k rows (user request 2026-11-23), single-machine SPO-GBT
  (`kdd28_hao.distacc_single_spo`) vs AA-GBT (`kdd28_ydf.distacc_single_aa`), seeds 1-5, eval suite
  `kdd28_wide_tall_candidates`. Classification (binary, multiclass as majority-vs-rest): test AUC. Regression: harness
  `--task regression`, test RMSE. 24 datasets x 2 arms x 5 seeds = 240 jobs, every fold of each (`cells/`).
- **Float:** `tab:accuracy-hao-vs-ydf-params-single-machine`, wide-and-tall continuation page, all 24 sets (user 2026-12-01),
  check marks = rule F: prostate, top_tagging (test AUC) and loan_default (test RMSE). `select_wide_tall_candidates.py` (rule F:
  floor 0.005 AUC / 1 % RMSE, BH q=0.05 on the one-sided paired t, positive in every seed) writes
  `derived/candidates_per_dataset.csv`, `derived/candidates_report.txt` and, with `--meta <fold build root>`,
  `derived/what_changed.csv` (shapes, categorical columns, label std).
- **Not here:** newsgroups_drift (invalid data, excluded), the 8 pascal sets (on hold, not rerun on this build).
- **Data:** folds from `benchmarks/data/prep_wide_tall_candidate_folds.py` (sources and pins:
  `benchmarks/data/kdd28_wide_tall_candidates_manifest.json`, hashes: `.sha256`). Categoricals to ordinal codes, numeric NaN
  to training-fold mean, categorical NaN to the training-fold most frequent category (rule of 2026-11-29: amex_last_statement,
  bnp_paribas, bosch, ieee_cis_fraud, springleaf were rebuilt for it). cv5 = 5 stratified CV folds seed 0 (KFold for
  regression). One holdout fold: shipped splits (istella, mslr_web30k, top_tagging) and chrono 80/20 (the four TabReD `*_full`).
- **Code:** commit 4fc82eab (origin/main), icx build on the box, `train_oblique_forest` sha 2cd6aad5a290 (a from-scratch rebuild
  reproduced the sha), driver `run_kdd28_ydf_ec2.py` via `run_queue.py` (`--jobs` per box). 4 threads per training.
- **Machines:** two EC2 r8i.48xlarge (Xeon 6975P-C, 192 vCPU, SMT on), 2026-11-29 22:21Z to 2026-12-01 08:42Z. Box 1
  `ariel-ydf-big-disc` (maps, delivery, cooking, weather, bosch, part of kitsune/istella), box 2 `ariel-ydf-wide-tall-2` (the rest).
  Boxes were oversubscribed (up to 188 threads on 96 cores), so `train_s` is not clean timing. From 2026-11-30 14:30Z the maps
  trainers were pinned to dedicated physical cores (affinity only, thread count unchanged).
- **Superseded:** an earlier pass (binary ccd48156c4c4, c8i.96xlarge, mean-impute categorical folds) was rerun in full here
  so every row comes from one build. Its weather and cooking metrics matched these to every printed digit. Kept off-repo:
  `ariel_notes/results/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/box/`.
- **Not run:** `params.py check-prep` (the folds sit on the stopped box 1).
- **Mirror (logs, no models):** `ariel_notes/results/2026-11-23_wide_tall_candidates_spo_vs_aa_hao/box_4fc82eab/`.
