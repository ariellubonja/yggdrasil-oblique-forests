# runs/2026-11-30_beyondarena_candidates_spo_vs_aa_hao

Measurement, stored once. Screening study (user request 2026-11-30): which BeyondArena datasets we do not hold show single
SPO-GBT > AA-GBT. Follows the template of `runs/2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao` (rule F) and the
fold/queue code of `runs/2026-11-23_wide_tall_candidates_spo_vs_aa_hao`. Index and rules: `benchmarks/results/kdd28/README.md`.

- **Candidates:** BeyondArena (arXiv 2606.30410, Table B.2) lists 142 sets. About 66 are already in our suites (name match
  plus manual pass, `ariel_notes/results/2026-11-30_beyondarena_vs_our_suites_coverage/beyondarena_coverage.csv`), 37 of the
  rest have < 1k rows. The 16 here are the remaining sets with >= 1.6k rows.
- **Data:** `benchmarks/data/prep_beyondarena_candidate_folds.py` (manifest `kdd28_beyondarena_candidates_manifest.json`,
  fold sha256 in `.sha256`). Parquet from huggingface.co/datasets/TabArena/BeyondArena at revision 2ecfe882, pinned by the HF
  LFS sha256. Runs the `prep_wide_tall_candidate_folds.py` wrapper unchanged (encoding, labels, NaN and categorical-NaN rules).
  IID sets: 5 stratified CV folds seed 0 (KFold for regression). Temporal and grouped sets: BeyondArena split repeat 0 fold 0
  as one holdout fold (train rows first). Every BeyondArena feature is kept, time and group columns included.
- **Audit (BeyondArena metadata, 2026-11-30):**

| dataset | task | rows | F | split used | notes |
|---|---|---|---|---|---|
| covertype | multiclass (3) → majority-vs-rest | 512,625 | 14 | grouped (Wilderness_Area), 1 holdout fold | 3-class/3-area leakage-free version |
| rossmann_store_sales | regression | 843,278 | 15 | temporal, last 48 days, 1-day gap | 1,114 gap rows unused |
| otto_group_product_classification_challenge | multiclass (9) → majority-vs-rest | 61,878 | 93 | cv5 | clean counts |
| home_credit_default_risk | binary | 307,507 | 504 | cv5 | Kaggle kernel feature merge |
| lending_club | binary | 1,064,751 | 96 | temporal, 1 holdout | 5 text cols → ordinal codes |
| mercari_price_suggestion | regression (log1p price) | 1,250,000 | 6 | cv5 | 4 of 6 features are text → ordinal codes |
| consumer_complaints | multiclass → majority-vs-rest | 1,226,140 | 12 | temporal, 1 holdout | narrative text → ordinal codes |
| electric_motor_temperature_prediction | regression | 1,296,316 | 110 | grouped (profile_id), 1 holdout | EWMA features |
| kick | binary | 72,713 | 32 | temporal, 1 holdout | 148,892 NaN cells |
| hotel_booking_demand | binary | 69,762 | 31 | temporal, 1 holdout | |
| kickstarter | binary | 144,892 | 15 | temporal, 1 holdout | 5 text cols → ordinal codes |
| early_learning_predictors | regression | 18,874 | 744 | grouped (id_facility), 1 holdout | 511 categorical |
| labour_inspection_compliance | binary | 63,634 | 376 | cv5 | 4 text cols → ordinal codes |
| mercedes_benz_greener_manufacturing | regression | 1,644 | 371 | temporal, 1 holdout | 37 constant, 84 duplicate columns |
| anes_voting_2026 | binary | 48,587 | 318 | temporal, 1 holdout | |
| santander_customer_satisfaction | binary | 71,080 | 307 | cv5 | anonymized |

- **String columns:** ordinal codes over sorted distinct values (`encode_features_keep_nan`, as every suite). Free-text
  columns therefore carry almost one code per row. Not native CATEGORICAL.
- **Files:** `cells/<profile>/seed<s>/<dataset>/{distacc_stamped,reg}/results.csv` as the driver wrote them, 160 jobs, all rc = 0.
  `derived/` = output of `select_beyondarena_candidates.py` (rule F of
  `floats/accuracy/tab-accuracy-hao-vs-ydf-params-single-machine/select_spo_clearly_beats_aa.py`, copied from the 2026-11-22
  wide-real script: BH over the 16 new rows (a) and pooled with the 101 existing kdd28_hao rows (b)).
- **Profile:** SPO `kdd28_hao.distacc_single_spo`, AA `kdd28_ydf.distacc_single_aa`. Seeds 1-5 on every set
- **Settings:** trees=300, max_depth=6, split=EXACT, validation_set_ratio=0, early_stopping=NONE, threads 4. SPO: exponent 1,
  max 1000, density 1.5, BINARY. Regression sets with `--tables reg` (test RMSE), the rest test AUC
- **Eval suite:** `kdd28_beyondarena_candidates` (new 2026-11-30, appendix tier). Fold sha256 recorded by this run's build
  (`benchmarks/data/kdd28_beyondarena_candidates_manifest.sha256`). Output gate: 0 problems
- **Machine:** EC2 ariel-ydf-7 (c8i.metal-96xl, i-04668dc60810fb749, SMT + turbo on, idle before the run, stopped after)
- **Date:** 2026-11-30 15:06Z to 15:55Z
- **Code:** fresh clone of origin/main d26b55d9 + the uncommitted files above (manifest, prep script, eval_suites.json entry,
  this dir). `train_oblique_forest` built on the box (sha256 2cd6aad5a290), toolchain from `setup_fresh_box.sh`
  (SKIP_DATASETS=1 SKIP_SMT=1). Fold venv pinned to numpy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0, pyarrow 25.0.1
- **Checks:** pipeline check before new data: philippine (kdd28_wide_datasets folds on the box, sha256 equal to the manifest)
  single SPO and AA seed 1, 5 folds: 10/10 cells equal the recorded AUC to every printed digit. The template's madeline
  rebuild was not possible: data.openml.org served a certificate for another host on 2026-11-30 (curl exit 60)
- **Result (rule F, (a) and (b) agree):** selected covertype (+0.040 AUC), rossmann_store_sales (−3.4 % RMSE),
  mercedes_benz_greener_manufacturing (−2.8 % RMSE), kick (+0.014 AUC). Full table: `derived/candidates_report.txt`
- **Notes:** AA wins on 4 of the 5 sets with free-text columns (consumer_complaints, labour_inspection_compliance,
  lending_club, mercari_price_suggestion; kickstarter is the exception, +0.0025 AUC for SPO) and on
  electric_motor_temperature_prediction (−2.2 % RMSE, 1/5 seeds). Link to the ordinal text codes is a hypothesis, untested
  (test: the `cathandling` native arm on these 4). 11 of 16 sets use one shipped holdout fold, so their noise term is seeds only. Pooling flips QSAR-TID-11[regression]
  to pass, as in the 2026-11-22 run
- **Raw cells:** gitignored `ariel_notes/results/2026-11-30_beyondarena_candidates_spo_vs_aa_hao/box/` (CSVs, logs, fold
  meta.json, `models_and_cells.tar.zst` sha256 fb95357585b0e44d). Box copy: `~/results/2026-11-30_beyondarena_candidates_spo_vs_aa_hao/`
  on ariel-ydf-7 (fold files under `data/build/`)
