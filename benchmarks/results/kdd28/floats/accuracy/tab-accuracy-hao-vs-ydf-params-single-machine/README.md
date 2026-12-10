# tab:accuracy-hao-vs-ydf-params-single-machine

Results behind the KDD28 floats below (section `sec:accuracy-hao-vs-ydf-params`, "Accuracy with Hao's Settings over 5 Seeds"). Index and rules:
`benchmarks/results/kdd28/README.md`.

- **Labels:** `tab:accuracy-hao-vs-ydf-params-single-machine`, `tab:accuracy-hao-vs-ydf-params-distributed`, `tab:accuracy-spo-vs-aa-single-machine` (split out 2026-12-05, same generator `make_hao_vs_ydf_compare_tables.py`). Overleaf fb73e6c (2026-11-20). Metric: test ROC AUC
- **Status:** current (appendix). Two row blocks since 2026-11-20: SPAA paper eval (33 datasets) and wide dataset eval (8 datasets: epsilon, santander_transaction, hcdr_main, dota2, vehicle_sensIT, guillermo, philippine, christine). The 33 SPAA rows are byte-identical to the one-block bodies. Mean rows: 33 SPAA sets, 8 wide sets, all 41. Mean time per block only. The separate wide table (tab:accuracy-hao-vs-ydf-params-over-100-columns) was dropped from the paper 2026-11-20, results in git history before that date. tab:accuracy-hao-vs-ydf-params, fig:accuracy-hao-vs-ydf-params and fig:column-replication-hao-vs-ydf-params (Hao-only 5-seed table and figures) were dropped 2026-11-20 (Overleaf a157f51), generator calls in git history before that date. Their `colrep_distacc` cells stay in the run dir, read by no float
- **SPO vs AA split out (user 2026-12-05):** `tab:accuracy-spo-vs-aa-single-machine` (body
  `table_accuracy_spo_vs_aa_single_machine_body.tex`) holds Hao SPO vs YDF AA with the Hao check marks for every dataset,
  incl. the AutoML, trunk, BeyondArena, wide-and-tall and tall blocks, as two halves of one tabular on one page
  (`--spo_aa_pages 1 --spo_aa_arraystretch 0.85`). It is now the paper dataset list. The Hao vs YDF bodies lost the check
  columns and those Hao-only blocks, the wide_tall body was removed. The YDF check-mark column is no longer printed
  (still in `derived/spo_clearly_beats_aa_per_dataset.csv`). The distributed body is unchanged. Overleaf f19551f
- **Paper dataset list (user 2026-12-01, Overleaf 1a7dcad):** tab:all-datasets was dropped. This float and its continuations
  (CC18/AutoML/trunks, multiclass/regression/BeyondArena, wide and tall) list every dataset used plus a subset of those
  screened. TabReD rows (ecom-offers, homecredit-default, homesite-insurance, cooking-time, delivery-eta, maps-routing,
  weather: 40k rows, sberbank-housing 23,674) are the files of the HF mirror `danil-e/harbor-datasets-tabred`, a 40k-row
  chronological prefix cut by the mirror, not by us. The dropped float's "truncated to fit into memory" was wrong. Full
  versions: cooking/delivery/maps/weather `*_full` in the wide-and-tall block. Full ecom-offers, homecredit-default and
  homesite-insurance are not run (no hosted full table, TabReD builds them from Kaggle competition data. User 2026-12-01:
  no rebuild, too much work)
- **Synthetic trunk block (2026-11-29, Overleaf 3023b40):** CC18 body, after the AutoML block. 3 trunks of
  `runs/2026-11-23_trunk_shape_and_generator_screen_spo_vs_aa_hao` (user pick, all pass rule F there): Trunk-Linear (16k, 256),
  Trunk-Mixture (16k, 256), Trunk-Linear (100k, 1024), display names = `TRUNKS` in the generator (IDs unchanged). Hao SPO
  (`kdd28_hao.distacc_single_spo`) vs AA (`kdd28_ydf.distacc_single_aa`), seeds 1-5, eval suite `kdd28_trunk_generator_screen`
  (subset). Mean time row: oversubscribed shared box (up to ~640 slots on 384 vCPUs), ballpark only
- **BeyondArena blocks (2026-11-30, Overleaf 61e3cc8):** mc_reg body, after the regression block (the CC18 body fills its
  page: +25pt overflow when tried there). covertype, kick (test AUC), rossmann_store_sales (test RMSE, label std from
  the run's `derived/what_changed.csv`) and mercedes_benz_greener_manufacturing (test RMSE, re-added 2026-12-01 by the user),
  the sets of `runs/2026-11-30_beyondarena_candidates_spo_vs_aa_hao` that pass rule F. Hao SPO vs AA only, seeds 1-5, one BeyondArena holdout fold,
  eval suite `kdd28_beyondarena_candidates` (subset). Caption and footnote are hand-owned and not updated
- **Wide-and-tall blocks (2026-12-01, Overleaf 8eac7e1):** own continuation float (body
  `table_accuracy_hao_vs_ydf_params_single_machine_wide_tall_body.tex`, caption "(continued): wide and tall datasets", added
  with the float since the mc_reg page overflowed). All 24 sets of `runs/2026-11-23_wide_tall_candidates_spo_vs_aa_hao` (user,
  first only the 3 rule-F picks), check marks = rule F there (prostate, top_tagging, loan_default). Hao SPO vs AA only, seeds
  1-5, eval suite `kdd28_wide_tall_candidates` (subset, main tier). Label std from the run's `derived/what_changed.csv`. Mean
  time rows: oversubscribed boxes
- **Tall block (2026-12-02, Overleaf 085ab17):** third block of the wide-and-tall continuation. HIGGS, SUSY, YouTube-8M of
  `runs/2026-12-01_higgs_susy_youtube8m_spo_vs_aa_hao` (user), test AUC, one shipped holdout fold, Hao SPO vs AA only, seeds
  1-5, eval suite `kdd28_higgs_susy_youtube8m`. No check marks: no set passes rule F (every gap under the 0.005 floor). Display
  names = `HS_SHORT`. The continuation footnote ("at least 100 columns and 100k rows") is user text and does not cover HIGGS
  (28 columns) or SUSY (18). Mean time row: 10 jobs at 4 threads on a shared c8i.metal-96xl, ballpark only
- **Cell colors (user decision 2026-12-01, Overleaf 17d9ca8):** every SPO-GBT and AA+SPO-GBT cell (YDF and Hao) is colored
  by its delta to the same table's AA-GBT column (AUC gain in 1e-3, RMSE reduction in %, blue = beats AA), so the colors
  follow the check marks. Distributed table: against AA-GBT dist. W = 4 (its only AA column). Before: Hao cells colored
  against the YDF cell of the same arm. The three color sentences of the footnotes were reworded to match (user OK via "do 3")
- **`*` notes (2026-12-01, user wording):** AutoML and BeyondArena block headings carry `$^{*}$`. Footnote sentences added on
  user request: CC18 float "The AutoML Benchmark screen contains 17 datasets", mc_reg float "The BeyondArena screen contains 16
  datasets", each followed by "Only the ones where SPO significantly outperforms AA are listed for brevity."
- **Runs:** `runs/2026-11-06_hao_seeds/` (kdd28_hao seeds 1-5, with the adopted seed-1 rows), `runs/2026-11-03_distacc/` and
  `runs/2026-11-04_distacc_aaspo/` (kdd28_ydf seed 1) and `runs/2026-11-20_ydf_seeds/` (kdd28_ydf seeds 2-5), comparison tables.
  Wide block: `runs/2026-11-06_hao_seeds/wide_eval/` (kdd28_hao seeds 1-5) and `runs/2026-11-04_wide_eval/` (kdd28_ydf seed 1). Run facts: their READMEs
- **Profile:** `kdd28_hao` arms `distacc_single_spo`, `distacc_single_aa`, `distacc_spo`, `distacc_aa` (W = 4 only), `distacc_single_aa_spo`,
  `colrep_distacc_spo`. P = min(F, 1000) projections per node, density 1.5, split across workers. Seeds 1-5
- **Settings:** effective values from the profile (`params.py show kdd28_hao.<arm>`), checked against the CSV stamp columns by
  the generators. Threads 4 single, 2 per worker. No early stopping, no validation split, 300 trees, depth 6
- **Seed 1 reuse:** single SPO = the kdd28_ydf exact300 cells (same argv, bit-identical on 15/15 smoke folds), single AA and
  dist AA (W = 4) = the kdd28_ydf distacc cells. Profile `kdd28_hao._reuses` lets the generators accept their kdd28_ydf
  stamps, values are still checked. `source` column names each row's origin (`runs/` paths since 2026-11-20)
- **Seed averaging:** each (dataset, fold, arm) averaged over seeds 1-5 (all 5 required), then mean over folds
- **± (since 2026-11-21, user decision):** sample std (ddof=1) over seeds of the fold-averaged score (single-holdout
  sets such as epsilon, homecredit-default: of the holdout score). No ± with 1 seed (wide kdd28_ydf cells) or identical seeds
  (distributed AA-GBT). Before: std over folds of the seed-averaged score. Means unchanged (checked by diff 2026-11-21)
- **Eval suite:** `kdd28_tabarena33` (seeds 1-5 since 2026-11-06) for the SPAA block, `kdd28_wide_datasets` for the wide block.
  The generator declares each suite while its block's inputs load (strict: exit 2 on dataset, fold, hash or metric gaps)
- **Machine:** EC2 c8i.metal-96xl (Xeon 6975P-C), SMT and turbo on, in-process MULTI_THREAD workers, up to ~350 concurrent
  slots (not clean timing). Reused seed-1 AA rows: m7i.metal-24xl (2026-11-03), exact300 rows: c8i
- **Date:** 2026-11-06 23:53Z to 2026-11-07 07:11Z (reused rows 2026-11-03/04)
- **Code:** driver `run_kdd28_ydf_ec2.py` (--profile/--seed/--single_axes/--exclude), binaries 0416519f-dirty (`bin_sha`
  802b16fdf3b2, C++ equal to 57d9fd14), stamped `git=57d9fd14-dirty`. Launch scripts and code.diff:
  `ariel_notes/results/2026-11-06_hao_seeds/`
- **Generator:** `bash benchmarks/results/kdd28/floats/accuracy/tab-accuracy-hao-vs-ydf-params-single-machine/regen_hao_vs_ydf_params.sh` (repo root): `runs/2026-11-06_hao_seeds/assemble_hao_vs_ydf_params.py`
  rebuilds the run's CSVs from the mirror (reproduces them byte-identically), then `make_hao_vs_ydf_compare_tables.py`
- **AutoML block of the CC18 body (2026-11-23, user request):** madeline, jasmine, fabert, robert (the wide real-dataset
  screen's `selected_a`), Hao SPO-GBT and AA-GBT only, seeds 1-5, other cells `--`, YDF check column `--`. Inputs
  `runs/2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao/` (`--automl_eval_suite`, default `kdd28_wide_real_candidates`,
  checked as a subset). The float's CC18-only caption and footnote are hand-owned and not updated
- **Comparison tables (2026-11-20):** `make_hao_vs_ydf_compare_tables.py` (last line of the regen script) sets kdd28_ydf seeds 1-5
  against kdd28_hao seeds 1-5 per arm, single machine and distributed, each (dataset, fold, arm) averaged over its 5 seeds first.
  YDF inputs: seed 1 `runs/2026-11-03_distacc/results.csv` and `runs/2026-11-04_distacc_aaspo/distacc_aaspo.csv`, seeds 2-5
  `runs/2026-11-20_ydf_seeds/seed<s>/{distacc,distacc_aaspo}/results.csv` (YDF seeds since 2026-11-20). YDF times mix seed 1
  (m7i.metal-24xl, SMT off) with seeds 2-5 (c8i). Check 2026-11-20: single:AA and 4:AA seeds 2-5 equal the Hao rows in 1,224/1,224 cells
- **Wide block (2026-11-20):** kdd28_ydf seed 1 (`--wide_ydf_seeds 1`, seeds 2-5 never ran on the wide sets) against the
  kdd28_hao mean over seeds 1-5. The italic block heading says "YDF: seed 1" because the column heads say "YDF 5 seeds". The
  generator exits non-zero when a wide cell lacks exactly those seeds, a fold or a dataset (checked 2026-11-20 by deleting one
  seed, one dataset, one fold). Single SPO, YDF / Hao: epsilon .9510 / .9464, santander_transaction .8823 / .8842, hcdr_main
  .7558 / .7576, dota2 .6283 / .6315, vehicle_sensIT .9289 / .9287, guillermo .8998 / .8979, philippine .8702 / .8645,
  christine .8196 / .8188. Shapes: `derived/wide_shapes.csv` (`--wide_dataset_shapes`), written by `make_wide_shapes.py`
- **CC18, multiclass and regression blocks (user request 2026-11-20):** two continuation floats of the single-machine table
  (`\ContinuedFloat`, bodies `table_accuracy_hao_vs_ydf_params_single_machine_{cc18,mc_reg}_body.tex`). CC18: 34 binary tasks,
  10 OpenML folds, `runs/2026-11-20_cc18_seeds/`. Multiclass: 8 TabArena tasks as majority class vs. rest, test AUC. Regression:
  13 TabArena + 5 TabReD tasks, harness `--task regression`, test RMSE (lower is better), Hao cells colored by % RMSE change,
  mean row = mean over datasets of RMSE / label std (`derived/extra_label_std.csv`, full-dataset std). Both from
  `runs/2026-11-20_regression_multiclass_tabarena_tabred/`. All three: both profiles seeds 1-5. Data prep `benchmarks/data/prep_extra_tabular_folds.py`,
  checked by an independent Fable-xhigh verifier on 2026-11-20 (all 220 fold files re-derived from the raw sources). Shapes and
  cat= counts: `derived/{cc18,extra}_{shapes,categoricals}.csv` (CC18 cat = OpenML nominal/string features)
- **AA-GBT column (user directive 2026-11-20):** Hao's settings do not touch AA, so every block shows only the YDF-parameter AA
  column, in both Hao-vs-YDF tables. Hao AA cells were identical where they ran (CC18 1,700/1,700)
- **Page fit (2026-11-20):** with the wide block the single-machine float ran past its page (its \twocolumn block was capped at
  \textheight, about 80pt of overflow, Overleaf ba69123). `--single_arraystretch 0.75` shrinks only the row spacing, not the
  font: block height 608.5pt of 626pt, rendered page 15 ends inside the text area. The distributed body fits at 1.0 (607.7pt)
- **Inputs:** `inputs.txt`
- **Raw cells:** box `~/results/2026-11-06_hao_seeds/{spaa,wide,wide_eps}/seed<s>/` on ariel-ydf-1 (i-0f90f7764082bf21a, stopped),
  mirrored to the gitignored `ariel_notes/results/2026-11-06_hao_seeds/box/` (CSVs, logs, `models_*.tar.zst`)
- **SPO clearly beats AA column (2026-11-21, user request):** check marks per profile (YDF, Hao) from
  `select_spo_clearly_beats_aa.py` (Fable-high analysis 2026-11-20, copy of the gitignored
  `ariel_notes/results/2026-11-20_where_spo_beats_aa_cc18_openML_Wide_regression_tighter_tolerance/`, outputs byte-identical).
  Rule: 5-seed mean effect above the floor (AUC edge > 0.005, or RMSE reduction (AA-SPO)/AA > 1 %), one-sided paired t
  over seed-averaged fold differences survives Benjamini-Hochberg q = 0.05 over all testable rows, effect positive in every
  seed. Writes `derived/spo_clearly_beats_aa_{per_dataset.csv,report.txt}`. The distributed body shows the same
  single-machine marks. `Mean (all 41)` rows dropped from both main bodies (user 2026-11-21)
- **2026-12-01 (user request, Overleaf 515d70a):** `$^{*}$` after a dataset name marks the 8 sets in both the TabArena and the CC18
  suite (Bioresponse, bank-marketing, blood-transfusion-service-center, churn, credit-g, diabetes, jm1, qsar-biodeg), set `BOTH` in
  `make_hao_vs_ydf_compare_tables.py`, legend in the single-machine, CC18 and distributed footnotes. Run with `--single_arraystretch 0.75`.

- **2026-12-05 categorical NaN fix:** the rows of Diabetes130US, HR_Analytics, hcdr_main and the CC18 sets adult, credit-approval, cylinder-bands, dresses-sales in the input CSVs were trained on folds with categorical NaN as the mean code. They were overwritten in place by their reruns (`runs/2026-12-05_categorical_nan_mode_fix_reruns/catfix_rows.py`, also called by the Hao assembler). The replaced rows and each file's original sha256: `outdated/2026-12-05_categorical_nan_mean_code_rows/`.
