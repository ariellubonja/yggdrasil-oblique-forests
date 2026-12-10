# tab:naive-dist-spo-accuracy-diminishes

Results behind the KDD28 floats below. Rebuild the bodies with the commands. Index and rules: `benchmarks/results/kdd28/README.md`.

- **Labels:** `tab:naive-dist-spo-accuracy-diminishes`, `tab:naive-dist-spo-accuracy-diminishes-trunk` (2026-12-04), `fig:accuracy-where-spo-outperforms-aa-trunk`, `fig:column-replication-w16-r0-to-50pct`, `fig:column-replication-w16-r0-to-50pct-regression`, `fig:column-replication-w16-r0-to-50pct-trajectories`, `fig:column-replication-w16-pair-coverage`, `fig:col-correlation-vs-colrep` (make_col_correlation_vs_colrep_fig.py, reads this derived/), `fig:accuracy-where-spo-outperforms-aa`, `fig:accuracy-where-spo-outperforms-aa-regression` (2026-11-21), `fig:column-replication-where-spo-outperforms-aa`, `fig:column-replication-where-spo-outperforms-aa-regression` (2026-11-21) (section
  `sec:accuracy-where-spo-outperforms-aa`, "Accuracy on Datasets Where SPO Outperforms AA"). Added 2026-11-06 (Overleaf 8c3e81d). Metric: test ROC AUC
- **Status:** current (main body). Since 2026-12-01 the r = 0 subsection (table, trunk continuation, mean figures) sits in the Introduction, before "Current YDF Distributed GBT" (user: the paper's motivation).
- **2026-12-05 (user request "fill the table holes"):** the 7 BeyondArena / wide-and-tall rows now have every cell: SPO W = 4, 8, 32
  (+ covertype, rossmann SPO W = 1 and AA W = 4) from `runs/2026-12-04_spo_w4_w8_w32_and_w1_aa_fill_beyondarena_wide_tall_7sets_seeds1to5_hao`.
  They join the table's mean rows and the 2 mean figures (25 classification, 9 regression datasets), not the means CSVs (pinned colrep
  lists, unchanged). Footnote "Empty cells were not run." removed (no empty cell left). Overleaf 8950671.
- **2026-12-04 (user requests): trunks merged, then split again.** Final state: per-block mean rows are gone. Table 1 holds the
  natural sets with two means (21 classification, 6 regression, rows with every cell only) and the trunk continuation its own mean.
  The AutoML rows got SPO W = 1 and AA W = 4 (shown at every W) from `runs/2026-12-03_colrep_w16_baselines_spo_w1_aa_w4_9sets_seeds1to5_hao/wr_cls`
  and joined the classification mean figure (17 -> 21 sets). New blocks (not in means or figures): covertype, kick (BeyondArena),
  prostate, top_tagging (wide-and-tall), mercedes, rossmann (BeyondArena regression), loan_default (wide-and-tall regression).
  Single cells from their screens, SPO W = 16 = r = 0 of `runs/2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao`,
  SPO W = 1 / AA W = 4 from the 2026-12-03 run (F >= 16 sets). Other cells empty (not run). Values match the 2026-12-03 README.
  The three mean figures sit side by side under the trunk continuation. Overleaf d4e8978.
- **2026-12-01 (user request, Overleaf 515d70a): CC18 duplicates dropped.** credit-g, jm1 and qsar-biodeg are both SPAA and CC18
  pass_rec rows (same data, other folds, checked: same rows up to category codes, jm1 5 rows, qsar 1 extra CC18 row). Only the
  SPAA rows stay, in the table (CC18 block 11 -> 8), the mean figures (20 -> 17 cls), every column-replication figure (24 -> 21
  cls at W = 4..32, 20 -> 17 at W = 16) and the trajectories (23 panels). Rule in code: `make_where_spo_beats_aa_hao_table.py`,
  `select_where_spo_beats_aa_hao.py`, `select_colrep_w16_r0_to_25pct_hao.py`. fig:col-correlation-vs-colrep already counted them once
  (body unchanged). Regression bodies unchanged.
- **fig:column-replication-w16-r0-to-50pct{,-regression,-trajectories}** (2026-12-01, Overleaf a775dda, `sec:column-replication-w16-r0-to-50pct`,
  before the W = 4..32 subsection, renamed from `-r0-to-25pct` when extended): random replication at W = 16, r = 0, 0.01..0.04,
  0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3..0.5, seeds 1-5. 20 classification sets (the 24 minus madeline, jasmine, fabert,
  robert, never run at the fine grid, user decision) and the 6 regression sets. Inputs: `python3 $E/select_colrep_w16_r0_to_25pct_hao.py
  --rmax 0.5` writes `derived/hao_{cls,reg}_w16_r0_to_50pct/`: `runs/2026-11-30_colrep_w16_r0_to_25pct_where_spo_beats_aa_seeds1to5_hao/random/`
  (profile `colrep_w16_r0_to_25pct`) plus the 2026-11-21 W = 16 cells (r = 0.05..0.25 seeds 2-5 as reused by that run, r = 0.3..0.5
  every seed), duplicate-replica cells filled from their source (recorded ones checked equal). r = 0, single and AA means = the W = 16 rows
  of `derived/hao_{cls,reg}/`. r <= 0.25 means match the run's `summary.csv` (max 5e-7). Panels: `make_column_replication_fig.py --merged`
  (one panel, dots under mean + band, labels "single machine SPO" / "AA") with `--profile kdd28_hao --eval_suite none --r0_arm distacc_spo
  --dist_arm colrep_w16_r0_to_25pct,colrep_w4_to_w32_r0_to_100pct,distacc_spo --single_arms distacc_single_spo,cc18_spo --workers 16
  --xmax 0.5` and `--csv/--r0_csv/--single_csv/--aa_means` from the derived dir: classification `--metric test_auc --clip 3
  --top_ylim=-3,1 --suffix _w16_r0_to_50pct --dataset_list where_spo_beats_aa_cls@1` (3 climate-model dots at -4.19 hidden, footnote says so), regression `--metric test_rmse
  --relative --clip 6 --top_ylim=-1,6 --spo_label_below --suffix _w16_r0_to_50pct_regression --dataset_list where_spo_beats_aa_reg@1`. Trajectories (26 panels, test AUC or
  RMSE per dataset, +-1 SE over seed means, y ticks = single AA and single SPO, sorted by columns descending, titles "(rows, cols, cat=n)"
  from the accuracy table's shape CSVs, Overleaf 6fd6376): `make_column_replication_trajectories_fig.py --dataset_list cls=where_spo_beats_aa_cls@1,reg=where_spo_beats_aa_reg@1`.
  **Dataset lists (2026-12-01):** these floats pin `where_spo_beats_aa_cls@1` (17 sets, without madeline/jasmine/fabert/robert) and
  `where_spo_beats_aa_reg@1` of `params/dataset_lists.json`. The generators exit 2 on a missing or extra dataset or fold. `@2` (21 sets)
  adds the 4 wide real sets and stops until their W = 16 cells exist. Show: `python3 params/dataset_lists.py show`.
  **Informed placement lines (2026-12-01, user request):** `prior_model_gain` and `column_correlation` (profiles
  `colrep_{prior_model_gain,column_correlation}_w16_r0_to_25pct`) of the same run, r = 0.01..0.25, lines end at 0.25. The select
  command also writes `derived/hao_{cls,reg}_w16_r0_to_50pct/placement.csv` from `placement/<group>/seed<s>/run/` (skipped duplicate
  cells filled from `same_as_replication`, 0 = the r = 0 cell, `prior_r0/` checked equal to those r = 0 cells), same datasets, means
  match `summary.csv` (max 5e-7). Mean panels: the commands above plus `--extra_csv <derived dir>/placement.csv --extra_arms
  colrep_prior_model_gain_w16_r0_to_25pct,colrep_column_correlation_w16_r0_to_25pct` and `--legend_pos south` (classification) or
  `--legend_pos "north east"` (regression): mean lines only, no dots or band. Trajectories: `--extra` (per-dataset mean step lines, panel
  y ranges widened to hold them, legend in the spare slot). Legend: "random", "column correlation", "prior-model gain".
- **2026-12-02 (user request "add the random replication results", Overleaf b63bbed): 25 + 9 sets.** The three W = 16 floats
  above now pin `where_spo_beats_aa_cls@4` (adds madeline, jasmine, fabert, robert, covertype, kick, top_tagging, prostate) and
  `where_spo_beats_aa_reg@2` (adds rossmann_store_sales, mercedes_benz_greener_manufacturing, loan_default). The select script reads
  `runs/2026-12-01_colrep_w16_r0_to_25pct_random_and_placement_madeline_jasmine_fabert_robert_seeds1to5_hao` (+ the 2026-11-22 W = 16
  cells: 0.05 steps of seeds 2-5, r = 0.3..0.5) and `runs/2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao`
  (`<group>` and `<group>_r30_to_50`). New picks: r = 0 = their colrep r = 0 cell (cls, stamped `colrep_w16_r0_to_25pct`, arm set
  to 16:SPO) or reg_dist 16:SPO, single SPO / AA from the BeyondArena and wide-and-tall screens. Every placement prior r = 0 run
  equals the chart's r = 0 cell, so the colrep r = 0 cells reproduce distacc_spo W = 16. Placement lines: 23 cls sets (pin
  `where_spo_beats_aa_cls_placement@1`, no top_tagging / prostate, not run) and all 9 reg sets. Random mean over those 23 sets:
  -1.26 / -0.11 pts at r = 0 / 0.25 (all 25: -1.22 / -0.11). Generator changes: `--r0_arm` takes several arms (each row checked
  against its stamp), `--extra_dataset_list` (mean and trajectories), trajectories read shapes from the screens' `what_changed.csv`.
  Commands as above plus `--r0_arm distacc_spo,colrep_w16_r0_to_25pct`, `--dist_arm` + `colrep_w16_r0_to_50pct`, the new pins,
  classification `--extra_dataset_list where_spo_beats_aa_cls_placement@1`, trajectories `--extra_dataset_list
  cls=where_spo_beats_aa_cls_placement@1`. **loan_default divergence:** 11 of its 950 cells at r > 0 (4 random, 7 placement) end
  with test RMSE 7.8-136 (single 4.0). The training loss itself rises (e.g. 3.70 at tree 129 -> 20.07 at tree 257), never at r = 0.
  Kept in, footnoted. Cause not known (open). Pair coverage figure not regenerated (still 20 sets).
- **2026-12-03 (user request "drop datasets that have <16 features" from the W = 16 work, Overleaf ee42630): F >= 16 only.** The select
  script drops sets with F < 16 (F = owned columns summed over workers of each W = 16 cell's `held_cols`, written to
  `derived/w16_columns_{cls,reg}.csv`): phoneme (5) and covertype (14), and Fiat (7), concrete (8), Food (9), physiochemical (9),
  wine (12), rossmann (15). Kept rows are value-identical to the previous derived files. The three W = 16 floats pin
  `where_spo_beats_aa_cls_w16@1` (23), `where_spo_beats_aa_reg_w16@1` (3: superconductivity, mercedes, loan_default) and
  `where_spo_beats_aa_cls_placement_w16@1` (21), built by `dataset_lists.py build` from @4 / @2 / placement@1. Commands as above
  with these pins (the old pins on the old derived files rebuild the previous bodies byte-identically). Random mean: -1.10 / -0.07 pts
  at r = 0 / 0.25 (was -1.22 / -0.11). Regression: 3 sets, loan_default's divergent cells dominate the mean lines. Pair coverage drops
  phoneme (19 sets, 299 cells, R2 0.57 / 0.73, was 0.51 / 0.77), and its fine-grid input is limited to its own sets (the generator
  had stopped on the 2026-12-02 kick rows). The driver (`run_kdd28_ydf_ec2.py`) drops every column-replication cell with F < W and prints a NOTE.
  Captions (user request, Overleaf e5fe27d): dataset counts only, dropped-set mentions removed. Regression panel since Overleaf 2fed94f:
  `--top_ylim=-1,9` (was -1,6) so the legend clears the AA label (+4.81 now), `--clip 6` unchanged.
- **top_tagging placement lines (2026-12-07, user: "Yes, update floats"):** prior_model_gain and column_correlation for top_tagging,
  seeds 1-5, from `runs/2026-12-05_colrep_w16_placement_prior_model_gain_and_column_correlation_prostate_top_tagging_seed1_hao` (seed 1)
  and `runs/2026-12-06_colrep_w16_placement_prior_model_gain_and_column_correlation_top_tagging_seeds2to5_pinned_hao` (seeds 2-5).
  Pins `where_spo_beats_aa_cls_placement@2` / `_w16@2` (22 sets). prostate had no placement lines until the next bullet.
  placement.csv: +110 rows, the other 14,080 value-identical. Changed outputs: the cls mean placement .dat files and the top_tagging
  trajectory panel (cls03). Overleaf dda4c20 (e3412bc undid an accidental push of an unrelated untracked file).
- **prostate placement lines, seed 1 only (2026-12-07, user: "lets add it to the paper, i know it is only 1 seed vs 5"):** prostate's
  prior_model_gain and column_correlation cells come from seed 1 of `runs/2026-12-05_..._prostate_top_tagging_seed1_hao`. Its lines average
  that one seed. r = 0 stays the 5-seed mean, and the seed-1 r = 0 mean differs from it by 0.008 AUC pts. Pins `where_spo_beats_aa_cls_placement@3` /
  `_w16@3` (23 sets, equal to `where_spo_beats_aa_cls_w16@1`). The figure scripts take `--extra_seed_subset prostate=1`, which relaxes
  the equal-seed check for prostate alone and requires seed 1 in all of its cells. placement.csv: +110 rows, the other 14,190 identical.
  The cls mean at r = 0.25 moves from +0.14 to +0.11 pts for prior_model_gain and from -0.13 to -0.16 pts for column_correlation. The
  prostate trajectory panel (cls09) gains both lines. Overleaf 9eefc6e. No footnote change (user text).
- **r = 0..1 grid (2026-12-08, user: "lets ensure we have this r data for all", then "Yes, update floats"):** the cls, regression and
  trajectory floats read `derived/hao_{cls,reg}_w16_r0_to_100pct/` (`select_colrep_w16_r0_to_25pct_hao.py --rmax 1`): r = 0.01..0.25, 0.3,
  0.4, 0.5, 0.75, 1 for random and both placement arms (0.35 and 0.45 dropped). r = 0.75, 1 (random) and placement r = 0.3..1 come from
  `runs/2026-12-07_colrep_w16_gap_points_r30_40_50_75_100pct_random_and_placement_25sets_no_prostate_seeds1to5_hao`. Placement r = 1 not
  run (top_tagging seeds 2-5, prostate) takes the random r = 1 cell, measured equal in all 1392 r = 1 placement cells that ran.
  Rows at shared r are value-identical to the r0_to_50pct tables, r0 / single / means byte-identical. File names keep `_r0_to_50pct`
  (main.tex inputs them). Trunk and pair-coverage floats unchanged (byte-identical). loan_default: 12 of 1200 cells at r > 0 diverge
  (RMSE 10 to 270, single 4.0), incl. random r = 1 seed (RMSE 270, also the placement r = 1 value). Overleaf a7f2fc5.
- **W = 1 lines in the 6 W = 16 floats (2026-12-04, user requests "duplicates of the results but with W=1", then "add the W=1 lines
  beside the existing single-machine baseline figs and drop the new dedicated w=1 sections", Overleaf b2fc3cc + 914438c, legends c0f459f):** each of
  fig:column-replication-w16-r0-to-50pct{,-regression,-trajectories}, fig:column-replication-w16-pair-coverage,
  fig:column-replication-w16-trunk{,-trajectories} draws SPO W = 1 (green dash-dot) and distributed AA (red dash-dot, legend "AA W=1")
  next to the single-machine lines, with legend entries. The deltas stay against single-machine SPO. The dedicated W = 1 section
  (Overleaf 63e7739, `-w1` floats) is dropped. Its label `sec:column-replication-w16-w1-baselines` now sits on
  sec:column-replication-w16-r0-to-50pct, because the user's TODO list references it. AA is W-invariant (550 / 550 cls and 150 / 150
  reg keys identical at W = 1..32), so the AA W = 4 cells stand for W = 1 where only those exist. Inputs: `derived/w1_means.csv` and
  `derived/trunk_w1_means.csv` (`make_where_spo_beats_aa_hao_table.py`, the table's 1:SPO / 1:AA columns, existing outputs
  byte-identical), `select_colrep_w16_r0_to_25pct_hao.py --rmax 0.5` adds `runs/2026-12-03_colrep_w16_baselines_spo_w1_aa_w4_9sets_seeds1to5_hao`
  (the 9 sets the table lacks) into `derived/hao_{cls,reg}_w16_r0_to_50pct/w1_means.csv`, `select_trunk_colrep_w16.py` copies the
  trunk file. Bodies: `bash $E/make_w16_colrep_figures.sh` (generators: `--w1_lines`). `NO_W1=1` rebuilds the
  2026-12-03 bodies byte-identically. Legends name the single-machine lines too ("single-machine SPO", "single-machine AA",
  user 2026-12-04, Overleaf c0f459f), so the mean panels drop their "single machine SPO" / "AA" text labels and put the 7-entry
  legend in two columns under the x label (`--legend_pos` unused there). Y ranges unchanged. Mean deltas vs single SPO: cls SPO W = 1 -0.004 pts, AA W = 1 -1.72 (single AA -1.72). Trunks -0.002 / -2.43 (-2.42).
  Regression -0.33 % / +4.78 % (+4.81). Pair coverage levels: SPO W = 1 1.011, AA W = 1 0.002. Per dataset W = 1 vs single: SPO
  within +-0.7 AUC pts, AA within +-0.8, trunks within +-0.3.
- **fig:column-replication-w16-pair-coverage** (2026-12-01, Overleaf 7f8fa85, `sec:column-replication-w16-r0-to-50pct`, right after
  the trajectories): W = 16 classification cells at r <= 0.5 against r (left) and against pair coverage (right), y = (score - single AA)
  / (single SPO - single AA), black = one isotonic curve, titles give its R2 (0.51, 0.77, computed). 20 sets (`derived/hao_cls/`
  minus homecredit-default), 316 cells. Inputs: `derived/hao_cls/{colrep,r0,single,single_means}.csv` plus the r values of
  `derived/hao_cls_w16_r0_to_50pct/colrep.csv` the 0.05 grid lacks, each checked on profile `kdd28_hao` and, per row stamp, its eval
  suite. Self-check against the approved chart's `cells.csv` (ariel_notes, 2026-12-01 pair-coverage analysis). Body: `python3
  benchmarks/src/distributed_spo_gbt/paper/figures/make_column_replication_pair_coverage_fig.py` (`--datasets trajectories
  --print_only`: the 16 trajectory sets, R2 0.53 / 0.78).
- **fig:col-correlation-vs-colrep** (2026-11-23, Overleaf 8fa11ae, `sec:col-correlation-vs-colrep`): per-dataset column
  correlation (mean over columns of the max |Spearman| to another column, `col_correlation.py`, all rows, values and source
  files in `derived/col_correlation.csv`) vs. gain r = 0 -> 1 from `derived/hao_{cls,reg}/{colrep,r0}.csv` (Δ test AUC pts,
  RMSE drop %), 21 cls (CC18 copies of TabArena sets counted once) + 6 reg. Body: `python3
  benchmarks/src/distributed_spo_gbt/paper/figures/make_col_correlation_vs_colrep_fig.py` (also writes
  `derived/col_correlation_vs_colrep_gain.csv`). Epsilon, AutoML and regression scores were computed on EC2 (ariel-ydf-1/-4).
- **2026-12-01 (user request, Overleaf c221cda):** the table drops the AA+SPO-GBT single-machine column (generator `TCOLS`). The mean
  figures fig:accuracy-where-spo-outperforms-aa{,-regression} drop their AA+SPO line too (Overleaf 966c533). The same command adds a
  trunk continuation page: body `table_dist_accuracy_where_spo_outperforms_aa_trunk_body.tex` (34 trunks of eval suite
  `kdd28_trunk_colrep_selected`, single SPO + SPO W = 4-32 at r = 0 from `runs/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao`,
  single AA from the trunk screen, SPO W = 1 and distributed AA not run, cells empty) and figure
  `fig_dist_accuracy_mean_where_spo_outperforms_aa_trunk_body.tex` (fig:accuracy-where-spo-outperforms-aa-trunk). The continuation float
  reuses the table number with `\addtocounter{table}{-1}` (`\ContinuedFloat` refuses: figures sit in between). `--no_trunks` skips it.
  **Trunk swap (2026-12-01 later, user request, Overleaf 50dd4f8):** rows = eval suite `kdd28_trunk_table_selected` (43): the 34
  minus 12 near-duplicate linear trunks with near-zero W = 32 drop (advisor list `ariel_notes/results/2026-12-01_trunk_swap_advice/`),
  plus the 21 of 23 mixture-screen trunks passing rule F with BH pooled over 101 trunk rows
  (`runs/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao`, single SPO/AA + distacc_spo W = 4-32, shown equal to colrep
  r = 0 on 40 cells). Mean W = 32 drop -1.50 AUC pts (was -0.66). fig:column-replication-trunk still shows the old 34.
- **Table since 2026-11-21:** Hao settings, rows = kdd28_hao `pass_rec` of `spo_clearly_beats_aa_per_dataset.csv` (26 rows), body from
  `python3 benchmarks/src/distributed_spo_gbt/paper/tables/make_where_spo_beats_aa_hao_table.py`. Distributed CC18 + regression cells:
  `runs/2026-11-21_where_spo_beats_aa_cc18_reg_distributed/`. Table ± (since 2026-11-21): sample std over seeds of the
  fold-averaged score, none with identical seeds (distributed AA-GBT), as in the Hao-vs-YDF tables. The same command writes fig:accuracy-where-spo-outperforms-aa (mean over the 20 classification rows) and
  fig:accuracy-where-spo-outperforms-aa-regression (mean RMSE / label std, 6 rows). Column-replication figures (Hao, W = 4,
  seeds 1-5, CC18 rows renamed "<name> (CC18)"): `python3 $E/select_where_spo_beats_aa_hao.py` writes `derived/hao_{cls,reg}/`
  (strict per-member eval-suite and profile checks), then
  `make_column_replication_fig.py --csv $E/derived/hao_cls/colrep.csv --r0_csv $E/derived/hao_cls/r0.csv --single_csv
  $E/derived/hao_cls/single.csv --metric test_auc --suffix _where_spo_outperforms_aa --dist_arm colrep_distacc_spo --r0_arm
  distacc_spo --single_arms distacc_single_spo,cc18_spo --profile kdd28_hao --eval_suite none` and the same on `hao_reg` with
  `--metric test_rmse --relative --clip 5 --suffix _where_spo_outperforms_aa_regression`. Runs: `2026-11-06_hao_seeds`
  (colrep_distacc, wide_eval), `2026-11-21_where_spo_beats_aa_cc18_reg_distributed` (colrep_cc18, colrep_reg),
  `2026-11-21_colrep_w4_to_w32_r5pct_where_spo_beats_aa_hao` (W = 8/16/32 and r in 0.05 steps to 0.5, since 2026-11-22). Both
  commands take `--workers W` (default 4) and a shared mean-panel range (since 2026-11-22): `--top_ylim=-2,0.25`
  (classification), `--top_ylim=-1,4` (regression), the same for every W. Red dotted single-machine AA-GBT line (since 2026-11-22): `--aa_means $E/derived/hao_{cls,reg}/single_means.csv` (since
  2026-11-23, before: `derived/single_machine_means.csv`), written by the select script = the table generator's
  `single_machine_means.csv` rows plus the extra sets' means (checked against `--single_csv`). **Since 2026-11-23 the
  classification figures also hold madeline, jasmine, fabert, robert (24 sets)**, the wide real-dataset screen's selected
  sets (`selected_a` of `runs/2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao/derived/candidates_per_dataset.csv`):
  single SPO/AA and r = 0 from that run, the grid from `runs/2026-11-22_colrep_w4_to_w32_r5pct_madeline_jasmine_fabert_robert_hao/`,
  eval suite `kdd28_wide_real_candidates` (subset). They are not rows of the table. Regression bodies unchanged. W = 8/16/32 append `_w<W>` to `--suffix`: bodies
  `fig_column_replication_where_spo_outperforms_aa{,_regression}_w{8,16,32}_body.tex`, in one row with W = 4 (Overleaf 3a9bc66). The rest of
  this README is the superseded YDF version (old 11 sets)
- **What:** no new runs. Row subsets of the SPAA paper eval and the wide dataset eval, 41 datasets. `select_spo_advantage.py`
  keeps the 11 where single-machine SPO-GBT minus single-machine AA-GBT test AUC (fold means) > 0.005
  (`derived/spo_advantage_datasets.txt`, edge per dataset). Selection uses the same test folds the table reports. Of the 612
  rows of `derived/distacc/results.csv`, 540 come from `runs/2026-11-03_distacc/` and 72 (epsilon, philippine) from
  `runs/2026-11-04_wide_eval/`
- **Runs:** `runs/2026-11-03_distacc/`, `runs/2026-11-04_distacc_aaspo/`, `runs/2026-11-04_colrep_distacc/`, `runs/2026-11-04_wide_eval/`.
  Run facts: their READMEs
- **Profile:** `kdd28_ydf.distacc_single_spo`, `kdd28_ydf.distacc_single_aa`, `kdd28_ydf.distacc_spo`, `kdd28_ydf.distacc_aa`,
  `kdd28_ydf.distacc_single_aa_spo`, `kdd28_ydf.distacc_single_spo_harness_exact300`, `kdd28_ydf.colrep_distacc_spo`
  (`benchmarks/src/distributed_spo_gbt/params/kdd28_params.json`)
- **Settings:** effective values from the profile (`params.py show <arm>`), checked against the CSV stamp columns. Threads 4
  single, 2 per worker
- **Eval suite:** `kdd28_spo_advantage` (union of 9 `kdd28_tabarena33` + 2 `kdd28_wide_datasets` sets). Rows keep their member
  suite's stamp
- **Machine:** as in the run READMEs (2026-11-03_distacc: m7i.metal-24xl, the others: c8i.metal-96xl), distributed arms in-process
- **Date:** runs 2026-11-03 to 2026-11-06, selection 2026-11-06
- **Code:** as in the run READMEs
- **Generator:** the commands below, run from the repo root, write `_where_spo_outperforms_aa` bodies into the paper dir

```
E=benchmarks/results/kdd28/floats/accuracy/tab-naive-dist-spo-accuracy-diminishes
python3 $E/select_spo_advantage.py
python3 benchmarks/src/distributed_spo_gbt/paper/tables/make_paper_tables.py --accuracy_csv $E/derived/distacc/results.csv --dataset_shapes $E/derived/spo_advantage_shapes.csv \
  --accuracy_note "IN-PROCESS reruns (workers = threads of one process): SPAA paper eval rows on AWS m7i.metal-24xl, wide dataset eval rows on c8i.metal-96xl; datasets where single SPO-GBT beats AA-GBT by >0.005 AUC" \
  --arms distacc_single_spo,distacc_single_aa,distacc_spo,distacc_aa --profile kdd28_ydf --suffix _where_spo_outperforms_aa --purple --std_below \
  --extra aaspo=$E/derived/distacc_aaspo/results.csv,exact300=$E/derived/distacc_exact300/results.csv --extra_first --eval_suite kdd28_spo_advantage \
  --std_below --shape_below --group_header --no_figure --time_row  # table (2026-11-06), figure: drop these flags
python3 benchmarks/src/distributed_spo_gbt/paper/figures/make_column_replication_fig.py --csv $E/derived/colrep_distacc/results.csv --suffix _where_spo_outperforms_aa --metric test_auc \
  --dist_arm colrep_distacc_spo --single_csv $E/derived/distacc/results.csv --single_filter arm=single:SPO \
  --single_arms distacc_single_spo --r0_csv $E/derived/distacc/results.csv --r0_filter arm=4:SPO --r0_arm distacc_spo \
  --profile kdd28_ydf --eval_suite kdd28_spo_advantage
```
- **Inputs:** `inputs.txt`. The shapes of the 2 wide datasets come from the Hao-vs-YDF float's
  `derived/wide_shapes.csv` (marked `# cross-float` there)
- **Raw cells:** as in the run READMEs

Every `derived/` file was rebuilt byte-identically by `select_spo_advantage.py` on 2026-11-20. Expected warnings: inputs mix
the member suites, 45 SPAA rows predate the `oblique_also_axis_aligned` stamp.

**2026-12-09, loan_default dropped from the W = 16 regression floats** (fig:column-replication-w16-r0-to-50pct-regression and the
trajectories figure): f391 / f627 exceed float32 and distributed SPO diverges at r > 0 (diagnosis:
`ariel_notes/results/2026-12-09_loan_default_colrep_divergence_diagnosis/README.md`). Pin `where_spo_beats_aa_reg_w16@2`,
`select_colrep_w16_r0_to_25pct_hao.py --rmax 1` drops it (`DROP_R1`), older outputs keep it. Regression y range -2..3.
The reason sits in the tab:accuracy-spo-vs-aa-single-machine footnote (Overleaf 672ac5b).
