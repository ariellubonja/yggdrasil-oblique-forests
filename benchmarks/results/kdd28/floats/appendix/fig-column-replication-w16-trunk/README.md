# fig:column-replication-w16-trunk

Results behind the KDD28 float below. Rebuild the body with the generator commands. Index and rules: `benchmarks/results/kdd28/README.md`.

- **Labels:** `fig:column-replication-w16-trunk` (user request 2026-12-01: "separate figures for trunk"), in
  `sec:column-replication-w16-r0-to-50pct` after fig:column-replication-w16-pair-coverage (Overleaf c437ce7). Appendix tier
- **Status:** generated 2026-12-01, in main.tex since 2026-12-01 (Overleaf c437ce7). 43 trunks since 2026-12-02 (Overleaf b63bbed)
- **Profile:** `kdd28_hao.colrep_w16_r0_to_25pct`, `kdd28_hao.colrep_distacc_spo`, `kdd28_hao.colrep_w16_r0_to_50pct` and `kdd28_hao.distacc_spo` (distributed), `kdd28_hao.distacc_single_spo`
  (single SPO line), `kdd28_ydf.distacc_single_aa` (single AA line)
- **Eval suite:** `kdd28_trunk_table_selected` (since 2026-12-02, was `kdd28_trunk_colrep_selected`), checked strictly in the select
  script (rows stamped `kdd28_trunk_generator_screen` or `kdd28_trunk_mix_screen`).
  The figure generator runs with `--eval_suite none`, as for the other column-replication figures
- **Machine:** c8i.96xlarge (ariel-ydf-1, 2026-12-01 cells), c8i.metal-96xl (ariel-ydf-4, 2026-11-30 and 2026-12-01 mixture cells),
  m8i.metal-96xl / m8i.96xlarge (ariel-ydf-4 / -5, 2026-12-02 mixture colrep), in-process MULTI_THREAD
- **Date:** runs 2026-11-30 and 2026-12-01, figure 2026-12-01
- **Code:** binaries f171a9eec46b (train_distributed_gbt) on both runs, select script and generator at 59bf4a8e + d0d93299 (dataset lists)
- **Raw cells:** see the run READMEs
- **Runs:** `runs/2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao/trunk/` (fine grid, profile
  `kdd28_hao.colrep_w16_r0_to_25pct`) first, then the W = 16 cells of `runs/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao/`
  (`kdd28_hao.colrep_distacc_spo`, alias of `colrep_w4_to_w32_r0_to_100pct`) for r = 0, the 0.05 steps of seeds 2-5 and r = 0.3..0.5.
  Single SPO / AA lines: `fig-column-replication-trunk/derived/single{,_means}.csv` (checked by its `select_trunk_colrep.py`).
  The 21 mixture trunks (2026-12-02): r > 0 from `runs/2026-12-02_trunk43_spo_w1_aa_w4_and_mix21_colrep_w16_r0_to_50pct_hao/mix_screen/kdd28_hao_colrep_w16/`
  (`kdd28_hao.colrep_w16_r0_to_50pct`), r = 0 and single SPO / AA from `runs/2026-12-01_trunk_mix_screen_spo_vs_aa_and_w4_to_w32_r0_hao/`
- **Grid:** W = 16, random replication, r = 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
  0.45, 0.5. Seeds 1-5, 5 folds, 43 trunks of `kdd28_trunk_table_selected` (dataset list `trunk_table_selected@1`: 22 of the 34 earlier trunks
  plus 21 mixture trunks). 18,275 cells
- **Settings:** as fig:column-replication-trunk (300 trees, depth 6, P = F max 1000, density 1.5, BINARY, no validation, no early
  stopping, 2 threads per worker)
- **Checks (select script):** strict eval suite and profile per source. Seed-1 reruns equal the 2026-11-30 cells (test AUC and
  held_cols). 550 skipped duplicate-replica cells (of the 22) are recorded cells that equal their source. No fills needed. Mixture
  seed-1 r = 0 reruns equal the 2026-12-01 16:SPO cells (10 of 10). Complete grid
- **Generator:** from the repo root
  ```
  E=benchmarks/results/kdd28/floats/appendix/fig-column-replication-w16-trunk/derived
  python3 $E/../select_trunk_colrep_w16.py
  python3 benchmarks/src/distributed_spo_gbt/paper/figures/make_column_replication_fig.py --merged --csv $E/colrep.csv \
    --single_csv $E/single.csv --aa_means $E/single_means.csv --metric test_auc --clip 3 --top_ylim=-3,1 \
    --suffix _w16_r0_to_50pct_trunk --profile kdd28_hao --eval_suite none --dist_arm colrep_w16_r0_to_25pct,colrep_distacc_spo,colrep_w16_r0_to_50pct,distacc_spo \
    --single_arms distacc_single_spo --workers 16 --xmax 0.5 --dataset_list trunk_table_selected@1
  ```
  Body `fig_column_replication_w16_r0_to_50pct_trunk_body.tex` + `column_replication_w16_r0_to_50pct_trunk/`
- **Result (43 trunks, 2026-12-02):** mean Δ test AUC vs single SPO: -0.84 pts at r = 0, -0.34 at 0.05, -0.22 at 0.1, -0.09 at
  0.25, -0.06 at 0.3, within ±0.02 from r = 0.35. Single AA -2.42 pts. (34 trunks, 2026-12-01: -0.37 at r = 0, AA -1.74.) One dot below -3 hidden (trunk_mix_n16000_f256_k16_auc75_rho0, -3.12 at r = 0)
- **Inputs:** `inputs.txt`
