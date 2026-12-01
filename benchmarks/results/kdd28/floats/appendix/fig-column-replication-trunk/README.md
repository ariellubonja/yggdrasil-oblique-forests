# fig:column-replication-trunk

Results behind the KDD28 float below. Rebuild the bodies with the generator commands. Index and rules: `benchmarks/results/kdd28/README.md`.

- **Labels:** `fig:column-replication-trunk` (user request 2026-11-30). Same panels as fig:column-replication-where-spo-outperforms-aa
- **Status:** generated 2026-11-30, in main.tex since 2026-12-01 (Overleaf c221cda), below fig:column-replication-where-spo-outperforms-aa. Appendix tier
- **Runs:** `runs/2026-11-30_colrep_w4_to_w32_r5pct_trunk34_spo_beats_aa_hao/` (grid + single SPO), single AA from
  `runs/2026-11-23_trunk_shape_and_generator_screen_spo_vs_aa_hao/kdd28_ydf/`. Run facts: their READMEs
- **Profile:** `kdd28_hao.colrep_distacc_spo` (W = 4/8/16/32, r grid incl. r = 0), `kdd28_hao.distacc_single_spo`, single AA
  line `kdd28_ydf.distacc_single_aa`
- **Settings:** 300 trees, depth 6, EXACT, P = F (max 1000), density 1.5, BINARY, split budget, no validation, no early
  stopping. 2 threads per worker, 4 single. Seeds 1-5, 5 folds. Δ = distributed minus single-machine SPO test AUC (pts),
  fold and seed mean per trunk
- **Eval suite:** `kdd28_trunk_colrep_selected` (34 trunks, union of `kdd28_trunk_generator_screen`), checked strictly in
  `select_trunk_colrep.py`. The figure generator runs with `--eval_suite none`, as for the where-SPO figures
- **Machine:** c8i.metal-96xl (ariel-ydf-4), in-process MULTI_THREAD workers
- **Date:** run 2026-11-30, figure 2026-11-30
- **Code:** 550acbbf + `eval_suites.json` (new suite), binaries built on the box
- **Generator:** from the repo root
  ```
  E=benchmarks/results/kdd28/floats/appendix/fig-column-replication-trunk
  python3 $E/select_trunk_colrep.py
  for W in 4 8 16 32; do s=_trunk; [ $W != 4 ] && s=_trunk_w$W; python3 benchmarks/src/distributed_spo_gbt/paper/figures/make_column_replication_fig.py \
    --csv $E/derived/colrep.csv --single_csv $E/derived/single.csv --metric test_auc --suffix $s --dist_arm colrep_distacc_spo \
    --single_arms distacc_single_spo --profile kdd28_hao --eval_suite none --workers $W --aa_means $E/derived/single_means.csv --top_ylim=-2,0.25; done
  ```
  Bodies `fig_column_replication_trunk{,_w8,_w16,_w32}_body.tex` + `column_replication_trunk*/` in the paper figures dir.
  `--top_ylim=-2,0.25` = the where-SPO classification figure's range
- **Inputs:** `inputs.txt`
- **Raw cells:** see the run README
- **Result:** mean Δ at r = 0: -0.06 (W = 4), -0.14 (8), -0.37 (16), -0.66 (32) pts. r ≥ 0.5 is within ±0.05 pts of
  single SPO at every W. Single AA sits at -1.74 pts. No per-dataset Δ outside ±5 pts
