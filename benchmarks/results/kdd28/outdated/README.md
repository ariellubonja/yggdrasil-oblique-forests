# outdated/: KDD28 results that no paper float reads (moved here 2026-11-04)

Kept as history and as the "before" of the fix comparisons. One line each: what it is, why it is outdated.
`check_layout.py` requires every entry of this folder to be named here.

| Entry | Why outdated |
|---|---|
| `tab-dist-accuracy/` | float dir of tab:dist-accuracy, fig:dist-accuracy-mean (earlier settings, profile `table8`): float dropped from main.tex (Overleaf 549e754, 2026-11-04), moved here 2026-11-20. `derived/table8_results.csv` still rebuilds the body |
| `tab-cc18-aa-spo/` | float dir of tab:cc18-aa-spo (profile `cc18_aa_spo`): float dropped from main.tex (Overleaf 549e754, 2026-11-04), moved here 2026-11-20 |
| `tab-column-replication/` | float dir of tab:column-replication, fig:column-replication (profile `table2`): float dropped from main.tex (Overleaf 549e754, 2026-11-04), moved here 2026-11-20 |
| `tab-cc18-aa-spo-ydf/` | kdd28_ydf CC18 arms (a), (d), (e), 1020 rows (2026-11-03 m7i): float dropped from main.tex (Overleaf 39e5431). Valid results, body `table_cc18_aa_spo_ydf_body.tex` still regenerates (with `--recorded` = `runs/2026-11-03_cc18_aa_spo/results.csv`) |
| `tab-column-replication-ydf-cc18/` | kdd28_ydf CC18 fold-0 column replication (1870 + 340 rows, 2026-11-03 m7i): superseded on 2026-11-04 by the TabArena `colrep_distacc` run in `runs/2026-11-04_colrep_distacc/` |
| `fixed_reruns_2026-11-01_stages/` | intermediate fix stages of the 2026-11-01 reruns (bin fix only, per-worker budget, numeric typing, a repeat): superseded by the all-fixes runs |
| `fixed_reruns_2026-11-01_duplicates/` | `paper_inputs/table2/` (= table2_single10 with the 5-seed single row) and the seed-1 `table3_results.csv`: superseded copies |
| `paper_refs_pre_7c0eebd3/` | the published pre-fix Table 2/3 cells (bugs 7c0eebd3 discretization, dc1a8494 ties): the "before" of `fixed_reruns/compare_fixed_reruns.py` |
| `vertex_p_F_prefix_20261025/` | Vertex P = F grids on the pre-fix image (pfhm4_, pfgrid, pfhm4bar 20261025): replaced by `runs/vertex_p_F/pf*fix20261101_*` |
| `higgs_hm16_probes_20261026/` | HIGGS n2-highmem-16 probes (presort, CPU series, forced discretization, host variance), journal 2026-10-26: no float |
| `inprocess_m7i_grid_20261012/` | in-process m7i 50-tree grid, anchors and their driver logs: smoke tests only, runtime table dropped 2026-11-03 |
| `vertex_scaling_20261015/` | family B weak/strong scaling on n2-highmem-2: out of the paper since 2026-10-26 (`make_scaling_tables.py` still reads it) |
| `naive_column_shipping_20261029/` | the published pre-fix Table 3 Vertex run (merged from cross-worker-col-comms): replaced by `runs/2026-11-01_cross_network/` (float `floats/runtime/tab-cross-network/`) |
| `runtime_distributed_spo_gbt_README_20261026.md` | the old `runtime/distributed_spo_gbt/README.md` file table: replaced by `benchmarks/results/kdd28/README.md` |
| `2026-11-19_ordinal_vs_native/` | AA ordinal vs native, 4 datasets, PyPI ydf 0.16.1 on macOS: stashed 2026-11-29, every categorical-handling result reruns on this fork's code (user directive) |
| `2026-11-22_categorical_dropped_vs_ordinal_aa_spo_gbt/` | AA/SPO dropped vs ordinal, 4 datasets, PyPI ydf 0.16.1 on macOS: stashed 2026-11-29 (same reason) |
| `2026-11-29_categorical_handling_aa_spo_gbt_spaa_eval_categorical_datasets_linux/` | 10 categorical-handling arms x 22 datasets (1413 cells, out-of-fold arm partial), PyPI ydf 0.16.1 on Linux, SPO at YDF defaults: stashed 2026-11-29, not the fork's code, SPO not Hao's params |
| `2026-11-29_categorical_handling_spo_gbt_hao_params_spaa_eval_categorical_datasets_linux/` | 5 SPO arms x 22 datasets under Hao's params (510 cells), PyPI ydf 0.16.1: stashed 2026-11-29, not the fork's code |
| `2026-12-05_categorical_nan_mean_code_rows/` | result rows trained on folds where a categorical NaN took the mean code: replaced in place by reruns on the train-fold-mode folds (85a50988, 2026-12-05). `manifest.json` lists the files and original hashes |
| `2026-12-05_cross_network_pre_same_day_rows/` | 2026-11-01 tab:cross-network rows: replaced by the same-day Vertex rerun of all 34 CC18 sets with a prebuilt cache (b99df372, 2026-12-05, user decision). `manifest.json` lists the files |
| `2026-12-05_cylinder_bands_caliper_numeric_rows/` | cylinder-bands rows with caliper as a numeric column: replaced by reruns with caliper coded as categorical (5bcf1952, 2026-12-05, user decision). `manifest.json` lists the files |
