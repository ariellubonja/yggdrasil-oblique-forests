#!/usr/bin/env bash
# Copy analyze.py outputs into the Overleaf snapshot under the names/labels that
# comparison_with_libraries.tex and main.tex reference. Usage:
#   bash export_to_paper.sh <analysis_dir> [<overleaf_snapshot_dir>]
set -euo pipefail
A="${1:?analysis dir (output of analyze.py --out-dir)}"
P="${2:-/home/ubuntu/yggdrasil-oblique-forests/paper/vectorized_adaptive_spaa27}"
F="$P/figures/results"
mkdir -p "$F" "$P/tables"

# tables: rename file + label/ref (never hand-edit the generated bodies). The
# tables cross-reference each other, so rewrite \ref{} as well as \label{}.
RELABEL='s/{tab:main-summary-all}/{tab:auc-vs-libraries-summary}/g;
         s/{tab:huge-datasets}/{tab:auc-vs-libraries-large}/g;
         s/{tab:per-dataset-appendix/{tab:auc-vs-libraries-per-dataset/g'
sed "$RELABEL" "$A/tables/table_main_summary_all_datasets_both.tex" \
    > "$P/tables/table_auc_vs_libraries_summary.tex"
sed "$RELABEL" "$A/tables/table_huge_datasets_both.tex" \
    > "$P/tables/table_auc_vs_libraries_large_datasets.tex"
# table_train_time_vs_libraries_body.tex comes from benchmarks/src/utils/make_rf_vs_libraries_table.py (2026-12-29), not from analyze.py.
sed "$RELABEL" "$A/tables/table_per_dataset_appendix_both.tex" \
    > "$P/tables/table_auc_vs_libraries_per_dataset.tex"

# figures
declare -A MAP=(
  [fig_huge_pareto_rf]=spo_vs_gbt_pareto_rf
  [fig_huge_pareto]=spo_vs_gbt_pareto_all
  [fig_cd_rf_auc]=spo_vs_gbt_cd_rf_auc
  [fig_cd_gbt_auc]=spo_vs_gbt_cd_gbt_auc
  [fig_speedup_vs_depth]=spo_vs_gbt_speedup_vs_depth
  [fig_trunk_width]=spo_vs_gbt_trunk_width
  [fig_gbt_depth]=spo_vs_gbt_gbt_depth
  [fig_rowcol_map]=spo_vs_gbt_rowcol_map
  [fig_rowcol_map_stdsort]=spo_vs_gbt_rowcol_map_stdsort
)
for src in "${!MAP[@]}"; do
  cp -f "$A/figures/$src.pdf" "$F/${MAP[$src]}.pdf"
done
echo "exported to $P:"
ls -1 "$P"/tables/table_spo_vs_gbt_*.tex "$F"/spo_vs_gbt_*.pdf
