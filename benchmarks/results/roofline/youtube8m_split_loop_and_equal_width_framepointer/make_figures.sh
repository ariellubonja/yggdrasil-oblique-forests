#!/usr/bin/env bash
# The two merged YouTube-8M rooflines of the paper: Exact and scalar Random from the December runs, the other arms from this directory.
cd "$(dirname "$0")"; export XMIN=-1.69897 XMAX=1.30103 YMIN=0 YMAX=3.8976270912904414 W=820
export PANEL_ARGS="--collapse --min-pct 1 --labels --legend --colour-ths 5,20 --target-pct 90"
export MERGE_ARGS="--size-by-time 24 --colour-by-share 20 --single-arm 3 --legend-px 15 --label-px ${LP:-14} --legend-bottom ${LB:-160}"
# scripts from git, plus two label positions farther above a dot (Equal Width and Dyn. Exact collide otherwise)
T=$(mktemp -d); cp ../../../src/profiling/roofline/*.{py,sh} "$T/"; trap 'rm -rf "$TD"' EXIT; TD=$T
python3 - "$T/advisor_html_panel.py" <<'P'
import sys
s = open(sys.argv[1]).read(); o = "[cx-r-3,cy+r+13,'end']];"; assert s.count(o) == 1
open(sys.argv[1], "w").write(s.replace(o, "[cx-r-3,cy+r+13,'end'],[cx-r,cy-r-22,'start'],[cx,cy-r-38,'middle']];"))
P
T=$T/advisor_html_to_pdf_panels.sh; RF=../youtube8m_rf_d20_framepointer; GB=../youtube8m_spo_gbt_pf_framepointer
MERGE="Exact (Optimized Baseline),Scalar Random Hist.,Vectorized Random Hist.,Equal Width Hist.,Dynamic" MERGE_TITLE="SPO-RF depth 20, YouTube-8M" \
 MERGE_DOT_NAMES=",Scalar Random,Vec. Random,Equal Width,Exact split=Dyn. Exact|Histogram split=Dyn. Hist." \
 bash $T roofline_rf_youtube8m_d20_merged_with_equal_width.pdf "1=$RF/adv_rf_d20_ourprs.roofline_mixed.html" "2=$RF/adv_rf_d20_fork_scalar_rand256.roofline_mixed.html" \
 "3=adv_rf_d20_fork_rand256.roofline_mixed.html" "4=adv_rf_d20_fork_ew256.roofline_mixed.html" "5=adv_rf_d20_fork_dyn256.roofline_mixed.html"
MERGE="Exact (Optimized Baseline),Scalar Random Hist.,Vectorized Random Hist.,Equal Width Hist." MERGE_TITLE="SPO-GBT depth 6, YouTube-8M" \
 MERGE_DOT_NAMES=",Scalar Random,Vec. Random,Equal Width" \
 bash $T roofline_spo_gbt_youtube8m_d6_merged_with_equal_width.pdf "1=$GB/adv_gbt_ourprs.roofline_mixed.html" "2=$GB/adv_gbt_fork_scalar_rand256.roofline_mixed.html" \
 "3=adv_gbt_fork_rand256.roofline_mixed.html" "4=adv_gbt_fork_ew256.roofline_mixed.html"
