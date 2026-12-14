#!/usr/bin/env python3
"""One printable panel from an Advisor roofline HTML: shared log10 axis bounds, viewer controls hidden, a title on top.
Data, roofs and Advisor's renderer are untouched. Used by advisor_html_to_pdf_panels.sh."""
import argparse, json

p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst'); p.add_argument('--title', default='')
for k in ('xmin', 'xmax', 'ymin', 'ymax'): p.add_argument('--' + k, type=float, required=True)
p.add_argument('--keep-roofs', default='L1 Bandwidth,L2 Bandwidth,L3 Bandwidth,DRAM Bandwidth,SP Vector FMA Peak,Int32 Vector Add Peak,Integer Scalar Add Peak,Scalar Add Peak')
p.add_argument('--kernels-only', action='store_true', help='keep only SPO training-kernel loops (drops CSV loading, malloc, ...)')
p.add_argument('--min-pct', type=float, default=0.0, help='drop loops under this share of program self time')
p.add_argument('--labels', action='store_true', help='write a short kernel label next to each dot')
p.add_argument('--w', type=int, default=640); p.add_argument('--h', type=int, default=600)
a = p.parse_args()
s = open(a.src).read()
start = s.index('({"rooflineData"') + 1
obj, end = json.JSONDecoder().raw_decode(s, start)
rd = obj['rooflineData']
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from advisor_training_only import training_only, rebase_program_total
training_only(rd, a.src)   # never chart data loading
rebase_program_total(rd, a.src)
rd['minX'], rd['maxX'], rd['minY'], rd['maxY'] = a.xmin, a.xmax, a.ymin, a.ymax
keep = set(a.keep_roofs.split(','))   # drop AMX, VNNI, DP, Int64, scalar-bandwidth roofs
for g in rd['allRoofs']:
    g['roofs'] = [r for r in g['roofs'] if r['name'].replace(' (single-threaded)', '') in keep]
# (regex on loop name, label): first match wins
KERNELS = [(r'ProjectionEvaluator::Evaluate.*oblique\.cc:15(04|0[0-6])\b', 'ApplyProj (rows)'),
           (r'ProjectionEvaluator::Evaluate', 'ApplyProj'), (r'oblique\.cc\]?$|FindBestConditionSparseOblique', 'ApplyProj'),
           (r'Sort16Rows|Sort8Rows|hwy::.*(Recurse|Sort|Partition)', 'VQSort'), (r'__introsort|__insertion_sort|__final_insertion', 'std::sort'),
           (r'FillExampleBucketSet', 'bucket fill'), (r'FeatureNumericalCart|ScanSplits|FindBestSplit', 'Exact scan'),
           (r'UpperBound|HistogramBinner', 'binning'), (r'GenHistogramBins', 'bin gen'), (r'FeatureNumericalHistogram', 'hist. split'),
           (r'SampleProjection|binomial_distribution|mersenne_twister|uniform_int_distribution|uniform_real|generate_canonical', 'proj. sampling'),
           (r'svml_log|libm_log|logf?\b', 'log (entropy)')]
import re as _re
total = rd['programTotal'][0]['selfTime']
def label(n):
    return next((l for rx, l in KERNELS if _re.search(rx, n)), None)
rd['loops'] = [l for l in rd['loops'] if l.get('selfTime', 0) >= a.min_pct / 100 * total and (not a.kernels_only or label(l['name']))]
s = s[:start] + json.dumps(obj, separators=(',', ':')) + s[end:]
css = f"""<style>
@page {{ size: {a.w}px {a.h}px; margin: 0 }}
html, body {{ width: {a.w}px; height: {a.h}px; overflow: hidden; margin: 0 }}
.top_report_area, #summary_info_bar, #roofline_zoom_toolbar, #roofline_menu_button, .idvcroofline_settings_holder,
#roofline_summary, #roofline_frame_settings, .frame_settings_area, #roofline_legend, #SVG_0_ForegroundLayer,
.idvcsplitter_horz_splitter, .total_point, .idvcroofline_total_line, .idvcchart_roofline_center_marker,
.idvcroofline_total_value_tick, .idvcroofline_total_value_tick_active, .idvcroofline_histogram_slider, .idvcroofline_histogram_slider_active {{ display: none !important }}
/* whole-program point hidden: it includes data loading */
/* pull the chart up into the space of the hidden header and toolbars */
.content {{ top: 26px !important; border: none !important }} #roofline_content {{ top: 0 !important }}
#panel_title {{ font: bold 15px Helvetica, Arial, sans-serif; text-align: center; padding: 6px 0 0 0 }}
</style>"""
import re
s = s.replace('</head>', css + '</head>', 1)
s = re.sub(r'(<body[^>]*>)', lambda m: m.group(1) + f'<div id="panel_title">{a.title}</div>', s, count=1)
if a.labels:
    rules = json.dumps(KERNELS)
    js = '''<script>(function(){const R=%s.map(r=>[new RegExp(r[0]),r[1]]);
function go(){const cs=document.querySelectorAll('circle.roofline_loop'); if(!cs.length){setTimeout(go,200);return}
 cs.forEach(c=>{const d=c.roofLinePoint&&c.roofLinePoint.loopData; if(!d)return; const m=R.find(r=>r[0].test(d.name)); if(!m)return;
  const t=document.createElementNS('http://www.w3.org/2000/svg','text'); t.setAttribute('x',+c.getAttribute('cx')+ +c.getAttribute('r')+2);
  t.setAttribute('y',+c.getAttribute('cy')+4); t.setAttribute('style','font:11px Helvetica,Arial,sans-serif;fill:#222;paint-order:stroke;stroke:#fff;stroke-width:3px');
  t.textContent=m[1]; c.parentNode.appendChild(t);});}
window.addEventListener('load',()=>setTimeout(go,800));})();</script>''' % rules
    s = s.replace('</body>', js + '</body>', 1)
open(a.dst, 'w').write(s)
