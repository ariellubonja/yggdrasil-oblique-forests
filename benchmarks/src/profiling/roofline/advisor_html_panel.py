#!/usr/bin/env python3
"""One printable panel from an Advisor roofline HTML: training loops only (never data loading), relevant roofs only,
optional collapse of kernel functions into one dot each (reports with --stacks), viewer controls hidden, a title on top.
Advisor's renderer draws everything. Used by advisor_html_to_pdf_panels.sh."""
import argparse, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from advisor_training_only import training_only, rebase_program_total, keep_tree_nodes

p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst'); p.add_argument('--title', default='')
for k in ('xmin', 'xmax', 'ymin', 'ymax'): p.add_argument('--' + k, type=float, required=True)
p.add_argument('--keep-roofs', default='L1 Bandwidth,L2 Bandwidth,L3 Bandwidth,DRAM Bandwidth,SP Vector FMA Peak,'
                                       'Int32 Vector Add Peak,Integer Scalar Add Peak,Scalar Add Peak')
p.add_argument('--min-pct', type=float, default=0.0, help='drop dots under this share of training self time')
p.add_argument('--collapse', action='store_true', help='one dot per kernel function (needs a --stacks report)')
p.add_argument('--labels', action='store_true', help='write a function label next to each dot (drawn after Advisor renders)')
p.add_argument('--legend', action='store_true', help='legend: each dot\'s CPU time (s, summed over threads) and % of training CPU')
p.add_argument('--colour-ths', default='', help='fixed dot colour cut-offs "G,Y" in %% of time: green <=G, yellow <=Y, '
               'red above (Advisor\'s own threshold settings). Empty = Advisor\'s adaptive per-chart cut-offs')
p.add_argument('--w', type=int, default=640); p.add_argument('--h', type=int, default=600)
a = p.parse_args()
KERNEL_FNS = re.compile(r'(ProjectionEvaluator::Evaluate|FindSplitLabel\w*FeatureNumerical(Cart|Histogram)\w*'
                        r'|internal::SampleProjection)(<.*>)?$')

s = open(a.src).read()
start = s.index('({"rooflineData"') + 1
obj, end = json.JSONDecoder().raw_decode(s, start)
rd = obj['rooflineData']
training_only(rd, a.src)   # never chart data loading
rebase_program_total(rd, a.src)
rd['minX'], rd['maxX'], rd['minY'], rd['maxY'] = a.xmin, a.xmax, a.ymin, a.ymax
keep_roofs = set(a.keep_roofs.split(','))   # drop AMX, VNNI, DP, Int64, scalar-bandwidth roofs
for g in rd['allRoofs']:
    g['roofs'] = [r for r in g['roofs'] if r['name'].replace(' (single-threaded)', '') in keep_roofs]

L = rd['loops']; thr = a.min_pct / 100 * rd['programTotal'][0]['selfTime']
if a.collapse:
    if not rd.get('withCallstacks'): raise SystemExit(f'{a.src}: --collapse needs a report collected with --stacks')
    for n in L:
        if n.get('children') and not n['name'].startswith('[') and KERNEL_FNS.search(n['name']): n['state'] = '+'
    def under_collapsed(i):   # hidden by the viewer anyway, keep for tree consistency
        j = L[i].get('parent')
        while j is not None:
            if L[j].get('state') == '+': return True
            j = L[j].get('parent')
        return False
    keep = [i for i, n in enumerate(L) if n['name'] == 'Total' or (n.get('state') == '+' and n.get('totalTime', 0) >= thr)
            or n.get('selfTime', 0) >= thr or under_collapsed(i)]
    explicit = set(keep)
    order = keep_tree_nodes(rd, keep)   # tree links are array positions: remap them
    for new, old in enumerate(order):   # ancestors kept only for the tree: no dot of their own
        if old not in explicit and rd['loops'][new]['name'] != 'Total':
            for k in ('x', 'y'): rd['loops'][new].pop(k, None)
else:
    rd['loops'] = [l for l in L if l.get('selfTime', 0) >= thr]
LABELS = [(r'ProjectionEvaluator::Evaluate$', 'ApplyProjection'), (r'FeatureNumericalCart', 'Exact split'),
          (r'FeatureNumericalHistogram', 'Histogram split'), (r'SampleProjection$', 'Proj. sampling'),
          (r'ProjectionEvaluator::ProjectionEvaluator', 'Evaluator setup'), (r'EvalConditionTemplate', 'Partition'),
          (r'FindBestConditionClassification$', 'Split manager')]
def label_of(name):
    nm = name.split('(')[0]
    for rx, l in LABELS:
        if re.search(rx, nm): return l
    return re.sub(r'<.*$', '', re.sub(r' at [^\]]*\]$', '', nm.replace('[loop in ', ''))).split('::')[-1]
legend_html = ''
if a.legend:
    L2 = rd['loops']; train_cpu = rd['programTotal'][0]['selfTime']
    def hidden(k):
        j = L2[k].get('parent')
        while j is not None:
            if L2[j].get('state') == '+': return True
            j = L2[j].get('parent')
        return False
    vis = [n for k, n in enumerate(L2) if n['name'] != 'Total' and not hidden(k) and (n.get('state') == '+' or 'x' in n)]
    got = {}
    for n in vis:   # a label can map to several nodes (e.g. two Cart instantiations): sum them
        l = label_of(n['name']); got[l] = got.get(l, 0) + (n['totalTime'] if n.get('state') == '+' else n['selfTime'])
    FIXED = ['ApplyProjection', 'Exact split', 'Histogram split', 'Proj. sampling']   # same rows in every panel
    rows = [(l, got.get(l)) for l in FIXED] + sorted((l, t) for l, t in got.items() if l not in FIXED)
    legend_html = ('<div id="panel_legend"><b>CPU time (s, all threads) and % of training</b>' + ''.join(
        (f'<div>{l}: {t:,.0f} s ({t / train_cpu * 100:.1f}%)</div>' if t is not None else f'<div style="color:#999">{l}: none</div>') for l, t in rows) +
        f'<div style="color:#666">training total: {train_cpu:,.0f} s</div></div>')
s = s[:start] + json.dumps(obj, separators=(',', ':')) + s[end:]
css = f"""<style>
@page {{ size: {a.w}px {a.h}px; margin: 0 }}
html, body {{ width: {a.w}px; height: {a.h}px; overflow: hidden; margin: 0 }}
.top_report_area, #summary_info_bar, #roofline_zoom_toolbar, #roofline_menu_button, .idvcroofline_settings_holder,
#roofline_summary, #roofline_frame_settings, .frame_settings_area, #roofline_legend, #SVG_0_ForegroundLayer,
.idvcsplitter_horz_splitter, .total_point, .idvcroofline_total_line, .idvcchart_roofline_center_marker,
.idvcroofline_total_value_tick, .idvcroofline_total_value_tick_active, .idvcroofline_histogram_slider,
.idvcroofline_histogram_slider_active, .roofline_loop.no_loop_position {{ display: none !important }}
/* no_loop_position = ancestor functions kept only to hold the call tree together */
/* whole-program point hidden: it includes data loading. Chart pulled up into the hidden header's space */
.content {{ top: 26px !important; border: none !important }} #roofline_content {{ top: 0 !important }}
#panel_title {{ font: bold 15px Helvetica, Arial, sans-serif; text-align: center; padding: 6px 0 0 0 }}
#panel_legend {{ position: absolute; right: 12px; bottom: 168px; z-index: 10; font: 11px Helvetica, Arial, sans-serif;
  background: rgba(255,255,255,.92); border: 1px solid #ccc; padding: 4px 7px; line-height: 1.35 }}
</style>"""
s = s.replace('</head>', css + '</head>', 1)
s = re.sub(r'(<body[^>]*>)', lambda m: m.group(1) + f'<div id="panel_title">{a.title}</div>' + legend_html, s, count=1)
if a.labels:   # unknown dots get their short function name
    js = """<script>(function(){const R=%s.map(r=>[new RegExp(r[0]),r[1]]);
function short(n){n=n.replace(/^\\[loop in /,'').replace(/ at [^\\]]*\\]$/,'').replace(/<.*$/,'');return n.split('::').pop();}
const placed=[];   // label boxes already drawn: later labels move left / above / below to avoid them
function go(){const cs=[...document.querySelectorAll('circle.roofline_loop')].filter(c=>getComputedStyle(c).display!=='none'&&!c.classList.contains('idvc_hidden')&&!c.classList.contains('no_loop_position'));
 if(!cs.length){setTimeout(go,200);return}
 cs.forEach(c=>placed.push(c.getBBox()));   // labels must not cover any dot either
 cs.forEach(c=>{const d=c.roofLinePoint&&c.roofLinePoint.loopData; if(!d)return; const nm=d.name.split('(')[0]; const m=R.find(r=>r[0].test(nm));
  const t=document.createElementNS('http://www.w3.org/2000/svg','text'); t.setAttribute('x',+c.getAttribute('cx')+ +c.getAttribute('r')+3);
  t.setAttribute('y',+c.getAttribute('cy')+4); t.setAttribute('style','font:12px Helvetica,Arial,sans-serif;fill:#111;paint-order:stroke;stroke:#fff;stroke-width:3px');
  t.textContent=m?m[1]:short(d.name); c.parentNode.appendChild(t);
  const cx=+c.getAttribute('cx'), cy=+c.getAttribute('cy'), r=+c.getAttribute('r');
  const hit=b=>placed.some(p=>!(b.x+b.width<p.x||p.x+p.width<b.x||b.y+b.height<p.y||p.y+p.height<b.y));
  const tries=[[cx+r+3,cy+4,'start'],[cx-r-3,cy+4,'end'],[cx-r,cy-r-4,'start'],[cx-r,cy+r+13,'start']];
  for(const [x,y,anc] of tries){t.setAttribute('x',x);t.setAttribute('y',y);t.setAttribute('text-anchor',anc);if(!hit(t.getBBox()))break;}
  placed.push(t.getBBox());});}
window.addEventListener('load',()=>setTimeout(go,1500));})();</script>""" % json.dumps(LABELS)
    s = s.replace('</body>', js + '</body>', 1)
if a.colour_ths:   # yellow first: Advisor keeps the cut-offs ascending
    g, y = a.colour_ths.split(',')
    # weight = CPU (self) time share, as in the legend. Advisor's default elapsed share is coarse (whole seconds)
    s = s.replace('</body>', """<script>window.addEventListener('load',()=>setTimeout(()=>{
 const w=document.getElementById('roofline_loop_weight_base'); w.value='selfTime'; w.dispatchEvent(new Event('change',{bubbles:true}));
 const i=[...document.querySelectorAll(
 'input.threshold_input')]; [[1,'%s'],[0,'%s']].forEach(([k,v])=>{i[k].value=v; i[k].oninput({target:i[k]});});},600));</script></body>"""
     % (y, g), 1)
# same axes in every panel: Advisor's own zoom (log10 units). It only zooms inside the panel's data range, so the
# bounds must lie inside every panel's range
s = s.replace('</body>', """<script>window.addEventListener('load',()=>setTimeout(()=>{const z=window.rooflineView&&
 window.rooflineView.roofline.companions.zooming; if(z) z.setZoom({minX:%.12g,maxX:%.12g,minY:%.12g,maxY:%.12g});},800));</script></body>"""
 % (a.xmin, a.xmax, a.ymin, a.ymax), 1)
# freeze: once Advisor and the labels are done, drop every script so a printed copy cannot redraw the chart
s = s.replace('</body>', """<script>window.addEventListener('load',()=>setTimeout(()=>{
 document.querySelectorAll('canvas').forEach(c=>c.style.display='none');
 document.querySelectorAll('div, svg').forEach(e=>{if(e.closest('.idvcroofline_axis_caption,#panel_legend,#panel_title'))return; const r=e.getBoundingClientRect(); if(r.width&&r.height){
  e.style.width=r.width+'px'; e.style.height=r.height+'px'; if(e.tagName.toLowerCase()==='svg'){e.setAttribute('width',r.width); e.setAttribute('height',r.height);}}});
 document.querySelectorAll('script').forEach(x=>x.remove()); document.body.setAttribute('data-frozen','1');},4000));</script></body>""", 1)
open(a.dst, 'w').write(s)
