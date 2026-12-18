#!/usr/bin/env python3
"""Merge panels from advisor_html_panel.py (same axes, --collapse) into one: every arm's kernel dots on the first
arm's chart, labelled by --dot-names (--single kernels: one arm only), optional arrows between arms.
Dot times are rescaled so colour and size keep each arm's own share of its training time."""
import argparse, json, re, sys

p = argparse.ArgumentParser(); p.add_argument('dst'); p.add_argument('srcs', nargs='+'); p.add_argument('--title', default='')
p.add_argument('--arm-names', required=True, help='comma-separated arm names, one per src, for the legend')
p.add_argument('--single', default='ApplyProjection', help='","-separated kernels drawn once, from --single-arm. '
               'Legend: their mean time and share over all arms, marked *')
p.add_argument('--single-arm', type=int, default=1, help='1-based arm whose --single kernel dots are drawn')
p.add_argument('--dot-names', default='', help='comma-separated dot label per arm (its non --single kernels), empty = kernel '
               'name. An arm with several kernels: "Exact split=Dyn. Exact|Histogram split=Dyn. Hist."')
p.add_argument('--size-by-time', type=float, default=0, help='largest dot radius (px): dot AREA proportional to its '
               'CPU seconds across all arms. 0 = Advisor\'s own size buckets')
p.add_argument('--colour-by-share', type=float, default=0, help='continuous dot colour by share of its arm\'s training: '
               'green 0 %%, yellow at this %%, red 100 %%. 0 = Advisor\'s colour buckets')
p.add_argument('--legend-px', type=float, default=0, help='legend font size (px), 0 = panel default (11)')
p.add_argument('--legend-bottom', type=float, default=0, help='legend distance from the panel bottom (px), 0 = panel default (168)')
p.add_argument('--label-px', type=float, default=0, help='dot label font size (px), 0 = panel default (12)')
p.add_argument('--chains', default='',
               help='";"-separated kernel groups joined by arrows across arms ("|" = one group, e.g. split finders)')
a = p.parse_args(); arms = a.arm_names.split(',')
assert len(arms) == len(a.srcs), 'one arm name per src'
SHORT = {'ApplyProjection': 'ApplyProj.', 'Exact split': 'Exact split', 'Histogram split': 'Hist. split',
         'Proj. sampling': 'Proj. sampling'}
LABEL_RX = [(r'ProjectionEvaluator::Evaluate', 'ApplyProjection'), (r'FeatureNumericalCart', 'Exact split'),
            (r'FeatureNumericalHistogram', 'Histogram split'), (r'SampleProjection', 'Proj. sampling')]

def load(path):
    s = open(path).read(); st = s.index('({"rooflineData"') + 1
    obj, end = json.JSONDecoder().raw_decode(s, st); return s, st, end, obj

def dots(rd):   # visible collapsed kernel dots: (index, kernel label)
    out = []
    for k, n in enumerate(rd['loops']):
        if n.get('state') != '+': continue
        lab = next((l for rx, l in LABEL_RX if re.search(rx, n['name'])), None)
        if lab: out.append((k, lab))
    return out

s, st, end, obj = load(a.srcs[0]); rd = obj['rooflineData']; L = rd['loops']
base_total = rd['programTotal'][0]['selfTime']; sa = a.single_arm - 1
par = L[dots(rd)[0][0]]['parent']   # copies hang beside a base kernel dot, as leaves
names, secs, share, hide = [], {}, {}, set()   # names[arm] = {label: dot name}. secs / share: dot name -> CPU s / % of arm
cov = []   # per arm: % of training time its dots cover, from its panel legend
per = {}   # kernel label -> [(CPU s, % of arm)] over arms, from each panel's own legend (dot or not)
for i, src in enumerate(a.srcs):
    si = s if i == 0 else open(src).read(); rdi = rd if i == 0 else load(src)[3]['rooflineData']
    for lab, t, pc in re.findall(r'<div>([^<:]+): ([\d,]+) s \(([\d.]+)%\)</div>', si.split('id="panel_legend"')[1].split('</div></div>')[0] + '</div>'):
        per.setdefault(lab, []).append((float(t.replace(',', '')), float(pc)))
    cov += [float(c) for c in re.findall(r'shown in this roofline: ([\d.]+)%', si)][:1]
    tot = rdi['programTotal'][0]['selfTime']; got = {}
    for k, lab in dots(rdi):
        n = rdi['loops'][k]; one = lab in a.single.split(','); t = n['totalTime']
        dn = (a.dot_names.split(',') + [''] * len(arms))[i]
        if '=' in dn: dn = dict(x.split('=', 1) for x in dn.split('|')).get(lab, '')
        nm = lab if one or not dn else dn; got[lab] = nm
        if i == 0 and one and sa != 0: n['name'] = '__hidden ' + lab; hide.add(n['name']); continue
        if (i == sa) if one else True: secs[nm] = t; share[nm] = t / tot * 100
        if i == 0: n['name'] = nm; continue
        if one and i != sa: continue
        new = dict(n, name=nm, state='-', parent=par, id=n['id'] + 10 ** 15 * i,
                   key=-1000 * i - len(L), x=n['x1'], y=n['y1'])
        new.pop('children', None); new['selfTime'] = new['totalTime'] = t * base_total / tot
        L.append(new); L[par].setdefault('children', []).append(len(L) - 1)
    names.append(got)
def avg(lab): v = per.get(lab, []); return (sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v)) if v else (0, 0)
for lab in a.single.split(','):   # a --single dot's size and colour use its legend values (mean over arms)
    if lab in names[sa]: secs[names[sa][lab]], share[names[sa][lab]] = avg(lab)
rows = [f'SampleProjection - {avg("Proj. sampling")[0]:,.0f} s ({avg("Proj. sampling")[1]:.1f}%) (not shown)']
rows += [f'{lab}* - {avg(lab)[0]:,.0f} s ({avg(lab)[1]:.1f}%)' for lab in a.single.split(',')]
rows += [f'&nbsp;&nbsp;&bull;&nbsp;{secs_nm} - {secs[secs_nm]:,.0f} s ({share[secs_nm]:.1f}%)' for g in names for lab, secs_nm in g.items()
         if lab not in a.single.split(',')]
if cov: rows.append(f'Shown in this roofline: {min(cov):.1f}% of training time')   # lowest arm
print('coverage per arm (%):', cov, file=sys.stderr)
pairs = []   # arrows: (from dot name, to dot name)
for grp in a.chains.split(';'):
    labs = grp.split('|'); seq = [next((g[l] for l in labs if l in g), None) for g in names]
    seq = [x for x in seq if x]; pairs += list(zip(seq, seq[1:]))
s = s[:st] + json.dumps(obj, separators=(',', ':')) + s[end:]
leg = '<div id="panel_legend"><b>CPU time (s) and % of training time</b>' + ''.join(f'<div>{r}</div>' for r in rows) + '</div>'
s = re.sub(r'<div id="panel_legend">.*?</div></div>', lambda m: leg, s, count=1, flags=re.S)
s = re.sub(r'<div id="panel_title">.*?</div>', lambda m: f'<div id="panel_title">{a.title}</div>', s, count=1, flags=re.S)
# arrows from dot edge to dot edge, after the 800 ms zoom moves the dots and before the 4 s freeze
js = """<script>(function(){const P=%s;
function go(){const cs=[...document.querySelectorAll('circle.roofline_loop')].filter(c=>c.roofLinePoint&&c.roofLinePoint.loopData&&!c.classList.contains('no_loop_position')&&!c.classList.contains('idvc_hidden')&&getComputedStyle(c).display!=='none');
 const by={}; cs.forEach(c=>{const n=c.roofLinePoint.loopData.name; if(!by[n]||+c.getAttribute('r')>+by[n].getAttribute('r'))by[n]=c;});
 if(!P.every(p=>by[p[0]]&&by[p[1]])){setTimeout(go,200);return}
 const svg=cs[0].ownerSVGElement, ns='http://www.w3.org/2000/svg';
 const defs=document.createElementNS(ns,'defs'); defs.innerHTML='<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="#333"/></marker>'; svg.appendChild(defs);
 P.forEach(([f,t])=>{const A=by[f],B=by[t]; const x1=+A.getAttribute('cx'),y1=+A.getAttribute('cy'),x2=+B.getAttribute('cx'),y2=+B.getAttribute('cy');
  const d=Math.hypot(x2-x1,y2-y1)||1, ra=+A.getAttribute('r')+2, rb=+B.getAttribute('r')+3; const l=document.createElementNS(ns,'line');
  l.setAttribute('x1',x1+(x2-x1)*ra/d); l.setAttribute('y1',y1+(y2-y1)*ra/d); l.setAttribute('x2',x2-(x2-x1)*rb/d); l.setAttribute('y2',y2-(y2-y1)*rb/d);
  l.setAttribute('style','stroke:#333;stroke-width:1.6'); l.setAttribute('marker-end','url(#arr)'); A.parentNode.insertBefore(l,A.parentNode.firstChild);});}
addEventListener('load',()=>setTimeout(go,3000));})();</script>""" % json.dumps(pairs)
s = s.replace('</body>', js + '</body>', 1)
css = (f'#panel_legend{{font-size:{a.legend_px:g}px !important}}' if a.legend_px else '') + \
      (f'#panel_legend{{bottom:{a.legend_bottom:g}px !important}}' if a.legend_bottom else '') + \
      (f'svg text[style*="paint-order"]{{font-size:{a.label_px:g}px !important}}' if a.label_px else '')
if css: s = s.replace('</head>', f'<style>{css}</style></head>', 1)   # beats the labels' inline 12px, before they dodge
if hide:   # the base arm's --single dots when another arm draws them: hidden before the 1.5 s labels
    s = s.replace('</body>', """<script>addEventListener('load',()=>setTimeout(()=>{const H=%s;
 document.querySelectorAll('circle.roofline_loop').forEach(c=>{const d=c.roofLinePoint&&c.roofLinePoint.loopData;
  if(d&&H.includes(d.name))c.style.setProperty('display','none','important');});},1200));</script></body>""" % json.dumps(sorted(hide)), 1)
if a.size_by_time:   # after the 800 ms zoom, before the 1.5 s labels (they dodge each dot's radius)
    tmax = max(secs.values()); rad = {k: a.size_by_time * (v / tmax) ** 0.5 for k, v in secs.items()}
    s = s.replace('</body>', """<script>addEventListener('load',()=>setTimeout(()=>{const R=%s;
 document.querySelectorAll('circle.roofline_loop').forEach(c=>{const d=c.roofLinePoint&&c.roofLinePoint.loopData;
  if(d&&R[d.name]!==undefined&&!c.classList.contains('no_loop_position'))c.setAttribute('r',R[d.name]);});},1200));</script></body>"""
        % json.dumps(rad), 1)
if a.colour_by_share:   # green -> yellow at the anchor -> red, linear in RGB
    def rgb(pct):
        y = a.colour_by_share
        if pct <= y: f = pct / y; return f'rgb({round(255 * f)},{round(128 + 127 * f)},0)'
        f = min(1, (pct - y) / (100 - y)); return f'rgb(255,{round(255 * (1 - f))},0)'
    col = {k: rgb(v) for k, v in share.items()}
    s = s.replace('</body>', """<script>addEventListener('load',()=>setTimeout(()=>{const C=%s;
 document.querySelectorAll('circle.roofline_loop').forEach(c=>{const d=c.roofLinePoint&&c.roofLinePoint.loopData;
  if(d&&C[d.name]&&!c.classList.contains('no_loop_position'))c.style.setProperty('fill',C[d.name],'important');});},1200));</script></body>"""
        % json.dumps(col), 1)
open(a.dst, 'w').write(s)
