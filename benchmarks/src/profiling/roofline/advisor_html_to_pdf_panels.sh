#!/usr/bin/env bash
# Vector PDF figure from Advisor's own roofline HTML reports: same axes, viewer controls hidden, panels side by side.
# Usage: advisor_html_to_pdf_panels.sh out.pdf "Title 1=report1.html" "Title 2=report2.html" ...
# Env: XMIN XMAX YMIN YMAX (log10 bounds, shared by every panel), W H (panel size in px).
set -euo pipefail
OUT=$1; shift
export PATH=/Library/TeX/texbin:$PATH
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
HERE=$(cd "$(dirname "$0")" && pwd); TMP=$(mktemp -d); W=${W:-640}; H=${H:-600}
i=0; panels=()
for spec in "$@"; do
  title=${spec%%=*}; src=${spec#*=}; i=$((i+1))
  python3 "$HERE/advisor_html_panel.py" "$src" "$TMP/p$i.html" --title "$title" --w "$W" --h "$H" \
    ${PANEL_ARGS:-} --xmin "${XMIN:--2}" --xmax "${XMAX:-1.45}" --ymin "${YMIN:-0}" --ymax "${YMAX:-3.9}"
done
# MERGE="Arm 1,Arm 2,...": one panel, every arm's dots on panel 1's chart (advisor_html_merge_panels.py)
# MERGE_DOT_NAMES=",Arm 2 dot,...": dot label per arm (empty = kernel name). MERGE_TITLE, MERGE_ARGS (e.g. --chains)
if [ -n "${MERGE:-}" ]; then
  python3 "$HERE/advisor_html_merge_panels.py" "$TMP/m.html" $(for k in $(seq 1 $i); do echo "$TMP/p$k.html"; done) --title "${MERGE_TITLE:-}" --arm-names "$MERGE" --dot-names "${MERGE_DOT_NAMES:-}" \
    ${MERGE_ARGS:-}
  mv "$TMP/m.html" "$TMP/p1.html"; i=1
fi
for i in $(seq 1 $i); do
  # render on screen, save the frozen DOM (scripts removed by the page), print that copy: print layout cannot redraw it
  { echo '<!DOCTYPE html>'; "$CHROME" --headless=new --disable-gpu --hide-scrollbars --window-size=$W,$H \
      --virtual-time-budget=10000 --dump-dom "file://$TMP/p$i.html" 2>/dev/null; } > "$TMP/s$i.html"
  grep -q 'data-frozen="1"' "$TMP/s$i.html" || { echo "panel $i did not freeze" >&2; exit 1; }
  # icons inline as data:image/svg+xml URLs carry their own <style>: URL-encode <> so they cannot close the stylesheet
  python3 -c "import re,sys; p=sys.argv[1]; s=open(p).read(); open(p,'w').write(re.sub(r'(data:image/svg\+xml;utf8,)(.*?)(\"\))', lambda m: m.group(1)+m.group(2).replace('<','%3C').replace('>','%3E')+m.group(3), s, flags=re.S))" "$TMP/s$i.html"
  "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --window-size=$W,$H \
    --print-to-pdf="$TMP/p$i.pdf" "file://$TMP/s$i.html" >/dev/null 2>&1
  panels+=("$TMP/p$i.pdf")
done
pdfjam --quiet --nup ${#panels[@]}x1 --noautoscale false --papersize "{$((W*${#panels[@]}))px,${H}px}" "${panels[@]}" -o "$TMP/all.pdf"
pdfcrop --margins 4 "$TMP/all.pdf" "$OUT" >/dev/null
rm -rf "$TMP"; echo "wrote $OUT"
