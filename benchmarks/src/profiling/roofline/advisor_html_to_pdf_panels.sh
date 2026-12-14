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
    ${PANEL_ARGS:-} --xmin "${XMIN:--2}" --xmax "${XMAX:-1.3}" --ymin "${YMIN:--1}" --ymax "${YMAX:-4}"
  "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --window-size=$W,$H --virtual-time-budget=10000 \
    --print-to-pdf="$TMP/p$i.pdf" "file://$TMP/p$i.html" >/dev/null 2>&1
  panels+=("$TMP/p$i.pdf")
done
pdfjam --quiet --nup ${#panels[@]}x1 --noautoscale false --papersize "{$((W*${#panels[@]}))px,${H}px}" "${panels[@]}" -o "$TMP/all.pdf"
pdfcrop --margins 4 "$TMP/all.pdf" "$OUT" >/dev/null
rm -rf "$TMP"; echo "wrote $OUT"
