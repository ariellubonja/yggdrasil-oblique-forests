#!/usr/bin/env bash
# Claude Code PreToolUse(Bash) hook: before a paper generator runs or the Overleaf clone is pushed, run the output gate.
# Exit 2 blocks the tool call and shows stderr to the agent. Wired by .claude/settings.json (inactive until added).
set -uo pipefail
CMD=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("command",""))')
if ! grep -qE 'paper/(tables|figures)/make_[a-z0-9_]+\.py|overleaf-[0-9a-f]+.*git( -C [^ ]+)? push|git -C [^ ]*overleaf[^ ]* push' <<<"$CMD"; then
  exit 0
fi
REPO=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=${OUTPUT_GATE_ROOT:-$REPO}  # scanned tree; the gate code and baseline stay this checkout's
OUT=$(python3 "$REPO/benchmarks/src/distributed_spo_gbt/params/output_gate.py" --root "$ROOT" 2>&1) && exit 0
echo "$OUT" | grep -E '^(GATE|FAIL)' >&2
echo "output gate failed: fix the inputs (or stamp the run off-paper) before writing or pushing paper numbers" >&2
exit 2
