#!/usr/bin/env bash
# Claude Code PreToolUse(Bash) hook: before a paper generator runs or the Overleaf clone is pushed, run the output gate.
# Exit 2 blocks the tool call and shows stderr to the agent. Wired by .claude/settings.json (inactive until added).
set -uo pipefail
CMD=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("command",""))')
REPO=$(cd "$(dirname "$0")/../.." && pwd)
GATE=$REPO/benchmarks/src/distributed_spo_gbt/params/output_gate.py
# Trigger: an Overleaf push, or a .py in the command that the gate counts as a paper generator (any dir, any name).
PYS=$(grep -oE '[^ "=;|&()]+\.py' <<<"$CMD" | sed "s#^\([^/]\)#$REPO/\1#" | sort -u)
if ! grep -qE 'overleaf-[0-9a-f]+.*git( -C [^ ]+)? push|git -C [^ ]*overleaf[^ ]* push' <<<"$CMD"; then
  # shellcheck disable=SC2086
  [ -n "$PYS" ] && python3 "$GATE" is-generator $PYS || exit 0
fi
ROOT=${OUTPUT_GATE_ROOT:-$REPO}  # scanned tree; the gate code and baseline stay this checkout's
OUT=$(python3 "$GATE" --root "$ROOT" 2>&1) && exit 0
echo "$OUT" | grep -E '^(GATE|FAIL)' >&2
echo "output gate failed: fix the inputs (experiments go in an appendix-tier float: transforms.py or their own suite) before writing or pushing paper numbers" >&2
exit 2
