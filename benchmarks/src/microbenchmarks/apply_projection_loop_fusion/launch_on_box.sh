#!/usr/bin/env bash
# Sleep-safe launcher (run ON the box): runs one stage of run_loop_fusion_microbench.sh in a detached tmux session,
# writes RUN_STATUS.txt with the exit code, then shuts the box down if its shutdown behavior is "stop".
# Usage: launch_on_box.sh <stage> [--no_shutdown] [--stop_checked=<instance-id>]   (stage: quick | all | ... | s3)
# --stop_checked: the operator checked from outside that this instance shuts down to "stop" (box has no IAM role)
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 2
P=benchmarks/src/microbenchmarks/apply_projection_loop_fusion
ROOT=benchmarks/results/runtime/apply_projection_loop_fusion
RUN=${LF_RUN_SCRIPT:-$P/run_loop_fusion_microbench.sh}  # LF_RUN_SCRIPT: test hook only (Mac stub tests)
STAGES=" quick all build preflight s0 exitcheck s1 s2a s2b s2r s3 "

usage() { echo "usage: $0 <stage> [--no_shutdown] [--stop_checked=<instance-id>]   stages:$STAGES" >&2; exit 2; }
mode=launch
if [[ "${1:-}" == __run ]]; then mode=run; shift; fi
stage=${1:-}; shift || true
[[ -n "$stage" && "$STAGES" == *" $stage "* ]] || usage
no_shutdown=0; stop_checked=""
for a in "$@"; do
  case "$a" in
    --no_shutdown) no_shutdown=1 ;;
    --stop_checked=i-*) stop_checked=${a#--stop_checked=} ;;
    *) echo "unknown argument: $a" >&2; usage ;;
  esac
done
((no_shutdown == 1)) && [[ -n "$stop_checked" ]] && { echo "--no_shutdown and --stop_checked conflict" >&2; exit 2; }
if [[ "$stage" == quick ]]; then
  OUTDIR=${OUT_QUICK:-$ROOT/first_look_m7i_spo_rf_sqrtF_higgs_youtube8m_levelB_t48}
else
  OUTDIR=${OUT:-$ROOT/microbench_m7i_spo_rf_sqrtF_four_datasets}
fi
case "$OUTDIR" in /tmp/*) echo "outputs must not be under /tmp: $OUTDIR" >&2; exit 2;; esac
STATUS="$OUTDIR/RUN_STATUS.txt"

# Instance id and region from IMDSv2. Echoes "id region", nothing on failure.
imds() {
  local tok
  tok=$(curl -sf -m 5 -X PUT http://169.254.169.254/latest/api/token \
        -H "X-aws-ec2-metadata-token-ttl-seconds: 300") || return 1
  local id region
  id=$(curl -sf -m 5 -H "X-aws-ec2-metadata-token: $tok" http://169.254.169.254/latest/meta-data/instance-id) || return 1
  region=$(curl -sf -m 5 -H "X-aws-ec2-metadata-token: $tok" \
           http://169.254.169.254/latest/meta-data/placement/region) || return 1
  [[ -n "$id" && -n "$region" ]] && echo "$id $region"
}

finish() {  # writes the status, then shuts down only if the box stops (never terminates) on shutdown
  local rc=$1 start=$2
  {
    echo "stage: $stage"
    echo "exit_code: $rc"
    echo "start_utc: $start"
    echo "end_utc: $(date -u +%FT%TZ)"
    echo "log: $LOG"
  } > "$STATUS"
  if ((no_shutdown == 1)); then echo "shutdown: skipped (--no_shutdown)" >> "$STATUS"; return; fi
  local meta behavior=""
  if meta=$(imds) && [[ -n "$stop_checked" ]]; then
    if [[ "$stop_checked" == "${meta% *}" ]]; then behavior=stop; echo "shutdown behavior: stop, checked by the operator (--stop_checked)" >> "$STATUS"
    else echo "--stop_checked=$stop_checked does not match this instance ${meta% *}" >> "$STATUS"; fi
  elif [[ -n "${meta:-}" ]]; then
    behavior=$(aws ec2 describe-instance-attribute --instance-id "${meta% *}" --region "${meta#* }" \
      --attribute instanceInitiatedShutdownBehavior --query 'InstanceInitiatedShutdownBehavior.Value' \
      --output text 2>>"$STATUS") || behavior=""
  else
    echo "imds: instance id or region unavailable" >> "$STATUS"
  fi
  if [[ "$behavior" == stop ]]; then
    echo "shutdown: yes (instance ${meta% *}, shutdown behavior stop)" >> "$STATUS"
    sync
    sudo -n shutdown -h now || echo "shutdown: FAILED (sudo shutdown refused). The box is still running" >> "$STATUS"
  else
    echo "shutdown: NOT done. Shutdown behavior is '${behavior:-unknown}' (need 'stop') or the check failed." \
      "The box is still running: stop it by hand" >> "$STATUS"
  fi
}

if [[ $mode == launch ]]; then
  command -v tmux >/dev/null || { echo "tmux not installed" >&2; exit 2; }
  sess="lf_$stage"
  tmux has-session -t "$sess" 2>/dev/null && { echo "tmux session $sess already running" >&2; exit 2; }
  mkdir -p "$OUTDIR/logs"
  envf="$OUTDIR/logs/launch_env_$stage.sh"  # the run sees the caller's settings, not the tmux server's
  : > "$envf"
  for v in OUT OUT_QUICK WORK DATASETS NPROC PY LF_RUN_SCRIPT; do
    [[ -n "${!v:-}" ]] && printf 'export %s=%q\n' "$v" "${!v}" >> "$envf"
  done
  args=(__run "$stage"); ((no_shutdown == 1)) && args+=(--no_shutdown); [[ -n "$stop_checked" ]] && args+=("--stop_checked=$stop_checked")
  tmux new-session -d -s "$sess" "cd '$PWD' && source '$envf' && bash '$P/launch_on_box.sh' ${args[*]}"
  echo "started tmux session $sess. Status: $STATUS. Attach: tmux attach -t $sess"
  exit 0
fi

mkdir -p "$OUTDIR/logs"
start=$(date -u +%FT%TZ)
LOG="$OUTDIR/logs/launch_${stage}_$(date -u +%Y%m%dT%H%M%SZ).log"
rm -f "$STATUS"
bash "$RUN" "$stage" > "$LOG" 2>&1
rc=$?
finish "$rc" "$start"
exit "$rc"
