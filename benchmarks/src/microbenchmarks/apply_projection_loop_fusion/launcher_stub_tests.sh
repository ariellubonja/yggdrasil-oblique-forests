#!/usr/bin/env bash
# Mac stub tests of launch_on_box.sh: fake curl (IMDSv2), aws, sudo, tmux and stage script. Nothing touches EC2.
# Usage: launcher_stub_tests.sh <work dir>   (exit 1 if any case fails)
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
L=$PWD/benchmarks/src/microbenchmarks/apply_projection_loop_fusion/launch_on_box.sh
T=$1; rm -rf "$T"; mkdir -p "$T/stubs"
cat > "$T/stubs/curl" <<'X'
#!/bin/bash
[[ "${IMDS_FAIL:-0}" == 1 ]] && exit 22
for a in "$@"; do case "$a" in *api/token) echo TOKEN; exit 0;; *instance-id) echo i-0abc123; exit 0;;
  *placement/region) echo us-east-1; exit 0;; esac; done
exit 22
X
cat > "$T/stubs/aws" <<'X'
#!/bin/bash
echo "aws $*" >> "$CALLS"
[[ "${AWS_FAIL:-0}" == 1 ]] && { echo "An error occurred (UnauthorizedOperation)" >&2; exit 254; }
echo "${BEHAVIOR:-stop}"
X
printf '#!/bin/bash\necho "sudo $*" >> "$CALLS"\n' > "$T/stubs/sudo"
cat > "$T/stubs/tmux" <<'X'
#!/bin/bash
echo "tmux $*" >> "$CALLS"
case "$1" in has-session) exit 1;; new-session) shift 4; bash -c "$1"; exit 0;; esac
X
printf '#!/bin/bash\necho "fake stage $1"\nexit ${FAKE_RC:-0}\n' > "$T/fake_run.sh"
chmod +x "$T"/stubs/* "$T/fake_run.sh"
pass=0 fail=0
case_() {  # name expect_rc status_regex expect_shutdown env... -- args...
  local name=$1 erc=$2 ere=$3 esd=$4; shift 4
  local envs=(); while [[ "$1" != -- ]]; do envs+=("$1"); shift; done; shift
  local O=$T/out_$name; export CALLS=$T/calls_$name; : > "$CALLS"
  env PATH="$T/stubs:$PATH" OUT="$O/full" OUT_QUICK="$O/quick" LF_RUN_SCRIPT="$T/fake_run.sh" "${envs[@]}" \
    bash "$L" "$@" > "$T/console_$name.log" 2>&1
  local rc=$? st sd=0
  st=$(cat "$O/quick/RUN_STATUS.txt" "$O/full/RUN_STATUS.txt" 2>/dev/null)
  grep -q "sudo -n shutdown -h now" "$CALLS" && sd=1
  if [[ $rc == "$erc" && $sd == "$esd" ]] && { [[ -z "$ere" ]] || grep -qE "$ere" <<< "$st"; }; then
    pass=$((pass + 1)); echo "PASS $name: $(grep -E '^(exit_code|shutdown)' <<< "$st" | tr '\n' ' ')"
  else
    fail=$((fail + 1)); echo "FAIL $name: rc=$rc shutdown=$sd status: $(tr '\n' ' ' <<< "$st")"
  fi
}
case_ ok_stop 0 "shutdown: yes" 1 FAKE_RC=0 BEHAVIOR=stop -- quick
case_ preflight_fail_stop 0 "exit_code: 3" 1 FAKE_RC=3 BEHAVIOR=stop -- quick
case_ build_fail_all 0 "exit_code: 1" 1 FAKE_RC=1 BEHAVIOR=stop -- all
case_ gate_fail_exit4 0 "exit_code: 4" 1 FAKE_RC=4 BEHAVIOR=stop -- quick
case_ behavior_terminate 0 "shutdown: NOT done" 0 BEHAVIOR=terminate -- quick
case_ aws_fails 0 "shutdown: NOT done" 0 AWS_FAIL=1 -- all
case_ imds_fails 0 "imds: instance id or region unavailable" 0 IMDS_FAIL=1 -- quick
case_ no_shutdown 0 "shutdown: skipped" 0 BEHAVIOR=stop -- quick --no_shutdown
case_ bad_arg 2 "" 0 -- quick --shutdown_maybe
case_ bad_stage 2 "" 0 -- frobnicate
case_ tmp_out 2 "" 0 OUT_QUICK=/tmp/x -- quick
case_ stop_checked_match 0 "checked by the operator" 1 AWS_FAIL=1 -- quick --stop_checked=i-0abc123
case_ stop_checked_wrong_id 0 "does not match this instance" 0 AWS_FAIL=1 -- quick --stop_checked=i-0zzz999
case_ stop_checked_conflict 2 "" 0 -- quick --no_shutdown --stop_checked=i-0abc123
echo "launcher stub tests: $pass passed, $fail failed"
((fail == 0))
