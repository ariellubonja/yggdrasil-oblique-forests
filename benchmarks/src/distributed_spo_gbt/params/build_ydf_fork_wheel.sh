#!/bin/bash
# Builds the ydf Python wheel from THIS checkout with the port's own tools, then writes <wheel>.fork_build.json
# (commit, dirty flag, wheel + .so sha256) that ydf_runner.provenance() needs to call an install a fork build.
# Usage: build_ydf_fork_wheel.sh [--out DIR] [--python PY] [--install PY_TO_INSTALL_INTO]   Linux only.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
COMMIT=$(git -C "$REPO" rev-parse HEAD)
DIRTY_PATHS=$(git -C "$REPO" status --porcelain | cut -c4-)
DIRTY=0; [ -n "$DIRTY_PATHS" ] && DIRTY=1
OUT=""; PY=python3; INSTALL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    --install) INSTALL=$2; shift 2 ;;
    *) echo "build_ydf_fork_wheel.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ "$(uname -s)" = Linux ] || { echo "build_ydf_fork_wheel.sh: Linux only (the port's linux tools)" >&2; exit 2; }
SUFFIX=$([ $DIRTY = 1 ] && echo -dirty || true)
OUT=${OUT:-$REPO/ariel_notes/ydf_fork_wheels/${COMMIT:0:12}$SUFFIX-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
[ -z "$(ls -A "$OUT")" ] || { echo "build_ydf_fork_wheel.sh: $OUT is not empty" >&2; exit 2; }
[ $DIRTY = 1 ] && echo "WARN build_ydf_fork_wheel.sh: dirty checkout, the record lists the paths:" >&2 \
  && echo "$DIRTY_PATHS" >&2
echo "building ydf from $REPO @ ${COMMIT:0:12}$SUFFIX into $OUT"

# Same steps as the port's tools/package_linux.sh minus test_package(), which pip-downloads the PyPI ydf
# and force-reinstalls into the active env. MODULE.bazel's local_path_override builds this checkout's C++.
cd "$REPO/yggdrasil_decision_forests/port/python"
"$PY" -m venv "$OUT/build_venv"
. "$OUT/build_venv/bin/activate"
python -m pip install -q -U pip build auditwheel==6.0.0
RUN_TESTS=0 CC=${CC:-gcc} ./tools/build_test_linux.sh
python tools/collect_pip_files.py
(cd tmp_package && python -m build --wheel)
python -m auditwheel repair --plat "manylinux_2_28_$(uname -m)" -w "$OUT" tmp_package/dist/ydf-*-linux_*.whl
deactivate
rm -rf "$OUT/build_venv"

for w in "$OUT"/ydf-*.whl; do
  # shellcheck disable=SC2086
  python3 "$HERE/ydf_runner.py" record "$w" "$COMMIT" "$DIRTY" $DIRTY_PATHS
done
if [ -n "$INSTALL" ]; then
  "$INSTALL" -m pip install --force-reinstall "$OUT"/ydf-*.whl
  YDF_FORK_RECORDS=$OUT "$INSTALL" "$HERE/ydf_runner.py" provenance  # runs outside the default dir need YDF_FORK_RECORDS
fi
