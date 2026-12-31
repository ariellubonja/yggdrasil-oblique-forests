#!/usr/bin/env bash
# get_data.sh <dataset...>: official downloads into the worktree's benchmarks/data, side by side, then sha256 against the recorded files.
set -uo pipefail
RD=~/tau_depth; WT=~/wt/tau_depth; MAIN=~/yggdrasil-oblique-forests; source $RD/cells.sh; cd $WT; DATA=$WT/benchmarks/data; DL=$RD/dl; mkdir -p $DL
command -v unzip >/dev/null || sudo apt-get install -y -qq unzip
export PATH=$HOME/.local/bin:$PATH; command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
PY=$RD/venv/bin/python; [ -x $PY ] || { uv venv -q --python 3.12 $RD/venv && uv pip install -q --python $PY pandas numpy pyarrow certifi; }
uci() { # <NAME> <id> <features>: same steps as setup_fresh_box.sh uci_dataset
  local n=$1 lc=${1,,}; curl -fsSL -o $DL/$lc.zip https://archive.ics.uci.edu/static/public/$2/$lc.zip && unzip -qo $DL/$lc.zip -d $DL/$lc &&
  { printf 'class'; seq -f ',feature%.0f' 1 $3 | tr -d '\n'; echo; gunzip -c $DL/$lc/$n.csv.gz; } > $DATA/${n}_with_header.csv; }
one() { local ds=$1 f=${CSV[$1]}
  if [ ! -e $f ]; then
    if [ -r $MAIN/$f ]; then mkdir -p $(dirname $f); ln -s $MAIN/$f $f
    else case $ds in higgs) uci HIGGS 280 28;; susy) uci SUSY 279 18;; epsilon) $PY benchmarks/data/download_epsilon.py;;
      youtube8m) $PY benchmarks/data/download_youtube8m.py --partitions train;; esac > $RD/dl_$ds.log 2>&1 || { echo "DATA_FAIL $ds download"; tail -2 $RD/dl_$ds.log; [ ! -e $f ] || mv $f $f.bad; return 1; }; fi
  fi
  [ "$(sha256sum $f | cut -d' ' -f1)" = ${SHA[$ds]} ] && echo "data ok $ds" || { echo "DATA_FAIL $ds sha256"; [ -L $f ] || mv $f $f.bad; return 1; }; }
pids=(); for ds in "$@"; do one $ds & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc
