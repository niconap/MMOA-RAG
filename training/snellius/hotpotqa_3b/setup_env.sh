#!/usr/bin/env bash
set -euo pipefail
# Run on Snellius from the shared project directory, before submitting GPU jobs.
export VENV="${VENV:-$PWD/.venv-snellius}"
if [ ! -x "$VENV/bin/python" ]; then
  if command -v conda >/dev/null 2>&1; then
    conda create -y -p "$PWD/.snellius-python" python=3.10 pip
    "$PWD/.snellius-python/bin/python" -m venv "$VENV"
  else
    python3 - <<'PY'
import sys
if not (3,10) <= sys.version_info[:2] <= (3,12):
    raise SystemExit('Load a Python 3.10-3.12 module (module spider Python), or activate conda, then rerun setup_env.sh.')
PY
    python3 -m venv "$VENV"
  fi
fi
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
"$VENV/bin/python" -m pip install -r training/snellius/hotpotqa_3b/requirements.txt
"$VENV/bin/python" -m pip check
