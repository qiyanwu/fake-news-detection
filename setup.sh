#!/usr/bin/env bash
# Usage: ./setup.sh [data_dir] [--with-embeddings]
set -euo pipefail
cd "$(dirname "$0")"
DATA_DIR=""; EMB=0
for a in "$@"; do case "$a" in --with-embeddings) EMB=1;; *) DATA_DIR="$a";; esac; done

PY=""
for c in python3.12 python3.11 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys;sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)" 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "No Python 3.10-3.12 found. Install it (this script never installs software) and re-run."; exit 1
fi
echo "Using $PY"
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
[ "$EMB" = 1 ] && .venv/bin/python -m pip install -r requirements-embeddings.txt
mkdir -p data/raw
for f in Fake.csv True.csv; do
  if [ ! -f "data/raw/$f" ]; then
    if [ -n "$DATA_DIR" ] && [ -f "$DATA_DIR/$f" ]; then cp "$DATA_DIR/$f" "data/raw/$f"
    else echo "Missing $f. Pass the data folder: ./setup.sh <dir>, or copy to data/raw."; exit 1; fi
  fi
done
.venv/bin/python -c "import pandas, numpy, scipy, sklearn, ftfy, matplotlib, joblib; print('imports ok')"
.venv/bin/python -m pytest -q
echo "Setup complete. Next: ./run.sh   (or ./run.sh --quick)"
