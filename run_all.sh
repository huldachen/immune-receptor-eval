#!/usr/bin/env bash
# Reproduce every number and figure in the README. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"
VDJDB_DIR="${VDJDB_DIR:-/tmp/vdjdb}"
export VDJDB_DIR

echo "== dependencies =="
python3 -c "import importlib.util,subprocess,sys
need={'pandas':'pandas','numpy':'numpy','scipy':'scipy','sklearn':'scikit-learn',
      'Levenshtein':'python-Levenshtein','matplotlib':'matplotlib'}
miss=[p for m,p in need.items() if importlib.util.find_spec(m) is None]
print('installing:',*miss) if miss else print('all present')
miss and subprocess.check_call([sys.executable,'-m','pip','install','-q',*miss])"

echo; echo "== VDJdb (public, ~54 MB; pinned by commit below) =="
if [ -d "$VDJDB_DIR/chunks" ]; then echo "present at $VDJDB_DIR"
else git clone --depth 1 https://github.com/antigenomics/vdjdb-db.git "$VDJDB_DIR"; fi
echo "vdjdb commit: $(git -C "$VDJDB_DIR" rev-parse --short HEAD)"

echo; echo "== 1. TCR association statistics (model-free) =="
python3 src/bridge_confound.py

echo; echo "== 2. TCR peptide-blind baseline classifier + controls =="
RUN_DIR=results python3 src/peptide_blind_baseline.py

echo; echo "== 3. figures =="
python3 src/make_figure_a.py && python3 src/make_figure_b.py
echo; echo "done."
