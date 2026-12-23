#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="$PWD"/DIdata/runs/can_predictive_seed1
PY=python
export PYTHONPATH=. JAX_PLATFORMS=cpu TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock 9
grep -q '^COMPLETE' "$OUT/status.txt"
"$PY" scripts/summarize_can_predictive.py
"$PY" -u scripts/probe_can_predictive.py
