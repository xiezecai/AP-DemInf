#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 OPENBLAS_NUM_THREADS=1
OUT="$PWD"/DIdata/runs/coverage_selection_seed1
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"; flock -n 9 || exit 1
stage=starting
trap 'echo "FAILED $stage $(date -Is)" > "$OUT/status.txt"' ERR
for task in can square; do
 stage=$task; echo "$stage $(date -Is)" > "$OUT/status.txt"
 python -u scripts/coverage_selection.py --task="$task" > "$OUT/$task.log" 2>&1
done
echo "COMPLETE $(date -Is)" > "$OUT/status.txt"
