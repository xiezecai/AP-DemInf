#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 WANDB_MODE=offline
unset WANDB_API_KEY
OUT="$PWD"/DIdata/runs/can_state_bc_full_seed1
mkdir -p "$OUT"
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || exit 1
trap 'echo "FAILED $(date -Is)" > "$OUT/status.txt"' ERR
echo "TRAINING $(date -Is)" > "$OUT/status.txt"
python -u scripts/train.py --config=configs/bc/can_state_full.py:1 --path="$OUT" --name=policy --include_timestamp=False --resume >> "$OUT/train.log" 2>&1
echo "TRAINING_COMPLETE; rollout not run (simulator dependencies missing) $(date -Is)" > "$OUT/status.txt"
