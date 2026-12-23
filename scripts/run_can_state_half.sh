#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 WANDB_MODE=offline
export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/wsl/lib
export MUJOCO_PY_FORCE_CPU=1
unset WANDB_API_KEY
OUT="$PWD"/DIdata/runs/can_state_bc_half_seed1
PY=python
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || exit 1
trap 'echo "FAILED at $stage $(date -Is)" > "$OUT/status.txt"' ERR
for group in deminf random; do
    mkdir -p "$OUT/$group"
    stage="training_$group"
    echo "$stage $(date -Is)" > "$OUT/status.txt"
    "$PY" -u scripts/train.py --config="configs/bc/can_state_half.py:$group" --path="$OUT/$group" --name=policy --include_timestamp=False --resume >> "$OUT/$group/train.log" 2>&1
    stage="evaluating_$group"
    echo "$stage $(date -Is)" > "$OUT/status.txt"
    "$PY" -u scripts/eval_can_state_bc.py --root="$OUT/$group" --episodes=50 > "$OUT/$group/eval50.log" 2>&1
done
echo "COMPLETE $(date -Is)" > "$OUT/status.txt"
