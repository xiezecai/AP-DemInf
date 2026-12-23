#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2
export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/wsl/lib
export MUJOCO_PY_FORCE_CPU=1
OUT="$PWD"/DIdata/runs/can_state_bc_eval200_seed1
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || exit 1
stage=starting
trap 'echo "FAILED $stage $(date -Is)" > "$OUT/status.txt"' ERR
for group in full deminf random; do
    if [ "$group" = full ]; then
        ROOT=DIdata/runs/can_state_bc_full_seed1
    else
        ROOT=DIdata/runs/can_state_bc_half_seed1/$group
    fi
    stage="evaluating_$group"
    echo "$stage $(date -Is)" > "$OUT/status.txt"
    python -u scripts/eval_can_state_bc.py --root="$ROOT" --episodes=200 --output="$OUT/$group.json" > "$OUT/$group.log" 2>&1
done
echo "COMPLETE $(date -Is)" > "$OUT/status.txt"
