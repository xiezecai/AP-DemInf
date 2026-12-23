#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=. JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 OPENBLAS_NUM_THREADS=1 WANDB_MODE=offline LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-} MUJOCO_PY_FORCE_CPU=1 MPLBACKEND=Agg
unset WANDB_API_KEY
out=DIdata/runs/ap_suite_v3
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/lock"
flock -n 9 || exit 1
echo $$ > "$out/queue.pid"
date -Is
exec python -u scripts/ap_v3.py
