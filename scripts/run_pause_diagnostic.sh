#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2
OUT="$PWD"/DIdata/runs/pause_diagnostic_seed1
PY=python
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || exit 1
stage=starting
trap 'echo "FAILED $stage $(date -Is)" > "$OUT/status.txt"' ERR
for task in can square; do
 mkdir -p "$OUT/$task"
 if [ "$task" = can ]; then
  OBS=DIdata/runs/can_baseline/state/50000
  ACT=DIdata/runs/can_baseline/action/50000
 else
  OBS=DIdata/runs/square_state_seed1/vae_s/50000
  ACT=DIdata/runs/square_state_seed1/vae_a/50000
 fi
 stage=export_$task; echo "$stage $(date -Is)" > "$OUT/status.txt"
 FRAME_OUTPUT="$OUT/$task/frames.npz" "$PY" -u scripts/pause_score_export.py --estimator=ksg --seed=1 --full_dataset --batch_size=1024 --obs_ckpt="$OBS" --action_ckpt="$ACT" --path="$OUT/$task" > "$OUT/$task/export.log" 2>&1
done
stage=diagnostics; echo "$stage $(date -Is)" > "$OUT/status.txt"
"$PY" scripts/pause_diagnose.py > "$OUT/diagnostics.log" 2>&1
echo "COMPLETE $(date -Is)" > "$OUT/status.txt"
