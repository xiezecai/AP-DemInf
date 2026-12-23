#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 OPENBLAS_NUM_THREADS=1 WANDB_MODE=offline
export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/wsl/lib MUJOCO_PY_FORCE_CPU=1
unset WANDB_API_KEY
OUT="$PWD"/DIdata/runs/can_predictive_seed1
PY=python
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"; flock -n 9 || exit 1
stage=starting
trap 'echo "FAILED $stage $(date -Is)" > "$OUT/status.txt"' ERR
report() { echo "$stage $(date -Is)" > "$OUT/status.txt"; }
BASE="$PWD"/DIdata/runs/can_temporal_seed1
for group in aux12 wide24; do
 stage=vae_$group;report
 "$PY" -u scripts/train.py --config="configs/quality/vae_predictive.py:$group" --path="$OUT" --name="vae_$group" --include_timestamp=False --resume >> "$OUT/vae_$group.log" 2>&1
 mkdir -p "$OUT/$group"
 stage=scoring_$group;report
 TEMPORAL_H=4 TEMPORAL_K=1 "$PY" -u scripts/score_can_temporal.py --estimator=ksg --seed=1 --full_dataset --batch_size=1024 --obs_ckpt="$OUT/vae_$group/50000" --action_ckpt="$BASE/vae_a1/50000" --path="$OUT/$group/scores" > "$OUT/$group/scoring.log" 2>&1
 "$PY" scripts/select_can_predictive.py "$group" > "$OUT/$group/selection.log" 2>&1
done
for group in aux12 wide24; do
 stage=training_$group;report
 "$PY" -u scripts/train.py --config="configs/bc/can_predictive_filter.py:$group" --path="$OUT/$group" --name=policy --include_timestamp=False --resume >> "$OUT/$group/train.log" 2>&1
 stage=evaluating_$group;report
 "$PY" -u scripts/eval_can_temporal.py --root="$OUT/$group" --episodes=200 > "$OUT/$group/eval200.log" 2>&1
done
stage=COMPLETE;report
