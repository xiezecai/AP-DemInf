#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 WANDB_MODE=offline
export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/wsl/lib MUJOCO_PY_FORCE_CPU=1
unset WANDB_API_KEY
OUT="$PWD"/DIdata/runs/square_state_seed1
PY=python
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || exit 1
stage=starting
trap 'echo "FAILED $stage $(date -Is)" > "$OUT/status.txt"' ERR
report() { echo "$stage $(date -Is)" > "$OUT/status.txt"; }
for kind in s a; do
 stage=vae_$kind; report
 "$PY" -u scripts/train.py --config="configs/quality/vae_square_local.py:$kind,1" --path="$OUT" --name="vae_$kind" --include_timestamp=False --resume >> "$OUT/vae_$kind.log" 2>&1
done
stage=scoring; report
"$PY" -u scripts/quality/estimate_quality.py --estimator=ksg --seed=1 --full_dataset --batch_size=1024 --obs_ckpt="$OUT/vae_s/50000" --action_ckpt="$OUT/vae_a/50000" --path="$OUT/scores" > "$OUT/scoring.log" 2>&1
"$PY" scripts/select_square_half.py > "$OUT/selection.log" 2>&1
for group in full deminf random; do
 mkdir -p "$OUT/$group"
 cfg="configs/bc/square_state_half.py:$group"
 if [ "$group" = full ]; then cfg=configs/bc/square_state_full.py:1; fi
 stage=training_$group; report
 "$PY" -u scripts/train.py --config="$cfg" --path="$OUT/$group" --name=policy --include_timestamp=False --resume >> "$OUT/$group/train.log" 2>&1
 stage=evaluating_$group; report
 "$PY" -u scripts/eval_square_state_bc.py --task=square --root="$OUT/$group" --episodes=200 > "$OUT/$group/eval200.log" 2>&1
done
stage=COMPLETE; report
