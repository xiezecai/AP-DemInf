#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2
export WANDB_MODE=offline
unset WANDB_API_KEY
PYTHON=python
OUT="$PWD"/DIdata/runs/can_image_paper_seed1
mkdir -p "$OUT"
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || exit 1
stage=starting
report() { printf '%s UTC: %s\n' "$(date -u '+%F %T')" "$stage" > "$OUT/status.txt"; }
trap 'stage="FAILED during $stage; inspect logs before restarting"; report' ERR
# The action model is cheap; finish it first, then the image model.
for pair in a:action s:observation; do
    kind=${pair%:*}
    name=${pair#*:}
    if [ ! -d "$OUT/$name/100000" ]; then
        stage="training_$name"
        report
        "$PYTHON" -u scripts/train.py --config="configs/quality/vae_can_image_paper.py:$kind,1" \
            --path="$OUT" --name="$name" --include_timestamp=False --resume \
            >> "$OUT/$name.log" 2>&1
    fi
done
stage=scoring_full_dataset_ksg
report
"$PYTHON" -u scripts/score_can_image_local.py --estimator=ksg --seed=1 --full_dataset \
    --obs_ckpt="$OUT/observation/100000" --action_ckpt="$OUT/action/100000" \
    --batch_size=1024 --path="$OUT/scores" > "$OUT/scoring.log" 2>&1
"$PYTHON" scripts/summarize_can_image_paper.py > "$OUT/summary.log" 2>&1
stage=COMPLETE
report
