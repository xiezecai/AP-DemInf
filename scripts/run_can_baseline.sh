#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2
PYTHON=python
OUT="$PWD"/DIdata/runs/can_baseline
for pair in s:state a:action; do
    kind=${pair%:*}
    name=${pair#*:}
    if [ ! -d "$OUT/$name/50000" ]; then
        "$PYTHON" scripts/train.py --config="configs/quality/vae_can_local.py:$kind,1" \
            --path="$OUT" --name="$name" --include_timestamp=False \
            > "DIdata/can-$name-train.log" 2>&1
    fi
done
"$PYTHON" scripts/quality/estimate_quality.py --estimator=ksg \
    --obs_ckpt="$OUT/state/50000" --action_ckpt="$OUT/action/50000" \
    --batch_size=1024 --path="$OUT/scores" \
    > DIdata/can-ksg.log 2>&1
