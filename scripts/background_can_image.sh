#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
ROOT=DIdata
PYTHON=python
STATUS="$ROOT/image-background-status.txt"
exec 9>"$ROOT/image-background.lock"
flock -n 9 || exit 1
stage=starting
report() { printf '%s UTC: %s\n' "$(date -u '+%F %T')" "$stage" > "$STATUS"; }
trap 'stage="FAILED during $stage; inspect image-background.log and stage logs"; report' ERR
stage=downloading_images
report
"$PYTHON" -u scripts/download_robomimic_images.py >> "$ROOT/image-downloads.log" 2>&1 &
download_pid=$!
while [ "$(stat -c %s "$ROOT/can/mh/image.hdf5" 2>/dev/null || echo 0)" != 5426502864 ]; do
    if ! kill -0 "$download_pid" 2>/dev/null; then
        wait "$download_pid"
        echo 'Downloader ended before verified Can file was ready' >&2
        false
    fi
    sleep 20
done
stage=converting_can_images
report
"$PYTHON" -u scripts/build_robomimic_image.py --task can > "$ROOT/can-image-convert.log" 2>&1
stage=training_and_scoring_can_images
report
bash scripts/run_can_image_local.sh
stage=can_experiment_finished_waiting_for_square_download
report
wait "$download_pid"
stage=COMPLETE_can_image_1000_step_pipeline_and_both_downloads
report
