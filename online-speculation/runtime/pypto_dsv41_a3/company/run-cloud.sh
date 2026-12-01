#!/usr/bin/env bash
set -eo pipefail

export CHECKPOINT="${CHECKPOINT:-/home/work/models/DeepSeek-V4.1-Flash-w8a8}"
export HEAD_DIR="${HEAD_DIR:-/tmp/orthrus-head-k16}"
export CACHE_DIR="${CACHE_DIR:-/tmp/orthrus-cache}"
export PYTHONUNBUFFERED=1
: "${TASK_DEVICE:=${DEVICES:-}}"
: "${TASK_DEVICE:?Pass the 16 allocated IDs via TASK_DEVICE or DEVICES}"
export TASK_DEVICE

if [[ ! -r "$CHECKPOINT/config.json" ]]; then
    echo "CHECKPOINT_NOT_FOUND: $CHECKPOINT/config.json" >&2
    exit 1
fi

source /opt/pypto/bin/pypto-activate.sh
printf 'Checkpoint: %s\nDevices: %s\n' "$CHECKPOINT" "$TASK_DEVICE"
if [[ ! -r "$HEAD_DIR/manifest.json" ]]; then
    printf 'Initializing K16 head: %s\n' "$HEAD_DIR"
    /opt/pypto/venv/bin/python \
        -m models.deepseek_v4_1_flash_a3.orthrus_draft.initialize \
        --checkpoint "$CHECKPOINT" --output "$HEAD_DIR" --mask-token-id 128803 --block 16
fi
echo 'Starting Orthrus Serving'
exec bash /opt/orthrus/start-serving.sh "$@"
