#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo 'Usage: preflight.sh IMAGE CHECKPOINT OUTPUT_DIRECTORY [INITIALIZED_HEAD]' >&2
    exit 2
fi
image="$1"
checkpoint="$(cd "$2" && pwd)"
test -r "$checkpoint/config.json"
mkdir -p "$3"
output="$(cd "$3" && pwd)"

head=/preflight/head
head_mount=()
if [[ $# -eq 4 ]]; then
    existing_head="$(cd "$4" && pwd)"
    test -r "$existing_head/manifest.json"
    head=/head
    head_mount=(-v "$existing_head:$head:ro")
fi

docker run --rm --network none --shm-size=16g \
    -e DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e CHECKPOINT=/model -e HEAD_DIR="$head" -e CACHE_DIR=/preflight/cache \
    -v "$checkpoint:/model:ro" -v "$output:/preflight" "${head_mount[@]}" \
    "$image" bash /opt/orthrus/run-cloud.sh --prepare-only \
    2>&1 | tee "$output/preflight.log"
