#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$here/pins.sh"

check_runtime() {
    local image_id
    local cpu_opts=()
    if [[ -n "${TP4_BOUND_CPUS:-}" ]]; then cpu_opts=(--cpuset-cpus "$TP4_BOUND_CPUS"); fi
    image_id=$(docker image inspect --format '{{.Id}}' "$1") || return
    docker run "${cpu_opts[@]}" --rm --pull=never --network=none --entrypoint /bin/bash "$image_id" -c '
        set -e
        source /opt/runtime-env.sh
        export TORCH_DEVICE_BACKEND_AUTOLOAD=0
        test "$(git -C /opt/pypto-src rev-parse HEAD)" = "$1"
        test "$(git -C /opt/pypto-src/runtime rev-parse HEAD)" = "$2"
        test "$(ptoas --version)" = "ptoas $3"
        /opt/orthrus-runtime/bin/python -c "
from pypto.runtime.runtime_pin import check_runtime_pin
import fastapi, httpx, torch, transformers, uvicorn
status = check_runtime_pin()
assert status.matches and not status.off_pin, status
print(status)
"
    ' _ "$PYPTO_CORE_PIN" "$SIMPLER_PIN" "$PTOAS_VERSION" || return
    printf 'PyPTO runtime %s on %s\n' "$PYPTO_CORE_PIN" "$image_id"
}

if [[ "${1:-}" == --check-runtime ]]; then
    check_runtime "${2:?Provide the local PyPTO image}"
    exit
fi
if (( $# )); then
    printf 'Usage: bash setup.sh [--check-runtime IMAGE]\n' >&2
    exit 2
fi

mkdir -p "$BENCH_STATE"
exec 9>"$BENCH_STATE/setup.lock"
flock -n 9 || { printf 'TP4 setup is already running\n' >&2; exit 2; }

if [[ ! -e "$PYPTO_REPO/.git" ]]; then
    git init -q "$PYPTO_REPO"
fi
fetch_revision() {
    local revision=$1 attempt
    if git -C "$PYPTO_REPO" cat-file -e "$revision^{commit}" 2>/dev/null; then
        return 0
    fi
    for attempt in 1 2 3; do
        if git -C "$PYPTO_REPO" -c http.version=HTTP/1.1 fetch --depth 1 "$PYPTO_URL" "$revision"; then
            return 0
        fi
        sleep "$attempt"
    done
    return 1
}
fetch_revision "$PYPTO_REV"
fetch_revision "$HEAD_CONVERTER_REV"
git -C "$PYPTO_REPO" checkout -q --detach "$PYPTO_REV"
actual=$(cat "$PYPTO_REPO/$PYPTO_SUBDIR/pypto.pin")
if [[ "$actual" != "$PYPTO_CORE_PIN" ]]; then
    printf 'Serving source requires PyPTO %s, benchmark runtime is pinned to %s\n' "$actual" "$PYPTO_CORE_PIN" >&2
    exit 2
fi

mkdir -p "$HEAD_CONVERTER_DIR/serving/orthrus"
for relative in serving/weight.py serving/orthrus/__init__.py serving/orthrus/checkpoint.py; do
    git -C "$PYPTO_REPO" show "$HEAD_CONVERTER_REV:$HEAD_CONVERTER_SUBDIR/$relative" >"$HEAD_CONVERTER_DIR/$relative.tmp"
    mv "$HEAD_CONVERTER_DIR/$relative.tmp" "$HEAD_CONVERTER_DIR/$relative"
done

selected=
if [[ -n "${PYPTO_IMAGE:-}" ]]; then
    check_runtime "$PYPTO_IMAGE"
    selected="$PYPTO_IMAGE"
else
    compatible_tag=orthrus-qwen38-runtime:cann911-9875278
    readarray -t prior_images < <(docker image ls --format '{{.Repository}}:{{.Tag}}' 'orthrus-qwen38-company:*')
    for candidate in "$compatible_tag" "${prior_images[@]}"; do
        if docker image inspect "$candidate" >/dev/null 2>&1 && check_runtime "$candidate"; then
            selected="$candidate"
            break
        fi
    done
    if [[ -z "$selected" ]]; then
        selected=orthrus-qwen38-runtime:tp4-cann911-9875278
        if ! docker image inspect "$selected" >/dev/null 2>&1 || ! check_runtime "$selected"; then
            DOCKER_BUILD_NETWORK=host PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}" \
                RUNTIME_IMAGE="$selected" WORK_ROOT="$BENCH_STATE/runtime-build" bash "$here/../runtime.sh"
            check_runtime "$selected"
        fi
    fi
fi
runtime_id=$(docker image inspect --format '{{.Id}}' "$selected")
printf '%s\n' "$runtime_id" >"$BENCH_STATE/pypto-image.tmp"
mv "$BENCH_STATE/pypto-image.tmp" "$BENCH_STATE/pypto-image"

if [[ "${CORE_ULTIMATE_MATCHED:-0}" != 1 ]]; then
    if ! docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
        docker pull --platform linux/arm64 "$VLLM_IMAGE"
    fi
    vllm_id=$(vllm_image_id)
else
    vllm_id=unused-native-only
fi
printf 'PyPTO image %s (%s)\n' "$selected" "$runtime_id"
printf 'TP4 source %s @ %s\n' "$PYPTO_REPO" "$PYPTO_REV"
printf 'vLLM image %s (%s)\n' "$VLLM_IMAGE" "$vllm_id"
