#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
storage="${STORAGE_ROOT:-/workspace/models/wangzili}"
state="${WORK_ROOT:-$storage/orthrus-eval-work}"
mkdir -p "$state/runtime"
ctx="$(cd "$state/runtime" && pwd)"
base="${CANN_IMAGE:-quay.io/ascend/cann@sha256:f77ce64755ff02014513dfacb7a51f9e6b4850400fea097c911b4ed67c96e9cd}"
image="${RUNTIME_IMAGE:-orthrus-qwen38-runtime:cann911-9875278}"
pypto=98752784548b777b2377a9084411c3716eb341d6
simpler=c1f89ea431f5306f78c0e4ab9573c829756d7f1e
isa=418de18dde8fa33773dc5c384fdfe5506463b628
ptoas=ptoas-0.65-cp310-cp310-manylinux_2_34_aarch64.whl
[[ "$(uname -m)" == aarch64 ]] || { echo 'Build on Linux ARM64' >&2; exit 2; }
docker info >/dev/null
if ! docker image inspect "$base" >/dev/null 2>&1; then docker pull "$base"; fi
docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$base" | tee "$ctx/base-image.txt"

checkout() {
    local dst="$1" url="$2" revision="$3"
    if [[ ! -e "$dst/.git" ]]; then git init -q "$dst"; fi
    if ! git -C "$dst" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$dst" fetch -q --depth 1 "$url" "$revision"
    fi
    git -C "$dst" checkout -q --detach "$revision"
    test "$(git -C "$dst" rev-parse HEAD)" = "$revision"
}
checkout "$ctx/pypto" https://github.com/hw-native-sys/pypto.git "$pypto"
git -C "$ctx/pypto" submodule update --init --recursive --depth 1
test "$(git -C "$ctx/pypto/runtime" rev-parse HEAD)" = "$simpler"
checkout "$ctx/pypto/runtime/build/pto-isa" https://github.com/hw-native-sys/pto-isa.git "$isa"
test "$(cat "$ctx/pypto/runtime/pto_isa.pin")" = "$isa"
if [[ ! -f "$ctx/$ptoas" ]]; then
    curl -fsSL --retry 2 --connect-timeout 15 --max-time 240 \
        "https://github.com/hw-native-sys/PTOAS/releases/download/v0.65/$ptoas" -o "$ctx/$ptoas.part"
    mv "$ctx/$ptoas.part" "$ctx/$ptoas"
fi
printf 'aea205361edd3d4e916b2c1353112fbcf2d1588c62cdf905c9f30856d4ecb744  %s\n' "$ctx/$ptoas" | sha256sum -c -
cp "$here"/{Runtime.Dockerfile,runtime-env.sh,runtime-requirements.txt} "$ctx/"
build_args=(
    --network="${DOCKER_BUILD_NETWORK:-host}" -f "$ctx/Runtime.Dockerfile"
    --build-arg "CANN_IMAGE=$base" --build-arg "BUILD_JOBS=${BUILD_JOBS:-6}"
    --build-arg "BUILD_PIP_INDEX_URL=${PIP_INDEX_URL:-}"
    --build-arg "BUILD_PIP_TIMEOUT=${PIP_TIMEOUT:-30}" --build-arg "BUILD_PIP_RETRIES=${PIP_RETRIES:-2}"
)
for name in HTTP_PROXY HTTPS_PROXY NO_PROXY ALL_PROXY http_proxy https_proxy no_proxy all_proxy; do
    if [[ -n "${!name:-}" ]]; then build_args+=(--build-arg "$name"); fi
done
docker build "${build_args[@]}" -t "$image" "$ctx" 2>&1 | tee "$state/runtime-build.log"
