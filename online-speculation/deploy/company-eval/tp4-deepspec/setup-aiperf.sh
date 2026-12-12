#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${MODEL_ROOT:?Set MODEL_ROOT}"
state="$BENCH_STATE/aiperf"
mkdir -p "$state"
exec 9>"$state/setup.lock"
flock 9
image=$(vllm_image_id)
client="$state/client-${image#sha256:}"
docker run --rm --pull=never --network=host --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}" \
    -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY -e ALL_PROXY \
    -e https_proxy -e http_proxy -e no_proxy -e all_proxy \
    -v "$state:$state" --entrypoint bash "$image" -ec '
    if [[ ! -f "$1/.ready" ]]; then
        python -m venv --system-site-packages "$1"
        "$1/bin/python" -m pip install --disable-pip-version-check --timeout 30 --retries 3 "agentx-harness==1.0.7"
    fi
    "$1/bin/python" -c "import importlib.metadata as m; assert m.version(\"agentx-harness\") == \"1.0.7\""
    "$1/bin/aiperf" profile --help >/dev/null
    "$1/bin/python" -m pip freeze >"$1/packages.txt"
    touch "$1/.ready"
' _ "$client"
tokenizer="$state/hub/models--co-agent-serving--Qwen3.8-27B"
revision=$(sha256sum "$MODEL_ROOT/tokenizer.json" | cut -d ' ' -f1)
snapshot="$tokenizer/snapshots/$revision"
mkdir -p "$snapshot" "$tokenizer/refs"
for file in config.json tokenizer.json tokenizer_config.json; do
    cp -L -- "$MODEL_ROOT/$file" "$snapshot/$file"
done
printf '%s' "$revision" >"$tokenizer/refs/main"
printf '%s\n' "$client" >"$state/client"
printf 'AIPerf client %s\n' "$client"
