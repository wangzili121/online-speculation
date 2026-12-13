#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${MODEL_ROOT:?Set MODEL_ROOT}"
mode=${1:-client}
if [[ "$mode" != client && "$mode" != agentx ]]; then
    printf 'Usage: bash setup-aiperf.sh [agentx]\n' >&2
    exit 2
fi
state="$BENCH_STATE/aiperf"
mkdir -p "$state"
exec 9>"$state/setup.lock"
flock 9
image=$(vllm_image_id)
client="$state/client-isolated-${image#sha256:}"
docker run --rm --pull=never --network=host --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e PYTHONPATH= -e PYTHONNOUSERSITE=1 -e "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}" \
    -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY -e ALL_PROXY \
    -e https_proxy -e http_proxy -e no_proxy -e all_proxy \
    -v "$state:$state" --entrypoint bash "$image" -ec '
    if [[ ! -f "$1/.ready" ]]; then
        python -m venv "$1"
        "$1/bin/python" -m pip install --disable-pip-version-check --timeout 30 --retries 3 "agentx-harness==1.0.7" "transformers==5.24.1"
    fi
    "$1/bin/python" -c "import importlib.metadata as m; assert m.version(\"agentx-harness\") == \"1.0.7\" and m.version(\"transformers\") == \"5.24.1\""
    "$1/bin/aiperf" profile --help >/dev/null
    "$1/bin/python" -m pip freeze >"$1/packages.txt"
' _ "$client"
tokenizer="$state/hub/models--co-agent-serving--Qwen3.8-27B"
revision=$(sha256sum "$MODEL_ROOT/tokenizer.json" | cut -d ' ' -f1)
snapshot="$tokenizer/snapshots/$revision"
mkdir -p "$snapshot" "$tokenizer/refs"
for file in config.json tokenizer.json tokenizer_config.json; do
    cp -L -- "$MODEL_ROOT/$file" "$snapshot/$file"
done
printf '%s' "$revision" >"$tokenizer/refs/main"
docker run --rm --pull=never --network=none --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e PYTHONPATH= -e PYTHONNOUSERSITE=1 -e HF_HUB_OFFLINE=1 \
    -e "HF_HUB_CACHE=$state/hub" -v "$state:$state" \
    --entrypoint "$client/bin/python" "$image" -c '
from aiperf.common.tokenizer import Tokenizer
tokenizer = Tokenizer.from_pretrained("co-agent-serving/Qwen3.8-27B")
assert tokenizer.encode("def test():")
print("AIPerf Qwen tokenizer offline preflight passed")
'
touch "$client/.ready"
printf '%s\n' "$client" >"$state/client"
printf 'AIPerf client %s\n' "$client"

if [[ "$mode" == agentx ]]; then
    trace_opts=(--rm --pull=never --network=host --user "$(id -u):$(id -g)"
        -e HOME=/tmp -e PYTHONPATH= -e PYTHONNOUSERSITE=1 -e "HF_HOME=$state" -e "HF_HUB_CACHE=$state/hub"
        -e HF_HUB_DISABLE_XET=1 -e HF_ENDPOINT
        -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY -e ALL_PROXY
        -e https_proxy -e http_proxy -e no_proxy -e all_proxy
        -v "$state:$state" -v "$PWD:$PWD:ro" --entrypoint "$client/bin/python")
    trace_args=("$image" "$PWD/blueprint-agentx.py" --prepare "$state/trace.json")
    if [[ ! -s "$state/trace.json" ]] || ! docker run "${trace_opts[@]}" \
        -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 "${trace_args[@]}"; then
        docker run "${trace_opts[@]}" "${trace_args[@]}"
    fi
    printf 'AgentX trace receipt %s\n' "$state/trace.json"
fi
