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
cpu_opts=()
if [[ -n "${TP4_BOUND_CPUS:-}" ]]; then cpu_opts=(--cpuset-cpus "$TP4_BOUND_CPUS"); fi
image=$(vllm_image_id)
client="$state/client-isolated-${image#sha256:}"
client_receipt=client
trace_receipt=trace-weka-full.json
if [[ "${CORE_PR28:-0}" == 1 ]]; then
    client="$state/client-aiperf013-${image#sha256:}"
    client_receipt=client-pr28
    trace_receipt=trace-weka-256k.json
fi
docker run "${cpu_opts[@]}" --rm --pull=never --network=host --user "$(id -u):$(id -g)" \
    -e CORE_PR28 -e HOME=/tmp -e PYTHONPATH= -e PYTHONNOUSERSITE=1 -e "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}" \
    -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY -e ALL_PROXY \
    -e https_proxy -e http_proxy -e no_proxy -e all_proxy \
    -v "$state:$state" --entrypoint bash "$image" -ec '
    if [[ ! -f "$1/.ready" ]]; then
        python -m venv "$1"
        if [[ "${CORE_PR28:-0}" == 1 ]]; then
            "$1/bin/python" -m pip install --disable-pip-version-check --timeout 30 --retries 3 "aiperf==0.13.0" "transformers==5.24.1"
        else
            "$1/bin/python" -m pip install --disable-pip-version-check --timeout 30 --retries 3 "agentx-harness==1.0.7" "transformers==5.24.1"
        fi
    fi
    if [[ "${CORE_PR28:-0}" == 1 ]]; then
        "$1/bin/python" -c "import importlib.metadata as m; assert m.version(\"aiperf\") == \"0.13.0\" and m.version(\"transformers\") == \"5.24.1\""
        "$1/bin/aiperf" --version
    else
        "$1/bin/python" -c "import importlib.metadata as m; assert m.version(\"agentx-harness\") == \"1.0.7\" and m.version(\"transformers\") == \"5.24.1\""
    fi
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
docker run "${cpu_opts[@]}" --rm --pull=never --network=none --user "$(id -u):$(id -g)" \
    -e CORE_PR28 -e HOME=/tmp -e PYTHONPATH= -e PYTHONNOUSERSITE=1 -e HF_HUB_OFFLINE=1 \
    -e "HF_HUB_CACHE=$state/hub" -v "$state:$state" \
    --entrypoint "$client/bin/python" "$image" -c '
from aiperf.common.tokenizer import Tokenizer
tokenizer = Tokenizer.from_pretrained("co-agent-serving/Qwen3.8-27B")
assert tokenizer.encode("def test():")
print("AIPerf Qwen tokenizer offline preflight passed")
'
touch "$client/.ready"
printf '%s\n' "$client" >"$state/$client_receipt"
printf 'AIPerf client %s\n' "$client"

if [[ "$mode" == agentx ]]; then
    trace_opts=("${cpu_opts[@]}" --rm --pull=never --user "$(id -u):$(id -g)"
        -e CORE_PR28 -e HOME=/tmp -e PYTHONPATH= -e PYTHONNOUSERSITE=1 -e "HF_HOME=$state" -e "HF_HUB_CACHE=$state/hub"
        -e HF_HUB_DISABLE_XET=1 -e HF_ENDPOINT
        -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY -e ALL_PROXY
        -e https_proxy -e http_proxy -e no_proxy -e all_proxy
        -v "$state:$state" -v "$PWD:$PWD:ro" --entrypoint "$client/bin/python")
    trace_args=("$image" "$PWD/blueprint-agentx.py" --prepare "$state/$trace_receipt")
    verify_trace_offline() {
        docker run "${trace_opts[@]}" --network=none \
            -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 "${trace_args[@]}"
    }
    seed_verified_trace() (
        set -e
        local repo=semianalysisai/cc-traces-weka-062126
        local revision=23f152f6f0f9399a85901b89a6458def0ef16729
        local digest=29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276
        local hub="$state/hub/datasets--semianalysisai--cc-traces-weka-062126"
        if [[ "${CORE_PR28:-0}" == 1 ]]; then
            repo=semianalysisai/cc-traces-weka-062126-256k
            revision=8fecd2fc56694469f758f0afbbb6335ad3043740
            digest=e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef
            hub="$state/hub/datasets--semianalysisai--cc-traces-weka-062126-256k"
        fi
        local blob="$hub/blobs/$digest" snapshot="$hub/snapshots/$revision"
        mkdir -p "$hub/blobs" "$snapshot"
        if [[ ! -f "$blob" ]] || ! printf '%s  %s\n' "$digest" "$blob" | sha256sum --check --status; then
            local staged url
            staged=$(mktemp "$hub/blobs/.verified-trace.XXXXXXXX")
            trap 'rm -f -- "$staged"' EXIT
            url="https://huggingface.co/datasets/$repo/resolve/$revision/traces.jsonl"
            # The fallback retrieves only this public file. Its expected digest is pinned.
            curl -q --insecure --fail --location --silent --show-error \
                --proto '=https' --proto-redir '=https' --connect-timeout 15 \
                --retry 2 --max-time 600 --output "$staged" "$url"
            printf '%s  %s\n' "$digest" "$staged" | sha256sum --check
            mv -f -- "$staged" "$blob"
        fi
        ln -sfn "../../blobs/$digest" "$snapshot/traces.jsonl"
    )
    if [[ ! -s "$state/$trace_receipt" ]] || ! verify_trace_offline; then
        prep_log=$(mktemp "$state/.trace-download.XXXXXXXX")
        trap 'rm -f -- "$prep_log"' EXIT
        if docker run "${trace_opts[@]}" --network=host "${trace_args[@]}" >"$prep_log" 2>&1; then
            cat "$prep_log"
        else
            cat "$prep_log" >&2
            grep -q 'CERTIFICATE_VERIFY_FAILED' "$prep_log" || exit 1
            printf 'Trace transfer TLS failed. Fetching the pinned public file and checking SHA-256.\n' >&2
            seed_verified_trace
            docker run "${trace_opts[@]}" --network=host "${trace_args[@]}"
        fi
        verify_trace_offline
    fi
    printf 'AgentX trace receipt %s\n' "$state/$trace_receipt"
fi
