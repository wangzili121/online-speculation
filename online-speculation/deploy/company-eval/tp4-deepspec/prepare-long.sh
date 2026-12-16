#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
work=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
model=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
raw=${LONG_DATA_DIR:-$work/data/long}
out=${LONG_FIXTURE_DIR:-$work/data/long-fixtures-wave2}
image=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
LONG_DATA_DIR="$raw" bash download-long.sh
mkdir -p "$out"
docker run --rm --pull=never --network=host --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY -e https_proxy -e http_proxy -e no_proxy \
    -v "$PWD:/eval:ro" -v "$model:/model:ro" -v "$raw:/data:ro" -v "$out:/out" \
    --entrypoint /bin/bash "$image" -c '
    set -e
    source /opt/runtime-env.sh
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    py=/opt/orthrus-runtime/bin/python
    if ! "$py" -c "import pyarrow" 2>/dev/null; then
        "$py" -m pip install --disable-pip-version-check --index-url https://pypi.org/simple \
            --target /tmp/long-deps pyarrow==19.0.1
        export PYTHONPATH="/tmp/long-deps${PYTHONPATH:+:$PYTHONPATH}"
    fi
    "$py" /eval/prepare.py --long --model /model --data /data --output /out --limit 32
'
