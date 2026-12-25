#!/usr/bin/env bash
set -euo pipefail
arm=$1
port=$2
out="$RUN_DIR/article-$arm"
mkdir -m 700 "$out"
echo "Article smoke $arm C1"
url="http://127.0.0.1:$port"
curl --noproxy '*' -fsS --max-time 10 "$url/metrics" > "$out/before.txt"
start=$(date +%s)
docker run --rm --pull=never --network=host --cpuset-cpus "$TP4_EVAL_CPUSET" \
  -v "$ARTICLE_CLIENT/deps:/client:ro" -v "$ARTICLE_INPUT:/input:ro" -v "$out:/output" \
  -e LLM_API_KEY=local -e "LLM_BASE_URL=http://127.0.0.1:$port/v1" -e LLM_MODEL=qwen38-tp4 -e LLM_MODEL_NAME=qwen38-tp4 \
  -e LLM_TEMPERATURE=0 -e ARTICLE_CHUNK_SIZE=12000 -e NO_PROXY=127.0.0.1,localhost -e no_proxy=127.0.0.1,localhost \
  --entrypoint /bin/bash "$PYPTO_IMAGE" -ec '
    source /opt/runtime-env.sh
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
    export PYTHONPATH=/client
    python -c "from article_summary.cli import main; main()" batch --input-dir /input --output-dir /output --concurrency 1
  ' >"$RUN_DIR/$arm-client.log" 2>&1
curl --noproxy '*' -fsS --max-time 10 "$url/metrics" > "$out/after.txt"
echo "$arm JSON outputs $(find "$out" -name '*.json' | wc -l) wall_s=$(($(date +%s)-start))"
python3 - "$out" "$arm" <<'PYMETRICS'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
from native_mtp import counters
read = counters if sys.argv[2]=='mtp3' else lambda x:x['tp4']['speculative']
a,b=[read(json.loads((p/f'{name}.txt').read_text())) for name in ('before','after')]
rounds=b['rounds']-a['rounds']
if rounds<=0:
    raise SystemExit('No speculative rounds observed')
print('accepted/round',round((b['accepted']-a['accepted'])/rounds,3))
PYMETRICS
