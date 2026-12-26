#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
test "$(hostname -s)" = node7
D=/workspace/models/wangzili/orthrus-eval-work/results/eval-newtpf-20261226
test -s "$D/manifest.json"
export PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
unset TP4_HOST_PROFILE PYPTO_SERVICE_TRACE_FILE TP4_MTP_PREFILL_PRESSURE
exec python3 -B -u night.py run
