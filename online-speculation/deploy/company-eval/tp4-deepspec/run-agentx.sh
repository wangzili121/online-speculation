#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYPTO_REV PYPTO_REPO LONG_VERIFY_WIDTH CORE_SUITE CORE_MTP_BASELINE DEEPSPEC_BASELINE_RUN LENGTH_REFERENCE
source ./pins.sh
: "${RUN_DIR:?Set a fresh AgentX result directory}"
export AGENTX_VERIFY_WIDTH=${1:-16}
case "$AGENTX_VERIFY_WIDTH" in 8|16) ;; *) echo "Usage: bash run-agentx.sh [16|8]" >&2; exit 2 ;; esac
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export PYPTO_REV="$CORE_SOURCE_REV" PYPTO_REPO="$BENCH_STATE/serving-$CORE_SOURCE_REV"
export NPU_DEVICES=${NPU_DEVICES:-4,5,6,7} CONCURRENCY=${AGENTX_CONCURRENCY:-1,4,8} TP4_PARALLEL=1
export BENCH_SUITE=agentx BLUEPRINT_PROFILE=trace ARM=${AGENTX_ARM:-all} DEEPSPEC_M64=0 PORT=${AGENTX_PORT:-auto}
mkdir -p "$RUN_DIR"
RUN_DIR=$(cd -- "$RUN_DIR" && pwd -P)
export BLUEPRINT_PLAN="$RUN_DIR/blueprint-contract.json"
"${BENCH_PYTHON:-python3}" blueprint.py plan --wave2 --out "$BLUEPRINT_PLAN" --concurrency "$CONCURRENCY"
printf 'AgentX W%s on %s with serving %s, results %s\n' "$AGENTX_VERIFY_WIDTH" "$NPU_DEVICES" "$PYPTO_REV" "$RUN_DIR"
exec bash run.sh full
