#!/usr/bin/env bash
# Read the original fixture and head without modifying the active benchmark.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYPTO_REV PYPTO_REPO DEEPSPEC_BASELINE_RUN LENGTH_REFERENCE BENCH_IMAGE PYPTO_ENV
source ./pins.sh
export WORK=/workspace/models/wangzili/orthrus-eval-work
export TP4_DIAG_ORIGINAL="$WORK/results/tp4-widths-20261215-183850/full/c1/w8"
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B
export ORTHRUS_HEAD="$BENCH_STATE/heads/0b1f6e7db97cd743f15dccda9d85f70042f7146505ea32403aa83363940ae3fd"
export PYPTO_IMAGE="$(cat "$BENCH_STATE/pypto-image")"
export TP4_PARALLEL=1 TP4_DISPATCH_TRACE=1 ARM=orthrus NPU_DEVICES=0,1,2,3
export CORE_SUITE=w8 CONCURRENCY=1 BENCH_SUITE=deepspec BLUEPRINT_PROFILE=short PORT=auto DEEPSPEC_M64=0
old=ffebc0f1a90bf221f22bb7b0b833d66a71b88ece
case "${1:-old}" in
    old) export PYPTO_REV=$old PYPTO_ORTHRUS_CACHE_TASK_ARGS=1 ;;
    off) export PYPTO_REV=$old PYPTO_ORTHRUS_CACHE_TASK_ARGS=0 ;;
    new) export PYPTO_REV=$CORE_SOURCE_REV PYPTO_ORTHRUS_CACHE_TASK_ARGS=1 ;;
    *) echo "Usage: bash diagnose-383.sh old|off|new"; exit 2 ;;
esac
export PYPTO_REPO="$BENCH_STATE/serving-$PYPTO_REV"
: "${RUN_DIR:?Use an empty diagnostic destination}"
mkdir -p "$RUN_DIR"
[[ ! -e "$RUN_DIR/fixture.json" && ! -e "$RUN_DIR/pypto-work" ]] || exit 2
test -s "$ORTHRUS_HEAD/manifest.json" && test -s "$TP4_DIAG_ORIGINAL/fixture.json" || {
    echo "Missing original converted head or fixture"; exit 2;
}
if [[ ! -d "$PYPTO_REPO/.git" ]]; then
    if [[ "$PYPTO_REV" == "$old" ]]; then
        echo "Missing original source $PYPTO_REPO"; exit 2
    fi
    export PYPTO_REPO="$RUN_DIR/source"
    git init -q "$PYPTO_REPO"
    git -C "$PYPTO_REPO" -c http.version=HTTP/1.1 fetch --depth 1 "$PYPTO_URL" "$PYPTO_REV"
    git -C "$PYPTO_REPO" checkout -q --detach "$PYPTO_REV"
fi
python3 - "$TP4_DIAG_ORIGINAL/fixture.json" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))["rows"]["livecodebench"]
if rows[12]["id"]!="livecodebench:383":
    raise SystemExit("Unexpected original request order")
print("Replay:", [r["id"] for r in rows[:13]])
PY
echo "Source $PYPTO_REV cache_task_args=$PYPTO_ORTHRUS_CACHE_TASK_ARGS"
status=0
bash run.sh full || status=$?
echo "DIAG_STATUS=$status"
grep -E 'verify_cap|cache_task_args' "$RUN_DIR/pypto-config.json" || :
tail -n 24 "$RUN_DIR"/pypto-work/dispatch-*.log || :
grep -arhE 'get_function_bin_addr|func_id=.*out of range|finalize_native_run failed' \
    "$RUN_DIR/pypto-work/ascend-log" "$RUN_DIR/orthrus-server.log" 2>/dev/null | head -12 | cut -c1-400 || :
echo "DIAG_END $RUN_DIR"
exit "$status"
