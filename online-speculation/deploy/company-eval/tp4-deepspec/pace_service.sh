#!/bin/bash
set -eo pipefail
source /opt/runtime-env.sh
unset ASCEND_RT_VISIBLE_DEVICES PYPTO_PROG_BUILD_DIR
export PYTHON=/opt/orthrus-runtime/bin/python PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/src:${PYTHONPATH:-}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=4 PYPTO_RUNTIME_LOG=warn
export TP4_KV_POOL_TOKENS=1835008 TP4_HBM_SAMPLE_BATCHES=128
export PYPTO_CACHE=1 PYPTO_CACHE_DIR=/case/jit HOME=/case
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset TP4_HOST_PROFILE TP4_PACE_TRACE_ADMISSION TP4_MTP_PREFILL_PRESSURE
source configs/tp4-mtp3-paged.sh
set -u
method=$1
policy=$2
shift 2
async=0
opts=(--mtp-draft-count 3)
if [[ $method == orthrus ]]; then
    unset ${!TP4_MTP_@}
    export ORTHRUS_DYNAMIC_BLOCK=1 ORTHRUS_ENTROPY_WAVE_PACKING=1
    export TP4_ORTHRUS_COMPACT_HEAP=1 TP4_ORTHRUS_SHARDED_EMBEDDING=1
    export TP4_ORTHRUS_HOST_PREFIX_MIRROR=0 TP4_ORTHRUS_PREWARM=1
    opts=(--speculative-method orthrus --orthrus-head /head
          --orthrus-verify-max-candidates 15 --mtp-draft-count 0)
elif [[ $policy == native ]]; then
    export TP4_MTP_ALIGNED_PREFILL=1 TP4_MTP_DECODE_BURST=1 TP4_MTP_SHORT_PREFILL=1
    export TP4_MTP_FIT_ADMISSION=1 TP4_MTP_INTERLEAVE=1
else
    async=1
fi
if [[ ${1:-} == --trial ]]; then
    shift
    export TP4_LAZY_MIN_OFFLOAD_TOKENS=0
    if [[ $1 == 4096 ]]; then
        unset TP4_ORTHRUS_COMPACT_HEAP TP4_ORTHRUS_SHARDED_EMBEDDING
        pool=4096
        batch=2048
        limit=2048
    else
        pool=262144
        batch=4096
        limit=131072
    fi
    # Only this private trial copy uses the in-process probe instead of uvicorn.
    sed -i 's@-m uvicorn serving.api:app .*@/trial.py@' run.sh
    grep -q ' /trial.py$' run.sh
    set -- --max-model-len "$1" --max-num-seqs 8 --max-output-tokens "$limit" \
        --max-num-batched-tokens "$batch" --kv-pool-tokens "$pool" --kv-admission-budget-tokens "$pool"
fi
env | grep -E '^(TP4_|ORTHRUS_)' | LC_ALL=C sort > /case/flags
exec bash run.sh --tp 4 --devices 0,1,2,3 --model-root /model --host 127.0.0.1 --port 19070 \
    --scheduler-policy "$policy" --async-scheduling "$async" --service-trace-file /case/events.jsonl \
    --max-queued-requests 0 --queue-timeout-s 0 --execution-timeout-s 0 "${opts[@]}" "$@"
