#!/usr/bin/env bash
# An explicit node7-only launch. The official run never starts fixed replay.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $(hostname -s) == node7 ]] || { echo 'This entrypoint runs on node7 only'; exit 2; }
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
results="$WORK/results"
mode=${1:?Usage: run-agentx-scheduler.sh stop|official|fixed [both|0123|4567]}
selection=${2:-both}
case "$mode" in stop|official|fixed) ;; *) exit 2 ;; esac
case "$selection" in both|0123|4567) ;; *) exit 2 ;; esac
groups=(0123 4567)
if [[ "$selection" != both ]]; then groups=("$selection"); fi

idle() {
    local snapshot card group
    snapshot=$(timeout 15s npu-smi info) || return 1
    for group; do
        for (( card = ${group:0:1}; card <= ${group:3:1}; card++ )); do
            if ! grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<<"$snapshot"; then
                echo "Physical card $card is busy"; return 1
            fi
            if [[ -e "$lock_dir/npu${card}.lock" ]] && ! flock -n "$lock_dir/npu${card}.lock" true; then
                echo "Physical card $card is locked"; return 1
            fi
        done
    done
}
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
if [[ "$mode" == stop ]]; then
    old=$(cat "$results/latest-agentx-1a54268-fixed32.txt")
    python3 stop-agentx-fixed32.py "$old"
    for (( attempt=0; attempt<12; attempt++ )); do
        if idle 0123 4567; then echo 'node7 physical cards 0-7 idle'; exit 0; fi
        sleep 5
    done
    exit 2
fi
if [[ "${AGENTX_DIAG:-0}" == 1 ]]; then
    [[ "$mode" == official && "$selection" == both ]] || exit 2
    idle 0123
    if [[ "${AGENTX_SEALED:-0}" == 1 ]]; then
        idle 4567
    elif ! idle 4567; then groups=(0123); selection=0123; fi
    export AGENTX_BOUNDED_RELAY=1
fi
if [[ "$mode" == official && "$selection" != both ]]; then
    [[ "$selection" == 0123 && "${AGENTX_BOUNDED_RELAY:-0}" == 1 ]] || {
        echo 'Single-group official mode requires the bounded relay'; exit 2;
    }
fi
: "${RUN_DIR:?Set a fresh campaign directory}"
export BENCH_STATE="$WORK/tp4-deepspec"
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B HEAD_PT=/workspace/models/wangzili/best_tpf_draft
export CORE_AGENTX_SCHED_COMPARE=1 CORE_ULTIMATE=1 CORE_ULTIMATE_REV=ac7ee494bce4509615f5b7d04e78c7ac9f1a9084
export CORE_PR28=1 CORE_PR27=1 CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1 CORE_ULTIMATE_MATCHED=0
unset CORE_DEEPSPEC_WIDE_RETAKE CORE_PR28_RING_FIX CORE_DYNAMIC_QUICK CORE_PR27_SMOKE
unset CORE_ORTHRUS_BASELINE CORE_RETAKE_BASELINE CORE_AGENTX_BASELINE CORE_MTP_BASELINE CORE_REQUIRE_MTP_REUSE
unset ORTHRUS_HEAD PYPTO_REV PYPTO_REPO BENCH_IMAGE TP4_HOST_PROFILE TP4_MTP_PREFILL_PRESSURE
unset ORTHRUS_WIDTH_CALIBRATION ORTHRUS_DRAFT_BLOCK_ROWS
export TP4_ORTHRUS_COMPACT_HEAP=1 TP4_ORTHRUS_SHARDED_EMBEDDING=1 TP4_ORTHRUS_RESERVE_PREFILL=0 TP4_ORTHRUS_HOST_PREFIX_MIRROR=0
export ORTHRUS_DYNAMIC_BLOCK=1 ORTHRUS_ENTROPY_WAVE_PACKING=1 TP4_ORTHRUS_HARD_WAIT_S=30
export CORE_PR28_AGENTX_FIXED=1 CORE_AGENTX_SERVER_SLOTS=32 CORE_AGENTX_KV_BUDGET=1835008 CORE_GROUPED_CLOSED=1
export CORE_PAGED_HISTORY_NZ=1 CORE_DRAFT_WINDOW_TOKENS=8192 CORE_DRAFT_WINDOW_POLICY=mean
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 MAX_JOBS=8
export AGENTX_CONCURRENCY=32 AGENTX_ARM=orthrus AGENTX_PROBE=0 AGENTX_LIGHT_CAPTURE=1
export AGENTX_CLIENT_RECEIPT=client-pr28 AGENTX_TRACE_RECEIPT=trace-weka-256k.json AGENTX_PREFIX_ENTRIES=64
export AGENTX_FIXED32=0 AGENTX_DURATION_SECONDS=1800
if [[ "$mode" == fixed ]]; then export AGENTX_FIXED32=1 AGENTX_DURATION_SECONDS=172800; fi
if [[ "${AGENTX_DIAG:-0}" == 1 ]]; then
    export CORE_ULTIMATE_REV=d0d9bedcfefc0dae38b5cef63567d7c047f042f9
    unset TP4_ORTHRUS_HARD_WAIT_S
fi
if [[ "${AGENTX_SEALED:-0}" == 1 ]]; then
    [[ "${AGENTX_DIAG:-0}" == 1 && "$mode" == official && "$selection" == both ]] || exit 2
    export CORE_ULTIMATE_REV=b3bfd0815d5e1f2fe687b5290888f1532bbd25cb
    if [[ "${AGENTX_FIFO_COMPARE:-0}" == 1 ]]; then
        export CORE_ULTIMATE_REV=8688d8337de4c776bf4818ff343775e0ffd3b249
    fi
    unset TP4_ORTHRUS_SCHEDULE_MODE TP4_ORTHRUS_DECODE_QUOTA_MIN TP4_ORTHRUS_MAX_OVERTAKES
fi
source ./pins.sh
root=$(cd "$RUN_DIR" && pwd -P)
exec 8>"$root/.scheduler-campaign.lock"
flock -n 8
[[ ! -e "$root/status.tsv" ]] || { echo 'Use a fresh result directory'; exit 2; }
status() { printf '%s\n' "$1" | tee -a "$root/status.tsv"; }
trap 'rc=$?; if (( rc )); then status FAILED; fi' EXIT
status SETUP
if [[ "${AGENTX_FIFO_COMPARE:-0}" == 1 ]]; then touch "$root/fifo-compare"; fi
idle "${groups[@]}"
export PYPTO_IMAGE
PYPTO_IMAGE=$(docker image inspect --format '{{.Id}}' "$(cat "$BENCH_STATE/pypto-image")")
prior=$(cat "$results/latest-agentx-1a54268-official.txt")
archive=$(cat "$results/latest-agentx-f616-dual.txt")
base=$(cat "$archive/mtp3-baseline-source.txt")
trace="$BENCH_STATE/aiperf/$AGENTX_TRACE_RECEIPT"
client=$(cat "$BENCH_STATE/aiperf/$AGENTX_CLIENT_RECEIPT")
[[ -s "$trace" && -f "$client/.ready" ]]
if [[ "$mode" == official ]]; then
    python3 agentx-pr28-reuse.py "$base" "$trace" "$MODEL_ROOT" --concurrency 32
    python3 agentx-scheduler-report.py "$root" --prepare "$base/formal-c32" "$prior/formal-c32"
else
    old=$(cat "$results/latest-agentx-1a54268-fixed32.txt")
    manifest="$old/formal-c32/orthrus-run/orthrus/c32/fixed-trees.json"
    [[ -s "$manifest" ]] || { echo 'Missing original fixed cohort manifest'; exit 2; }
fi

(
    flock -w 120 6
    repo="$BENCH_STATE/serving-$CORE_SOURCE_REV"
    [[ -d "$repo/.git" ]] || git init -q "$repo"
    if ! git -C "$repo" cat-file -e "$CORE_SOURCE_REV^{commit}" 2>/dev/null; then
        if ! GIT_TERMINAL_PROMPT=0 git -C "$repo" -c http.version=HTTP/1.1 fetch --depth 1 "$PYPTO_URL" "$CORE_SOURCE_REV"; then
            git -C "$repo" -c core.sshCommand='ssh -o BatchMode=yes' fetch --depth 1 \
                git@github.com:wangzili121/Qwen3.8-27B.git "$CORE_SOURCE_REV"
        fi
    fi
    [[ $(git -C "$repo" rev-parse HEAD 2>/dev/null || true) == "$CORE_SOURCE_REV" ]] ||
        git -C "$repo" checkout --detach "$CORE_SOURCE_REV"
    [[ $(git -C "$repo" rev-parse HEAD) == "$CORE_SOURCE_REV" ]]
    git -C "$repo" diff --quiet HEAD -- "$PYPTO_SUBDIR"
    [[ $(cat "$repo/$PYPTO_SUBDIR/pypto.pin") == "$PYPTO_CORE_PIN" ]]
) 6>"$BENCH_STATE/ac7ee49-source.lock"

idle "${groups[@]}"
for group in "${groups[@]}"; do
    cpus=$(python3 cpu_layout.py "$group")
    mkdir -p "$root/$group/formal-c32/orthrus-run" "$root/$group/tmp"
    printf '%s\n' "$cpus" >"$root/$group/cpuset.txt"
done
cpus=$(cat "$root/${groups[0]}/cpuset.txt")
export ORTHRUS_HEAD
ORTHRUS_HEAD=$(TP4_BOUND_CPUS="$cpus" taskset -c "$cpus" bash prepare-head.sh)
cmp "$ORTHRUS_HEAD/conversion.json" "$prior/head-conversion.json"
cp "$ORTHRUS_HEAD/conversion.json" "$root/head-conversion.json"

run_group() {
    local group=$1 outcome=0
    export RUN_DIR="$root/$group"
    export TP4_EVAL_CPUSET TP4_BOUND_CPUS
    TP4_EVAL_CPUSET=$(cat "$RUN_DIR/cpuset.txt")
    TP4_BOUND_CPUS="$TP4_EVAL_CPUSET"
    export TMPDIR="$RUN_DIR/tmp" PYPTO_CACHE_DIR="$BENCH_STATE/jit-ac7ee49-$group"
    export AGENTX_MMAP_CACHE_DIR="$BENCH_STATE/aiperf/mmap-$group"
    mkdir -p "$AGENTX_MMAP_CACHE_DIR"
    local formal="$RUN_DIR/formal-c32"
    if [[ "$group" == 0123 ]]; then
        export NPU_DEVICES=0,1,2,3 AGENTX_PORT=38070 HCCL_IF_BASE_PORT=41000
        export HCCL_HOST_SOCKET_PORT_RANGE=41000-41099 HCCL_NPU_SOCKET_PORT_RANGE=41100-41199
        export AGENTX_SCHED_ARM=bounded TP4_ORTHRUS_MAX_OVERTAKES=2
        if [[ "${AGENTX_DIAG:-0}" == 1 ]]; then unset TP4_ORTHRUS_MAX_OVERTAKES; fi
    else
        export NPU_DEVICES=4,5,6,7 AGENTX_PORT=39070 HCCL_IF_BASE_PORT=42000
        export HCCL_HOST_SOCKET_PORT_RANGE=42000-42099 HCCL_NPU_SOCKET_PORT_RANGE=42100-42199
        export AGENTX_SCHED_ARM=fifo TP4_ORTHRUS_MAX_OVERTAKES=0
    fi
    if [[ "${AGENTX_SEALED:-0}" == 1 ]]; then
        export AGENTX_PORT=auto
        unset TP4_ORTHRUS_MAX_OVERTAKES
        if [[ "$group" == 4567 ]]; then
            if [[ "${AGENTX_FIFO_COMPARE:-0}" == 1 ]]; then
                export TP4_ORTHRUS_SCHEDULE_MODE=strict_fifo
            else
                export TP4_ORTHRUS_DECODE_QUOTA_MIN=0
            fi
        fi
    fi
    trap 'rc=$?; if (( rc )); then echo FAILED >>"$RUN_DIR/status.tsv"; fi' EXIT
    printf '%s\n' RUNNING >"$RUN_DIR/status.tsv"
    if [[ "$mode" == fixed ]]; then cp "$manifest" "$formal/orthrus-run/expected-fixed-trees.json"; fi
    RUN_DIR="$formal/orthrus-run" taskset -c "$TP4_EVAL_CPUSET" bash run-agentx.sh 16 || outcome=$?
    ln -sfn orthrus-run/orthrus "$formal/orthrus"
    if [[ "$mode" == official ]]; then
        if [[ -s "$formal/orthrus/c32/validation.json" ]]; then
            python3 agentx-scheduler-report.py "$root" --summarize "$group"
        elif (( outcome == 0 )); then
            echo 'Missing official AgentX validation receipt'; return 1
        fi
    elif (( outcome == 0 )); then
        python3 agentx-report-html.py "$RUN_DIR" --out "$RUN_DIR/agentx-32trees.html"
    fi
    (( outcome == 0 )) || return "$outcome"
    printf '%s\n' PASS >>"$RUN_DIR/status.tsv"
}
status RUNNING
pids=()
for group in "${groups[@]}"; do
    (run_group "$group") >"$root/$group/driver.log" 2>&1 &
    pids+=("$!")
done
result=0
for pid in "${pids[@]}"; do wait "$pid" || result=1; done
if [[ "${AGENTX_DIAG:-0}" == 1 ]]; then
    if [[ "${AGENTX_SEALED:-0}" == 1 ]]; then
        python3 agentx-sealed.py "$root" | tee "$root/diagnosis.txt"
    else
        python3 agentx-diagnostic.py "$root" | tee "$root/diagnosis.txt"
    fi
elif [[ "$mode" == official ]]; then python3 agentx-scheduler-report.py "$root" --write; fi
(( result == 0 )) || exit "$result"
status PASS
