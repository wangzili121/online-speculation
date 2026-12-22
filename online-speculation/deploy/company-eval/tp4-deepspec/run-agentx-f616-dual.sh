#!/usr/bin/env bash
# Independent AgentX C32 campaigns: 32 slots gated by an official run, and 8 slots with a capacity probe.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
export CORE_PR28=1 CORE_PR27=1 CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1
export CORE_PR28_AGENTX_FIXED=1 CORE_PR28_AGENTX_DUAL_F616=1
export TP4_ORTHRUS_COMPACT_HEAP=1 TP4_ORTHRUS_RESERVE_PREFILL=0
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 MAX_JOBS=8
export AGENTX_LIGHT_CAPTURE=1 AGENTX_CLIENT_RECEIPT=client-pr28 AGENTX_TRACE_RECEIPT=trace-weka-256k.json AGENTX_PREFIX_ENTRIES=64
unset CORE_AGENTX_BASELINE CORE_ORTHRUS_BASELINE CORE_MTP_BASELINE CORE_PREFILL_RETAKE CORE_BALANCED_RETAKE
unset TP4_HOST_PROFILE TP4_MTP_PREFILL_PRESSURE CORE_PR28_RING_FIX CORE_PR28_AGENTX_PREFIX_FIX CORE_PR28_AGENTX_NEXT_REV
unset PYPTO_REPO PYPTO_REV ORTHRUS_HEAD AGENTX_FIXED32
source ./pins.sh
: "${RUN_DIR:?Set a fresh dual campaign directory}"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
export AGENTX_MTP3_BASELINE=${AGENTX_MTP3_BASELINE:-$(cat "$WORK/results/latest-pr28-agentx.txt")}
export PRIOR_AGENTX_C32=${PRIOR_AGENTX_C32:-$(cat "$WORK/results/latest-pr28-agentx-wave-drain.txt")}
trace="$BENCH_STATE/aiperf/$AGENTX_TRACE_RECEIPT"

mode=${1:-launch}
if [[ "$mode" == launch || "$mode" == official || "$mode" == fixed ]]; then
    exec 8>"$RUN_DIR/.dual-campaign.lock"
    flock -n 8 || { echo 'Dual campaign already running'; exit 2; }
    if [[ "$mode" == fixed ]]; then
        formal="$RUN_DIR/0123/official/formal-c32"
        python3 - "$formal/gate.json" <<'PYGATE'
import json, sys
if json.load(open(sys.argv[1])).get("pass") is not True:
    raise SystemExit("The prior 1800s evaluation must pass before fixed-tree replay")
PYGATE
        [[ -s "$RUN_DIR/head-conversion.json" && -s "$RUN_DIR/mtp3-baseline-source.txt" && -s "$formal/summary.tsv" ]]
        export AGENTX_MTP3_BASELINE=$(cat "$RUN_DIR/mtp3-baseline-source.txt")
        for group in 0123 4567; do
            [[ ! -e "$RUN_DIR/$group/fixed" ]] || { echo "Fixed-tree results already exist for $group"; exit 2; }
        done
    else
        [[ ! -e "$RUN_DIR/0123/official" ]] || { echo 'Official results already exist; use a fresh campaign directory'; exit 2; }
    fi
    cp agentx-f616-progress.py "$RUN_DIR/progress.py"
    mkdir -p "$RUN_DIR/0123" "$RUN_DIR/4567"
    snapshot=$(timeout 15s npu-smi info)
    lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
    mkdir -p "$lock_dir"
    cards=(0 1 2 3)
    if [[ "$mode" != official ]]; then cards+=(4 5 6 7); fi
    for card in "${cards[@]}"; do
        grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<<"$snapshot" || { echo "Card $card is not idle"; exit 2; }
        flock -n "$lock_dir/npu${card}.lock" true || { echo "Card $card is locked"; exit 2; }
    done
    echo "Selected cards idle and unlocked: ${cards[*]}"
    # Reuse the exact previously prevalidated tree manifest when available.
    old_fixed=$(cat "$WORK/results/latest-pr28-agentx-fixed32-orthrus.txt" 2>/dev/null || true)
    if [[ ! -e "$RUN_DIR/expected-fixed-trees.json" && -n "$old_fixed" && -s "$old_fixed/formal-c32/orthrus-run/orthrus/c32/fixed-trees.json" ]]; then
        cp "$old_fixed/formal-c32/orthrus-run/orthrus/c32/fixed-trees.json" "$RUN_DIR/expected-fixed-trees.json"
    fi
    mkdir -p "$BENCH_STATE"
    exec 6>"$BENCH_STATE/pr28-bootstrap.lock"
    flock -w 900 6
    if [[ ! -f "$BENCH_STATE/serving-$CORE_SOURCE_REV/$PYPTO_SUBDIR/run.sh" || ! -s "$BENCH_STATE/pypto-image" ]]; then
        PYPTO_REV="$CORE_SOURCE_REV" PYPTO_REPO="$BENCH_STATE/serving-$CORE_SOURCE_REV" bash setup.sh
    fi
    [[ $(git -C "$BENCH_STATE/serving-$CORE_SOURCE_REV" rev-parse HEAD) == "$CORE_SOURCE_REV" ]]
    git -C "$BENCH_STATE/serving-$CORE_SOURCE_REV" diff --quiet HEAD -- "$PYPTO_SUBDIR"
    export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
    head=$(bash prepare-head.sh)
    cmp "$head/conversion.json" "$PRIOR_AGENTX_C32/head-conversion.json"
    if [[ "$mode" == fixed ]]; then
        cmp "$head/conversion.json" "$RUN_DIR/head-conversion.json"
    else
        cp "$head/conversion.json" "$RUN_DIR/head-conversion.json"
    fi
    printf '%s\n' "$head" >"$RUN_DIR/head-path.txt"
    bash setup-aiperf.sh agentx
    python3 agentx-pr28-reuse.py "$AGENTX_MTP3_BASELINE" "$trace" "$MODEL_ROOT" --concurrency 32
    if [[ "$mode" != fixed ]]; then
        printf '%s\n' "$AGENTX_MTP3_BASELINE" >"$RUN_DIR/mtp3-baseline-source.txt"
    fi
    flock -u 6; exec 6>&-
    cpu_a=$(python3 cpu_layout.py 0123)
    if [[ "$mode" == official ]]; then
        TP4_EVAL_CPUSET="$cpu_a" taskset -c "$cpu_a" bash "$0" 0123 official >"$RUN_DIR/0123/driver.log" 2>&1
        echo 'Official 1800s trial complete. Awaiting manual fixed-tree launch.'
        exit 0
    fi
    cpu_b=$(python3 cpu_layout.py 4567)
    TP4_EVAL_CPUSET="$cpu_a" taskset -c "$cpu_a" bash "$0" 0123 "$mode" >>"$RUN_DIR/0123/driver.log" 2>&1 &
    pid_a=$!
    TP4_EVAL_CPUSET="$cpu_b" taskset -c "$cpu_b" bash "$0" 4567 "$mode" >>"$RUN_DIR/4567/driver.log" 2>&1 &
    pid_b=$!
    printf 'Group drivers: 0123=%s 4567=%s\n' "$pid_a" "$pid_b"
    rc_a=0; rc_b=0
    wait "$pid_a" || rc_a=$?
    wait "$pid_b" || rc_b=$?
    printf '0123=%s 4567=%s\n' "$rc_a" "$rc_b"
    (( rc_a == 0 && rc_b == 0 ))
    exit
fi

case "$1" in
    0123) export NPU_DEVICES=0,1,2,3 AGENTX_PORT=38070 HCCL_IF_BASE_PORT=41000
          export HCCL_HOST_SOCKET_PORT_RANGE=41000-41099 HCCL_NPU_SOCKET_PORT_RANGE=41100-41199
          export CORE_AGENTX_SERVER_SLOTS=32 CORE_GROUPED_CLOSED=1 ;;
    4567) export NPU_DEVICES=4,5,6,7 AGENTX_PORT=39070 HCCL_IF_BASE_PORT=42000
          export HCCL_HOST_SOCKET_PORT_RANGE=42000-42099 HCCL_NPU_SOCKET_PORT_RANGE=42100-42199
          export CORE_AGENTX_SERVER_SLOTS=8 CORE_GROUPED_CLOSED=0 ;;
    *) exit 2 ;;
esac
root=$RUN_DIR
group="$root/$1"
export TP4_BOUND_CPUS="${TP4_EVAL_CPUSET:?Must be launched from the all-idle dual campaign}"
export TMPDIR="$group/tmp" AGENTX_MMAP_CACHE_DIR="$BENCH_STATE/aiperf/mmap-$1"
mkdir -p "$TMPDIR" "$AGENTX_MMAP_CACHE_DIR"
export ORTHRUS_HEAD=$(cat "$root/head-path.txt")
export CORE_PAGED_HISTORY_NZ=1 CORE_DRAFT_WINDOW_TOKENS=8192 CORE_DRAFT_WINDOW_POLICY=mean
export AGENTX_CONCURRENCY=32 AGENTX_ARM=orthrus
exec 7>"$group/.agentx-campaign.lock"
flock -n 7
trap 'code=$?; if (( code )); then printf "FAILED\t%s\n" "$code" >>"$group/status.tsv"; fi' EXIT
run_case() {
    local dir=$1 kv=$2 duration=$3 probe=$4 fixed=$5
    mkdir -p "$dir"
    RUN_DIR="$dir" CORE_AGENTX_KV_BUDGET="$kv" AGENTX_DURATION_SECONDS="$duration" \
        AGENTX_PROBE="$probe" AGENTX_FIXED32="$fixed" bash run-agentx.sh 16
}
status() { printf '%s\n' "$*" | tee -a "$group/status.tsv"; }
kv=1638400
if [[ "$1" == 0123 && "${2:-launch}" != fixed ]]; then
    formal="$group/official/formal-c32"
    mkdir -p "$formal"
    ln -s "$AGENTX_MTP3_BASELINE/formal-c32/mtp3" "$formal/mtp3"
    status '1800s RUNNING'
    run_case "$formal/orthrus-run" "$kv" 1800 0 0
    ln -s orthrus-run/orthrus "$formal/orthrus"
    AGENTX_DURATION_SECONDS=1800 python3 blueprint-agentx.py --summarize "$formal" --historical-cross-quartet
    python3 agentx-pr28-report.py "$formal" | tee "$formal/summary.tsv"
    python3 agentx-f616-gate.py "$formal/orthrus" "$formal/gate.json" --baseline "$AGENTX_MTP3_BASELINE" --trace "$trace" --model "$MODEL_ROOT"
    status '1800s PASS; fixed32 gate passed'
    if [[ "${2:-launch}" == official ]]; then exit 0; fi
elif [[ "$1" == 4567 ]]; then
    for candidate in 1703936 1638400; do
        probe="$group/probe-$candidate"
        status "KV $candidate PROBE_RUNNING"
        if run_case "$probe" "$candidate" 300 1 0 &&
            python3 agentx-f616-gate.py "$probe/orthrus" "$probe/gate.json" --probe --kv "$candidate"; then
            kv=$candidate
            status "KV $candidate PROBE_PASS"
            break
        fi
        status "KV $candidate PROBE_FAILED"
        if [[ "$candidate" == 1638400 ]]; then exit 1; fi
    done
fi
printf '%s\n' "$kv" >"$group/orthrus-kv.txt"
fixed="$group/fixed/formal-c32"
mkdir -p "$fixed/orthrus-run"
if [[ -f "$root/expected-fixed-trees.json" ]]; then
    cp "$root/expected-fixed-trees.json" "$fixed/orthrus-run/expected-fixed-trees.json"
fi
status "FIXED32 RUNNING slots=$CORE_AGENTX_SERVER_SLOTS KV=$kv"
run_case "$fixed/orthrus-run" "$kv" 172800 0 1
ln -s orthrus-run/orthrus "$fixed/orthrus"
python3 agentx-report-html.py "$group/fixed" --out "$group/fixed/agentx-32trees.html"
status 'FIXED32 PASS'
