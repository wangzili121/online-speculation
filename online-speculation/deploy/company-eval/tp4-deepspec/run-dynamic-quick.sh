#!/usr/bin/env bash
# One TP4 quartet: official AgentX followed by six selected natural-EOS cells.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
export CORE_PR28=1 CORE_PR27=1 CORE_DYNAMIC_QUICK=1 CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1
unset CORE_PR28_AGENTX_FIXED CORE_PR28_AGENTX_DUAL_F616 CORE_PR28_AGENTX_PREFIX_FIX CORE_PR28_AGENTX_NEXT_REV
unset CORE_ORTHRUS_BASELINE CORE_RETAKE_BASELINE CORE_MTP_BASELINE CORE_AGENTX_BASELINE CORE_MTP_MATCH_LENGTH CORE_REQUIRE_MTP_REUSE CORE_RETAKE_NEW_HEAD
unset CORE_PREFILL_RETAKE CORE_BALANCED_RETAKE CORE_PR27_SMOKE CORE_PR28_RING_FIX TP4_HOST_PROFILE TP4_MTP_PREFILL_PRESSURE PYPTO_REV PYPTO_REPO ORTHRUS_HEAD
unset ORTHRUS_WIDTH_CALIBRATION ORTHRUS_DRAFT_BLOCK_ROWS
export ORTHRUS_DYNAMIC_BLOCK=1 ORTHRUS_ENTROPY_WAVE_PACKING=1
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 MAX_JOBS=8
export NPU_DEVICES=0,1,2,3 PORT=38070 AGENTX_PORT=38070 HCCL_IF_BASE_PORT=41000
export HCCL_HOST_SOCKET_PORT_RANGE=41000-41099 HCCL_NPU_SOCKET_PORT_RANGE=41100-41199
export LONG_VERIFY_WIDTH=16 DEEPSPEC_VERIFY_WIDTH=16 AGENTX_FIXED32=0 AGENTX_PROBE=0
source ./pins.sh
: "${RUN_DIR:?Select a fresh result directory}"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
export PREVIOUS_AGENTX=${PREVIOUS_AGENTX:-$(cat "$WORK/results/latest-agentx-f616-dual.txt")}
export PRIOR_HEAD=${PRIOR_HEAD:-$(cat "$WORK/results/latest-pr28-new-head.txt")}
export REMAINING_HEAD=${REMAINING_HEAD:-$(cat "$WORK/results/latest-pr28-remaining.txt")}
previous="$PREVIOUS_AGENTX/0123/official/formal-c32"
# Reuse the CPU mask already measured for 0-3; no topology or occupancy query for 4-7.
if [[ "${1:-}" != bound ]]; then
    export TP4_EVAL_CPUSET=$(cat "$previous/orthrus-run/cpuset.txt")
    [[ "$TP4_EVAL_CPUSET" =~ ^[0-9,]+$ ]]
    exec taskset -c "$TP4_EVAL_CPUSET" bash "$0" bound
fi
export TP4_BOUND_CPUS="$TP4_EVAL_CPUSET" TMPDIR="$RUN_DIR/tmp"
mkdir -p "$TMPDIR"
exec 8>"$RUN_DIR/.dynamic-quick.lock"
flock -n 8 || { echo 'Campaign already running'; exit 2; }
cp agentx-dynamic-quick-report.py "$RUN_DIR/progress.py"
status() { printf '%s\t%s\n' "$1" "$2" | tee -a "$RUN_DIR/status.tsv"; }
trap 'code=$?; if (( code )); then status campaign FAILED; fi' EXIT
status setup RUNNING
# Verify only the assigned quartet's idle state and locks.
snapshot=$(timeout 15s npu-smi info)
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
mkdir -p "$lock_dir"
for card in 0 1 2 3; do
    grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<<"$snapshot" || { echo "Card $card is not idle"; exit 2; }
    flock -n "$lock_dir/npu${card}.lock" true || { echo "Card $card is locked"; exit 2; }
done
# Only fetch the new, revision-addressed tree. Leave the active campaign's sources,
# tokenizer, AIPerf environment, image receipt and 4-7 caches alone.
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
repo="$BENCH_STATE/serving-$CORE_SOURCE_REV"
mkdir -p "$repo"
exec 6>"$BENCH_STATE/dynamic-6780-source.lock"
flock -w 120 6
if [[ ! -d "$repo/.git" ]]; then git init -q "$repo"; fi
if ! git -C "$repo" cat-file -e "$CORE_SOURCE_REV^{commit}" 2>/dev/null; then
    git -C "$repo" -c http.version=HTTP/1.1 fetch --depth 1 "$PYPTO_URL" "$CORE_SOURCE_REV"
fi
if [[ $(git -C "$repo" rev-parse HEAD 2>/dev/null || true) != "$CORE_SOURCE_REV" ]]; then
    git -C "$repo" checkout --detach "$CORE_SOURCE_REV"
fi
[[ $(git -C "$repo" rev-parse HEAD) == "$CORE_SOURCE_REV" ]]
git -C "$repo" diff --quiet HEAD -- "$PYPTO_SUBDIR"
[[ $(cat "$repo/$PYPTO_SUBDIR/pypto.pin") == "$PYPTO_CORE_PIN" ]]
[[ $(git -C "$BENCH_STATE/serving-$PR27_SOURCE_REV" rev-parse HEAD) == "$PR27_SOURCE_REV" ]]
flock -u 6; exec 6>&-
bash setup.sh --check-runtime "$PYPTO_IMAGE"
export CORE_FROZEN_HEAD=$(bash prepare-head.sh)
cmp "$CORE_FROZEN_HEAD/conversion.json" "$PREVIOUS_AGENTX/head-conversion.json"
cmp "$CORE_FROZEN_HEAD/conversion.json" "$PRIOR_HEAD/head-conversion.json"
cmp "$CORE_FROZEN_HEAD/conversion.json" "$REMAINING_HEAD/head-conversion.json"
cp "$CORE_FROZEN_HEAD/conversion.json" "$RUN_DIR/head-conversion.json"
export ORTHRUS_HEAD="$CORE_FROZEN_HEAD"
export AGENTX_LIGHT_CAPTURE=1 AGENTX_CLIENT_RECEIPT=client-pr28 AGENTX_TRACE_RECEIPT=trace-weka-256k.json AGENTX_PREFIX_ENTRIES=64
export AGENTX_MMAP_CACHE_DIR="$BENCH_STATE/aiperf/mmap-0123"
mkdir -p "$AGENTX_MMAP_CACHE_DIR"
trace="$BENCH_STATE/aiperf/$AGENTX_TRACE_RECEIPT"
[[ -s "$trace" && -s "$BENCH_STATE/aiperf/$AGENTX_CLIENT_RECEIPT" ]]
client=$(cat "$BENCH_STATE/aiperf/$AGENTX_CLIENT_RECEIPT")
[[ -f "$client/.ready" ]]
base=$(cat "$PREVIOUS_AGENTX/mtp3-baseline-source.txt")
python3 agentx-pr28-reuse.py "$base" "$trace" "$MODEL_ROOT" --concurrency 32
status setup PASS

formal="$RUN_DIR/agentx/formal-c32"
mkdir -p "$formal"
ln -s "$base/formal-c32/mtp3" "$formal/mtp3"
ln -s orthrus-run/orthrus "$formal/orthrus"
status AgentX RUNNING
# Official scenario includes its normal warmup, unlike fixed-tree replay.
a_rc=0
RUN_DIR="$formal/orthrus-run" AGENTX_CONCURRENCY=32 AGENTX_ARM=orthrus \
 CORE_PR28_AGENTX_FIXED=1 CORE_AGENTX_SERVER_SLOTS=32 CORE_AGENTX_KV_BUDGET=1638400 \
 CORE_GROUPED_CLOSED=1 CORE_PAGED_HISTORY_NZ=1 CORE_DRAFT_WINDOW_TOKENS=8192 CORE_DRAFT_WINDOW_POLICY=mean \
 AGENTX_DURATION_SECONDS=1800 bash run-agentx.sh 16 || a_rc=$?
if [[ -s "$formal/orthrus/c32/validation.json" ]]; then
    AGENTX_DURATION_SECONDS=1800 python3 blueprint-agentx.py --summarize "$formal" --historical-cross-quartet || a_rc=$?
    if [[ -s "$formal/summary.json" ]]; then
        python3 agentx-dynamic-quick-report.py "$RUN_DIR" --agentx "$previous" || a_rc=$?
    fi
fi
if (( a_rc == 0 )); then status AgentX PASS; else status AgentX FAILED; fi

# Short and 32K cells use the same frozen fixtures, shared serving limits, and
# historical PR28 MTP3 results. Dynamic 32K needs the source-calibrated Mean64
# compact-heap profile. C32 Alpaca has no new-head baseline, so measure PR28 once.
export AGENTX_LIGHT_CAPTURE=0
unset CORE_AGENTX_SERVER_SLOTS CORE_AGENTX_KV_BUDGET CORE_PR28_AGENTX_FIXED
stage() {
    local name=$1 suite=$2 counts=$3 selected=$4 source=$5 reuse=$6
    local grouped=0 window=0 policy=tail nz=0 ring=0 expected=""
    if [[ "$counts" == 16 || "$counts" == 32 ]]; then grouped=1; fi
    if [[ "$suite" == speed ]]; then window=8192; policy=mean; nz=1; ring=1; fi
    local dest="$RUN_DIR/cells/$name"
    if [[ "$reuse" == 1 ]]; then expected=$source; fi
    status "$name" RUNNING
    if RUN_DIR="$dest" CONCURRENCY="$counts" CORE_CELLS="$selected" CORE_FIXTURE="$source/fixture.json" \
        CORE_REPLAY_FIXTURE="$source/fixture.json" CORE_RETAKE_BASELINE="$expected" CORE_REQUIRE_MTP_REUSE="$reuse" \
        CORE_GROUPED_CLOSED="$grouped" CORE_PAGED_HISTORY_NZ="$nz" CORE_DRAFT_WINDOW_TOKENS="$window" \
        CORE_DRAFT_WINDOW_POLICY="$policy" CORE_PR28_RING_FIX="$ring" bash run-core.sh full "$suite"; then
        local subdir="$suite-full"
        if [[ "$suite" == speed ]]; then subdir="$subdir-w16"; fi
        local result
        result=$(cat "$dest/$subdir/c${counts//,/-}/resource-status.txt") || { status "$name" FAILED; return 1; }
        status "$name" "$result"
        [[ "$result" == PASS ]] || return 1
        return 0
    fi
    status "$name" FAILED
    return 1
}
weak8="$PRIOR_HEAD/deepspec/weak-low/deepspec-full/c1-4-8"
weak16="$PRIOR_HEAD/deepspec/weak-c16/deepspec-full/c16"
high32="$PRIOR_HEAD/speed/high-32k-c4-8/speed-full-w16/c4-8"
low32="$REMAINING_HEAD/speed/low-32k-c4-8/speed-full-w16/c4-8"
b_rc=0
stage alpaca-c8 deepspec 8 alpaca/c8 "$weak8" 1 || b_rc=1
stage alpaca-c16 deepspec 16 alpaca/c16 "$weak16" 1 || b_rc=1
stage alpaca-c32 deepspec 32 alpaca/c32 "$weak8" 0 || b_rc=1
stage speed-high speed 4,8 throughput_32k-high_entropy/c4,throughput_32k-high_entropy/c8 "$high32" 1 || b_rc=1
stage speed-low speed 8 throughput_32k-low_entropy/c8 "$low32" 1 || b_rc=1
python3 agentx-dynamic-quick-report.py "$RUN_DIR" --cells
if (( a_rc || b_rc )); then exit 1; fi
status campaign PASS
