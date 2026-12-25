#!/usr/bin/env bash
# Final fork revision required. Host A: fixed-tree AgentX; host B: paired equal-length benchmarks.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode=${1:?Usage: bash run-ultimate.sh benchmark|agentx}
node=$(hostname -s)
case "$mode/$node" in
 benchmark/node8|agentx/node7) ;;
 *) echo "Expected benchmark on node8 or agentx on node7 (got $mode/$node)" >&2; exit 2 ;;
esac
: "${RUN_DIR:?Set a campaign directory}"
export CORE_ULTIMATE_REV=1a5426883d7820c0ebd17d40c92b8218718e0e89
export TP4_ORTHRUS_HOST_PREFIX_MIRROR=0
export CORE_ULTIMATE=1 CORE_PR28=1 CORE_PR27=1 CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1
unset CORE_DYNAMIC_QUICK CORE_PR28_AGENTX_FIXED CORE_PR28_AGENTX_DUAL_F616 CORE_PR28_AGENTX_PREFIX_FIX CORE_PR28_AGENTX_NEXT_REV
unset CORE_PREFILL_RETAKE CORE_BALANCED_RETAKE CORE_PR28_RING_FIX CORE_MTP_MATCH_LENGTH CORE_ORTHRUS_BASELINE CORE_MTP_BASELINE CORE_RETAKE_BASELINE CORE_AGENTX_BASELINE CORE_REQUIRE_MTP_REUSE CORE_RETAKE_NEW_HEAD CORE_PR27_SMOKE
unset ORTHRUS_WIDTH_CALIBRATION ORTHRUS_DRAFT_BLOCK_ROWS TP4_ORTHRUS_RESERVE_PREFILL TP4_HOST_PROFILE TP4_MTP_PREFILL_PRESSURE PYPTO_REV PYPTO_REPO
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
old_state="$WORK/tp4-deepspec"
if [[ "$mode" == agentx ]]; then
    export BENCH_STATE=${BENCH_STATE:-$old_state}
else
    export BENCH_STATE=${BENCH_STATE:-$WORK/tp4-ultimate-$node}
fi
image_receipt="$BENCH_STATE/pypto-image"
if [[ ! -s "$image_receipt" ]]; then image_receipt="$old_state/pypto-image"; fi
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$image_receipt")}
export PYPTO_IMAGE=$(docker image inspect --format '{{.Id}}' "$PYPTO_IMAGE")
export BENCH_PYTHON=${BENCH_PYTHON:-python3}
export NPU_DEVICES=${NPU_DEVICES:-0,1,2,3}
case "$NPU_DEVICES" in
 0,1,2,3) export PORT=38070 AGENTX_PORT=38070 HCCL_IF_BASE_PORT=41000 HCCL_HOST_SOCKET_PORT_RANGE=41000-41099 HCCL_NPU_SOCKET_PORT_RANGE=41100-41199 ;;
 4,5,6,7) export PORT=39070 AGENTX_PORT=39070 HCCL_IF_BASE_PORT=42000 HCCL_HOST_SOCKET_PORT_RANGE=42000-42099 HCCL_NPU_SOCKET_PORT_RANGE=42100-42199 ;;
 *) echo 'Expected one complete physical quartet'; exit 2 ;;
esac
if [[ "${TP4_ACCEPTANCE_8688:-0}" == 1 ]]; then
    export PORT=auto AGENTX_PORT=auto
fi
group=${ULTIMATE_GROUP:-}
if [[ -n "$group" ]]; then
    [[ "$mode" == benchmark && "$group" == "${NPU_DEVICES//,/}" ]] || { echo 'Invalid dual benchmark group'; exit 2; }
    export PYPTO_CACHE_DIR="$BENCH_STATE/jit"
    if [[ "$group" == 4567 ]]; then export PYPTO_CACHE_DIR="$BENCH_STATE/jit-4567"; fi
fi
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 MAX_JOBS=8
export ORTHRUS_DYNAMIC_BLOCK=1 ORTHRUS_ENTROPY_WAVE_PACKING=1 CORE_GROUPED_CLOSED=1
export LONG_VERIFY_WIDTH=16 DEEPSPEC_VERIFY_WIDTH=16
export CORE_ULTIMATE_MATCHED=0
if [[ "$mode" == benchmark ]]; then export CORE_ULTIMATE_MATCHED=1; fi
if [[ "${TP4_ACCEPTANCE_8688:-0}" == 1 ]]; then
    export AGENTX_FIFO_COMPARE=1 CORE_ULTIMATE_REV=8688d8337de4c776bf4818ff343775e0ffd3b249
    unset TP4_ORTHRUS_SCHEDULE_MODE TP4_ORTHRUS_DECODE_QUOTA_MIN TP4_ORTHRUS_MAX_OVERTAKES TP4_ORTHRUS_HARD_WAIT_S
    unset CORE_DEEPSPEC_WIDE_RETAKE CORE_AGENTX_SCHED_COMPARE AGENTX_SEALED AGENTX_DIAG AGENTX_SCHED_ARM
    if [[ "$mode" == agentx ]]; then
        [[ "$NPU_DEVICES" == 0,1,2,3 ]] || exit 2
        export CORE_AGENTX_SCHED_COMPARE=1 AGENTX_SEALED=1 AGENTX_DIAG=1 AGENTX_SCHED_ARM=bounded
    fi
fi
source ./pins.sh
mkdir -p "$RUN_DIR/tmp" "$BENCH_STATE"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
export TMPDIR="$RUN_DIR/tmp"
if [[ "${2:-}" != bound ]]; then
    export TP4_EVAL_CPUSET=$(python3 cpu_layout.py "${NPU_DEVICES//,/}")
    exec taskset -c "$TP4_EVAL_CPUSET" bash "$0" "$mode" bound
fi
export TP4_BOUND_CPUS="$TP4_EVAL_CPUSET"
exec 8>"$RUN_DIR/.ultimate.lock"
flock -n 8 || { echo 'Ultimate campaign active'; exit 2; }
if [[ -s "$RUN_DIR/revision.txt" ]]; then
    [[ $(cat "$RUN_DIR/revision.txt") == "$CORE_SOURCE_REV" ]] || { echo 'Cannot resume using a different revision'; exit 2; }
else
    printf '%s\n' "$CORE_SOURCE_REV" >"$RUN_DIR/revision.txt"
fi
printf '%s\n' "$mode" >"$RUN_DIR/mode.txt"
if [[ -n "$group" ]]; then printf '%s\n' "$group" >"$RUN_DIR/group.txt"; fi
status() { printf '%s\t%s\n' "$1" "$2" | tee -a "$RUN_DIR/status.tsv"; }
trap 'rc=$?; if (( rc )); then status campaign FAILED; fi' EXIT
if [[ "$mode" == benchmark ]]; then cp ultimate-report.py "$RUN_DIR/progress.py"; else cp agentx-fixed32-progress.py "$RUN_DIR/progress.py"; fi
status setup RUNNING
# For a dual run, validate only the assigned quartet.
snapshot=$(timeout 15s npu-smi info)
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
mkdir -p "$lock_dir"
cards=(0 1 2 3 4 5 6 7)
if [[ -n "$group" ]]; then IFS=, read -ra cards <<<"$NPU_DEVICES"; fi
for c in "${cards[@]}"; do
    grep -Eq "No running processes found in NPU ${c}([[:space:]|]|$)" <<<"$snapshot" || { echo "Host card $c is busy"; exit 2; }
    flock -n "$lock_dir/npu${c}.lock" true || { echo "Host card $c is locked"; exit 2; }
done
# This host-specific state separates mutable setup and JIT directories even on shared storage.
revs=("$CORE_SOURCE_REV")
if [[ "$mode" == benchmark ]]; then revs+=("$PR27_SOURCE_REV"); fi
for rev in "${revs[@]}"; do
    if [[ ! -f "$BENCH_STATE/serving-$rev/$PYPTO_SUBDIR/run.sh" || ! -s "$BENCH_STATE/pypto-image" || ! -s "$HEAD_CONVERTER_DIR/serving/orthrus/checkpoint.py" ]]; then
        PYPTO_REV="$rev" PYPTO_REPO="$BENCH_STATE/serving-$rev" bash setup.sh
    fi
    [[ $(git -C "$BENCH_STATE/serving-$rev" rev-parse HEAD) == "$rev" ]]
    git -C "$BENCH_STATE/serving-$rev" diff --quiet HEAD -- "$PYPTO_SUBDIR"
done
if [[ -z "$group" || -z "${CORE_FROZEN_HEAD:-}" ]]; then
    export CORE_FROZEN_HEAD=$(bash prepare-head.sh)
fi
[[ -s "$CORE_FROZEN_HEAD/conversion.json" ]]
if [[ -f "$RUN_DIR/head-conversion.json" ]]; then cmp "$CORE_FROZEN_HEAD/conversion.json" "$RUN_DIR/head-conversion.json"; else cp "$CORE_FROZEN_HEAD/conversion.json" "$RUN_DIR/head-conversion.json"; fi
export ORTHRUS_HEAD="$CORE_FROZEN_HEAD"
status setup PASS

if [[ "$mode" == agentx ]]; then
    if [[ ! -s "$BENCH_STATE/aiperf/client-pr28" || ! -s "$BENCH_STATE/aiperf/trace-weka-256k.json" ]]; then bash setup-aiperf.sh agentx; fi
    export AGENTX_LIGHT_CAPTURE=1 AGENTX_FIXED32=1 AGENTX_CLIENT_RECEIPT=client-pr28 AGENTX_TRACE_RECEIPT=trace-weka-256k.json AGENTX_PREFIX_ENTRIES=64
    export CORE_PR28_AGENTX_FIXED=1 CORE_AGENTX_SERVER_SLOTS=32 CORE_AGENTX_KV_BUDGET=1835008
    export CORE_PAGED_HISTORY_NZ=1 CORE_DRAFT_WINDOW_TOKENS=8192 CORE_DRAFT_WINDOW_POLICY=mean
    export AGENTX_CONCURRENCY=32 AGENTX_ARM=orthrus AGENTX_DURATION_SECONDS=172800 AGENTX_PROBE=0
    dir="$RUN_DIR/formal-c32"
    mkdir -p "$dir/orthrus-run"
    if [[ -s "$dir/orthrus-run/orthrus/c32/validation.json" ]] && python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1])).get("valid"))' "$dir/orthrus-run/orthrus/c32/validation.json"; then
        ln -sfn orthrus-run/orthrus "$dir/orthrus"
        python3 agentx-report-html.py "$RUN_DIR" --out "$RUN_DIR/agentx-32trees.html"
        status agentx PASS; exit 0
    fi
    prior=$(cat "$WORK/results/latest-agentx-f616-dual.txt" 2>/dev/null || true)
    if [[ -n "$prior" && -s "$prior/head-conversion.json" ]]; then
        cmp "$prior/head-conversion.json" "$RUN_DIR/head-conversion.json"
        manifest="$prior/0123/fixed/formal-c32/orthrus-run/orthrus/c32/fixed-trees.json"
        if [[ -s "$manifest" ]]; then cp "$manifest" "$dir/orthrus-run/expected-fixed-trees.json"; fi
    fi
    [[ -s "$BENCH_STATE/aiperf/$AGENTX_TRACE_RECEIPT" && -s "$BENCH_STATE/aiperf/$AGENTX_CLIENT_RECEIPT" ]]
    if [[ "${TP4_ACCEPTANCE_8688:-0}" == 1 ]]; then
        previous=$(cat "$WORK/results/latest-agentx-1a54268-fixed32.txt")
        manifest="$previous/formal-c32/orthrus-run/orthrus/c32/fixed-trees.json"
        test -s "$manifest"
        cmp "$previous/head-conversion.json" "$RUN_DIR/head-conversion.json"
        cp "$manifest" "$dir/orthrus-run/expected-fixed-trees.json"
        export AGENTX_MMAP_CACHE_DIR="$BENCH_STATE/aiperf/mmap-0123"
        mkdir -p "$AGENTX_MMAP_CACHE_DIR"
    fi
    status agentx RUNNING
    rc=0
    RUN_DIR="$dir/orthrus-run" bash run-agentx.sh 16 || rc=$?
    if (( rc != 0 )); then exit "$rc"; fi
    ln -sfn orthrus-run/orthrus "$dir/orthrus"
    python3 agentx-report-html.py "$RUN_DIR" --out "$RUN_DIR/agentx-32trees.html"
    if [[ "${TP4_ACCEPTANCE_8688:-0}" == 1 ]]; then
        python3 acceptance-report.py agentx "$RUN_DIR"
    fi
    status agentx PASS
    exit 0
fi

: "${ULTIMATE_FIXTURES:=$WORK/ultimate-fixtures}"
python3 ultimate-fixtures.py "$ULTIMATE_FIXTURES" --seal
python3 ultimate-fixtures.py "$ULTIMATE_FIXTURES" --verify
export AGENTX_LIGHT_CAPTURE=0
counts=32,16,8,4,1
suites=(speed deepspec longswe)
if [[ "$group" == 0123 ]]; then suites=(speed deepspec); fi
if [[ "$group" == 4567 ]]; then suites=(speed longswe); fi
for suite in "${suites[@]}"; do
    case "$suite" in
        speed) names=(throughput_100k-high_entropy throughput_32k-high_entropy throughput_100k-low_entropy throughput_32k-low_entropy) ;;
        deepspec) names=(alpaca livecodebench arena-hard-v2 mt-bench aime25 gsm8k math500 humaneval mbpp) ;;
        longswe) names=(longswe-128k longswe-64k longswe-32k) ;;
    esac
    if [[ "$suite" == speed && "$group" == 0123 ]]; then names=(throughput_32k-high_entropy throughput_32k-low_entropy); fi
    if [[ "$suite" == speed && "$group" == 4567 ]]; then names=(throughput_100k-high_entropy throughput_100k-low_entropy); fi
    selected=""
    for d in "${names[@]}"; do
        for c in 32 16 8 4 1; do selected="${selected:+$selected,}$d/c$c"; done
    done
    window=8192; policy=mean; nz=1
    if [[ "$suite" == deepspec ]]; then window=0; policy=tail; nz=0; fi
    if [[ -f "$RUN_DIR/$suite/.ultimate-complete" ]]; then
        status "$suite" COMPLETE
        continue
    fi
    status "$suite" RUNNING
    # One long-lived MTP3 service, and one long-lived Orthrus service per suite.
    # On restart, all verified references and completed equal-length cells are reused.
    if RUN_DIR="$RUN_DIR/$suite" CONCURRENCY="$counts" CORE_CELLS="$selected" CORE_REPLAY_FIXTURE="$ULTIMATE_FIXTURES/$suite.json" \
        CORE_FIXTURE="$ULTIMATE_FIXTURES/$suite.json" CORE_PAGED_HISTORY_NZ="$nz" CORE_DRAFT_WINDOW_TOKENS="$window" \
        CORE_DRAFT_WINDOW_POLICY="$policy" bash run-core.sh full "$suite"; then
        touch "$RUN_DIR/$suite/.ultimate-complete"
        status "$suite" COMPLETE
    else
        status "$suite" FAILED
        exit 1
    fi
    python3 ultimate-report.py "$RUN_DIR" --write
done
python3 ultimate-report.py "$RUN_DIR" --write
status campaign PASS
