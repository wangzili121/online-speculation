#!/usr/bin/env bash
# Manual, independent official and fixed-tree runs of the final node7 quartet.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode=${1:?Usage: bash run-agentx-final.sh official|fixed}
case "$mode" in official|fixed) ;; *) exit 2 ;; esac
[[ $(hostname -s) == node7 ]] || { echo 'This entrypoint is restricted to node7'; exit 2; }
[[ "${NPU_DEVICES:-0,1,2,3}" == 0,1,2,3 ]] || { echo 'Only physical cards 0-3 are allowed'; exit 2; }
: "${RUN_DIR:?Set a fresh result directory}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export BENCH_STATE="$WORK/tp4-deepspec"
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B HEAD_PT=/workspace/models/wangzili/best_tpf_draft
export PYPTO_URL=https://github.com/wangzili121/Qwen3.8-27B.git
export CORE_ULTIMATE=1 CORE_ULTIMATE_REV=1a5426883d7820c0ebd17d40c92b8218718e0e89
export CORE_PR28=1 CORE_PR27=1 CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1 CORE_ULTIMATE_MATCHED=0
unset CORE_DYNAMIC_QUICK CORE_PR28_AGENTX_DUAL_F616 CORE_PR28_AGENTX_PREFIX_FIX CORE_PR28_AGENTX_NEXT_REV CORE_PR28_RING_FIX
unset CORE_ORTHRUS_BASELINE CORE_RETAKE_BASELINE CORE_AGENTX_BASELINE CORE_MTP_BASELINE CORE_MTP_MATCH_LENGTH CORE_REQUIRE_MTP_REUSE CORE_RETAKE_NEW_HEAD
unset CORE_PREFILL_RETAKE CORE_BALANCED_RETAKE CORE_PR27_SMOKE TP4_HOST_PROFILE TP4_MTP_PREFILL_PRESSURE PYPTO_REV PYPTO_REPO ORTHRUS_HEAD
unset ORTHRUS_WIDTH_CALIBRATION ORTHRUS_DRAFT_BLOCK_ROWS
export TP4_ORTHRUS_COMPACT_HEAP=1 TP4_ORTHRUS_SHARDED_EMBEDDING=1 TP4_ORTHRUS_RESERVE_PREFILL=0 TP4_ORTHRUS_HOST_PREFIX_MIRROR=0
export ORTHRUS_DYNAMIC_BLOCK=1 ORTHRUS_ENTROPY_WAVE_PACKING=1
export CORE_PR28_AGENTX_FIXED=1 CORE_AGENTX_SERVER_SLOTS=32 CORE_AGENTX_KV_BUDGET=1835008 CORE_GROUPED_CLOSED=1
export CORE_PAGED_HISTORY_NZ=1 CORE_DRAFT_WINDOW_TOKENS=8192 CORE_DRAFT_WINDOW_POLICY=mean
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 MAX_JOBS=8
export NPU_DEVICES=0,1,2,3 PORT=38070 AGENTX_PORT=38070 HCCL_IF_BASE_PORT=41000
export HCCL_HOST_SOCKET_PORT_RANGE=41000-41099 HCCL_NPU_SOCKET_PORT_RANGE=41100-41199
export AGENTX_CONCURRENCY=32 AGENTX_ARM=orthrus AGENTX_PROBE=0 AGENTX_LIGHT_CAPTURE=1
export AGENTX_CLIENT_RECEIPT=client-pr28 AGENTX_TRACE_RECEIPT=trace-weka-256k.json AGENTX_PREFIX_ENTRIES=64
export AGENTX_MMAP_CACHE_DIR="$BENCH_STATE/aiperf/mmap-0123"
export AGENTX_FIXED32=0 AGENTX_DURATION_SECONDS=1800
if [[ "$mode" == fixed ]]; then export AGENTX_FIXED32=1 AGENTX_DURATION_SECONDS=172800; fi
source ./pins.sh
export PREVIOUS_AGENTX=${PREVIOUS_AGENTX:-$(cat "$WORK/results/latest-agentx-f616-dual.txt")}
export DYNAMIC_AGENTX=${DYNAMIC_AGENTX:-$WORK/results/tp4-dynamic-6780-20261223-161849-GwUDCS}
previous="$PREVIOUS_AGENTX/0123/official/formal-c32"
mkdir -p "$RUN_DIR/tmp"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
export TMPDIR="$RUN_DIR/tmp"
if [[ "${2:-}" != bound ]]; then
    export TP4_EVAL_CPUSET=$(cat "$previous/orthrus-run/cpuset.txt")
    [[ "$TP4_EVAL_CPUSET" =~ ^[0-9,]+$ ]]
    exec taskset -c "$TP4_EVAL_CPUSET" bash "$0" "$mode" bound
fi
export TP4_BOUND_CPUS="$TP4_EVAL_CPUSET"
exec 8>"$RUN_DIR/.final-agentx.lock"
flock -n 8 || { echo 'Campaign already running'; exit 2; }
status() { printf '%s\t%s\n' "$mode" "$1" | tee -a "$RUN_DIR/status.tsv"; }
trap 'code=$?; if (( code )); then status FAILED; fi' EXIT
if [[ "$mode" == official ]]; then cp agentx-final-report.py "$RUN_DIR/progress.py"; else cp agentx-fixed32-progress.py "$RUN_DIR/progress.py"; fi
status SETUP
# Read only the assigned cards' state; never open the other quartet's lock files.
snapshot=$(timeout 15s npu-smi info)
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
mkdir -p "$lock_dir" "$AGENTX_MMAP_CACHE_DIR"
for c in 0 1 2 3; do
    grep -Eq "No running processes found in NPU ${c}([[:space:]|]|$)" <<<"$snapshot" || { echo "Card $c is not idle"; exit 2; }
    flock -n "$lock_dir/npu${c}.lock" true || { echo "Card $c is locked"; exit 2; }
done
# Fetch just the immutable final serving revision. Retain the existing client and runtime.
export PYPTO_IMAGE=$(cat "$BENCH_STATE/pypto-image")
repo="$BENCH_STATE/serving-$CORE_SOURCE_REV"
mkdir -p "$repo"
exec 6>"$BENCH_STATE/final-1a54268-source.lock"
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
flock -u 6; exec 6>&-
bash setup.sh --check-runtime "$PYPTO_IMAGE"
export ORTHRUS_HEAD=$(bash prepare-head.sh)
cmp "$ORTHRUS_HEAD/conversion.json" "$PREVIOUS_AGENTX/head-conversion.json"
cmp "$ORTHRUS_HEAD/conversion.json" "$DYNAMIC_AGENTX/head-conversion.json"
cp "$ORTHRUS_HEAD/conversion.json" "$RUN_DIR/head-conversion.json"
trace="$BENCH_STATE/aiperf/$AGENTX_TRACE_RECEIPT"
[[ -s "$trace" && -s "$BENCH_STATE/aiperf/$AGENTX_CLIENT_RECEIPT" ]]
client=$(cat "$BENCH_STATE/aiperf/$AGENTX_CLIENT_RECEIPT")
[[ -f "$client/.ready" ]]
base=$(cat "$PREVIOUS_AGENTX/mtp3-baseline-source.txt")
python3 agentx-pr28-reuse.py "$base" "$trace" "$MODEL_ROOT" --concurrency 32
formal="$RUN_DIR/formal-c32"
mkdir -p "$formal/orthrus-run"
[[ ! -e "$formal/orthrus-run/orthrus/c32/validation.json" ]] || { echo 'Result already exists; use a new run directory'; exit 2; }
if [[ "$mode" == official ]]; then
    prior_final=$(cat "$WORK/results/latest-agentx-1599444-official.txt")
    python3 agentx-final-report.py "$RUN_DIR" --prepare "$base/formal-c32" "$previous" "$DYNAMIC_AGENTX/agentx/formal-c32" "$prior_final/formal-c32"
    ln -sfn "$base/formal-c32/mtp3" "$formal/mtp3"
else
    official=$(cat "$WORK/results/latest-agentx-1a54268-official.txt")
    cmp "$RUN_DIR/head-conversion.json" "$official/head-conversion.json"
    python3 - "$official/formal-c32/orthrus/c32/validation.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); assert r['valid'] and r['submission_valid'] and r.get('host_prefix_mirror_zero') is True, 'Official 1800s has not passed with zero host copies'
PY
    manifest="$PREVIOUS_AGENTX/0123/fixed/formal-c32/orthrus-run/orthrus/c32/fixed-trees.json"
    if [[ -s "$manifest" ]]; then cp "$manifest" "$formal/orthrus-run/expected-fixed-trees.json"; fi
fi
status RUNNING
rc=0
RUN_DIR="$formal/orthrus-run" bash run-agentx.sh 16 || rc=$?
ln -sfn orthrus-run/orthrus "$formal/orthrus"
if [[ "$mode" == official && -s "$formal/orthrus/c32/validation.json" ]]; then
    python3 blueprint-agentx.py --summarize "$formal" --historical-cross-quartet || rc=$?
    python3 agentx-final-report.py "$RUN_DIR" --write || rc=$?
elif [[ "$mode" == fixed && "$rc" == 0 ]]; then
    python3 agentx-report-html.py "$RUN_DIR" --out "$RUN_DIR/agentx-32trees.html" || rc=$?
fi
(( rc == 0 )) || exit "$rc"
status PASS
# The official process always exits here; fixed requires a separate explicit launch.
