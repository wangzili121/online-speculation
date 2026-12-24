#!/usr/bin/env bash
# Node8 0123 only: new Orthrus C16/C32 against the previously measured equal-length MTP3.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $(hostname -s) == node8 ]] || { echo 'This retake only runs on node8'; exit 2; }
: "${RUN_DIR:?Set a retake directory}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export BENCH_STATE="$WORK/tp4-ultimate-node8"
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B HEAD_PT=/workspace/models/wangzili/best_tpf_draft
export CORE_ULTIMATE=1 CORE_PR28=1 CORE_PR27=1 CORE_ULTIMATE_MATCHED=1 CORE_DEEPSPEC_WIDE_RETAKE=1
export CORE_ULTIMATE_REV=85db479bc441bef70819ff92b30fce68e99d3615
export CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1 CORE_GROUPED_CLOSED=1 DEEPSPEC_VERIFY_WIDTH=16
export ORTHRUS_DYNAMIC_BLOCK=1 ORTHRUS_ENTROPY_WAVE_PACKING=1 TP4_ORTHRUS_HOST_PREFIX_MIRROR=0
export CORE_SUITE=deepspec ARM=orthrus CONCURRENCY=32,16 BENCH_SUITE=deepspec BLUEPRINT_PROFILE=short
export NPU_DEVICES=0,1,2,3 PORT=38070 HCCL_IF_BASE_PORT=41000
export HCCL_HOST_SOCKET_PORT_RANGE=41000-41099 HCCL_NPU_SOCKET_PORT_RANGE=41100-41199
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 MAX_JOBS=8
export PYPTO_CACHE_DIR="$BENCH_STATE/jit" AGENTX_LIGHT_CAPTURE=0
unset CORE_PR28_AGENTX_FIXED CORE_PR28_AGENTX_PREFIX_FIX CORE_PR28_AGENTX_NEXT_REV CORE_PR28_RING_FIX CORE_DYNAMIC_QUICK
unset CORE_PREFILL_RETAKE CORE_BALANCED_RETAKE CORE_PR27_SMOKE CORE_ORTHRUS_BASELINE CORE_RETAKE_BASELINE
unset CORE_REQUIRE_MTP_REUSE CORE_MTP_BASELINE DEEPSPEC_BASELINE_RUN LENGTH_REFERENCE CORE_MTP_MATCH_LENGTH
unset CORE_DRAFT_WINDOW_TOKENS CORE_DRAFT_WINDOW_POLICY CORE_PAGED_HISTORY_NZ DEEPSPEC_M64
unset TP4_ORTHRUS_COMPACT_HEAP TP4_ORTHRUS_SHARDED_EMBEDDING TP4_ORTHRUS_RESERVE_PREFILL TP4_HOST_PROFILE
unset ORTHRUS_DRAFT_BLOCK_ROWS ORTHRUS_WIDTH_CALIBRATION PYPTO_ORTHRUS_CACHE_TASK_ARGS PYPTO_REPO PYPTO_REV BENCH_IMAGE
source ./pins.sh
export PYPTO_REV="$CORE_SOURCE_REV" PYPTO_REPO="$BENCH_STATE/serving-$CORE_SOURCE_REV"
image_receipt="$BENCH_STATE/pypto-image"
if [[ ! -s "$image_receipt" ]]; then image_receipt="$WORK/tp4-deepspec/pypto-image"; fi
PYPTO_IMAGE=$(docker image inspect --format '{{.Id}}' "$(cat "$image_receipt")")
export PYPTO_IMAGE
old=${DEEPSPEC_BASELINE_ROOT:-$(cat "$WORK/results/latest-ultimate-benchmark.txt")}
old_stage="$old/0123/deepspec/deepspec-full/c32-16-8-4-1"
export CORE_REPLAY_FIXTURE="$old_stage/fixture.json"
mkdir -p "$RUN_DIR/tmp"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
export TMPDIR="$RUN_DIR/tmp"
if [[ "${1:-}" != bound ]]; then
    export TP4_EVAL_CPUSET=$(python3 cpu_layout.py 0123)
    exec taskset -c "$TP4_EVAL_CPUSET" bash "$0" bound
fi
export TP4_BOUND_CPUS="$TP4_EVAL_CPUSET"
exec 8>"$RUN_DIR/.wide-retake.lock"
flock -n 8 || { echo 'This retake is already running'; exit 2; }
status() { printf 'deepspec-85db479\t%s\n' "$1" | tee -a "$RUN_DIR/status.tsv"; }
trap 'rc=$?; if (( rc )); then status FAILED; fi' EXIT
status SETUP
snapshot=$(timeout 15s npu-smi info)
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
mkdir -p "$lock_dir"
for card in 0 1 2 3; do
    grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<<"$snapshot" || { echo "Card $card is not idle"; exit 2; }
    flock -n "$lock_dir/npu${card}.lock" true || { echo "Card $card is locked"; exit 2; }
done

(
    flock -w 120 6
    mkdir -p "$PYPTO_REPO"
    [[ -d "$PYPTO_REPO/.git" ]] || git init -q "$PYPTO_REPO"
    if ! git -C "$PYPTO_REPO" cat-file -e "$CORE_SOURCE_REV^{commit}" 2>/dev/null; then
        if [[ -n "${PYPTO_SOURCE_BUNDLE:-}" ]]; then
            bundle=$(realpath "$PYPTO_SOURCE_BUNDLE")
            git -C "$PYPTO_REPO" fetch -q --update-shallow "$BENCH_STATE/serving-$ULTIMATE_SOURCE_REV" "$ULTIMATE_SOURCE_REV"
            git -C "$PYPTO_REPO" bundle verify "$bundle"
            git -C "$PYPTO_REPO" fetch -q "$bundle" refs/heads/deepspec-85db479
        else
            GIT_TERMINAL_PROMPT=0 git -C "$PYPTO_REPO" -c http.version=HTTP/1.1 \
                fetch --depth 1 "$PYPTO_URL" "$CORE_SOURCE_REV"
        fi
    fi
    if [[ $(git -C "$PYPTO_REPO" rev-parse HEAD 2>/dev/null || true) != "$CORE_SOURCE_REV" ]]; then
        git -C "$PYPTO_REPO" checkout -q --detach "$CORE_SOURCE_REV"
    fi
    [[ $(git -C "$PYPTO_REPO" rev-parse HEAD) == "$CORE_SOURCE_REV" ]]
    git -C "$PYPTO_REPO" diff --quiet HEAD -- "$PYPTO_SUBDIR"
    [[ $(cat "$PYPTO_REPO/$PYPTO_SUBDIR/pypto.pin") == "$PYPTO_CORE_PIN" ]]
) 6>"$BENCH_STATE/deepspec-85db479-source.lock"

export ORTHRUS_HEAD
ORTHRUS_HEAD=$(bash prepare-head.sh)
export CORE_CELLS=$(python3 -c 'from prepare import DATASETS; print(",".join(f"{d}/c{c}" for d in DATASETS for c in (32,16)))')
python3 deepspec-wide-retake.py prepare "$old" "$RUN_DIR" "$ORTHRUS_HEAD/conversion.json" "$PYPTO_IMAGE"
status RUNNING
bash run.sh full
python3 deepspec-wide-retake.py merge "$RUN_DIR"
status PASS
