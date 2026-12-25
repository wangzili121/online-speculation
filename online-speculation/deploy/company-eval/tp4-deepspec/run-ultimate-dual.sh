#!/usr/bin/env bash
# Two independent TP4 groups on node8, one dataset assigned to exactly one group.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $(hostname -s) == node8 ]] || { echo 'Only node8 is allowed'; exit 2; }
: "${RUN_DIR:?Choose a new dual campaign result directory}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export BENCH_STATE="$WORK/tp4-ultimate-node8"
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B HEAD_PT=/workspace/models/wangzili/best_tpf_draft
export CORE_ULTIMATE=1 CORE_PR28=1 CORE_ULTIMATE_REV=1a5426883d7820c0ebd17d40c92b8218718e0e89
unset ULTIMATE_GROUP PYPTO_REV PYPTO_REPO CORE_PR28_AGENTX_NEXT_REV CORE_PR28_AGENTX_PREFIX_FIX
if [[ "${TP4_ACCEPTANCE_8688:-0}" == 1 ]]; then
    export AGENTX_FIFO_COMPARE=1 CORE_ULTIMATE_REV=8688d8337de4c776bf4818ff343775e0ffd3b249
    unset TP4_ORTHRUS_SCHEDULE_MODE TP4_ORTHRUS_DECODE_QUOTA_MIN TP4_ORTHRUS_MAX_OVERTAKES TP4_ORTHRUS_HARD_WAIT_S
    unset CORE_DEEPSPEC_WIDE_RETAKE CORE_AGENTX_SCHED_COMPARE AGENTX_SEALED AGENTX_DIAG AGENTX_SCHED_ARM
fi
source ./pins.sh
mkdir -p "$RUN_DIR"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
exec 8>"$RUN_DIR/.dual-ultimate.lock"
flock -n 8 || { echo 'Dual campaign already active'; exit 2; }
touch "$RUN_DIR/dual-node8"
cp ultimate-report.py "$RUN_DIR/progress.py"
status() { printf 'dual\t%s\n' "$1" | tee -a "$RUN_DIR/status.tsv"; }
trap 'code=$?; if (( code )); then status FAILED; fi' EXIT
status SETUP
# Verify both quartets idle before allocating either, plus the pre-synced source and runtime.
snapshot=$(timeout 15s npu-smi info)
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
mkdir -p "$lock_dir"
for c in {0..7}; do
    grep -Eq "No running processes found in NPU ${c}([[:space:]|]|$)" <<<"$snapshot" || { echo "Card $c is not idle"; exit 2; }
    flock -n "$lock_dir/npu${c}.lock" true || { echo "Card $c is locked"; exit 2; }
done
for rev in "$CORE_SOURCE_REV" "$PR28_SOURCE_REV"; do
    repo="$BENCH_STATE/serving-$rev"
    [[ $(git -C "$repo" rev-parse HEAD) == "$rev" ]]
    git -C "$repo" diff --quiet HEAD -- "$PYPTO_SUBDIR"
done
export PYPTO_IMAGE=$(cat "$BENCH_STATE/pypto-image")
# Convert once before the groups split, using the 0-3 NUMA affinity.
cpus=$(python3 cpu_layout.py 0123)
export CORE_FROZEN_HEAD=$(TP4_BOUND_CPUS="$cpus" taskset -c "$cpus" bash prepare-head.sh)
python3 ultimate-fixtures.py "$WORK/ultimate-fixtures" --verify
if [[ "${TP4_ACCEPTANCE_8688:-0}" == 1 ]]; then
    old=$(cat "$WORK/results/latest-ultimate-benchmark.txt")
    [[ -s "$old/ultimate-summary.tsv" && -f "$old/dual-node8" ]]
    for group in 0123 4567; do cmp "$CORE_FROZEN_HEAD/conversion.json" "$old/$group/head-conversion.json"; done
    export ULTIMATE_REUSE_ROOT="$old"
fi
status RUNNING
mkdir -p "$RUN_DIR/0123" "$RUN_DIR/4567"
ULTIMATE_REUSE_ROOT="${ULTIMATE_REUSE_ROOT:+$ULTIMATE_REUSE_ROOT/0123}" NPU_DEVICES=0,1,2,3 ULTIMATE_GROUP=0123 RUN_DIR="$RUN_DIR/0123" bash run-ultimate.sh benchmark >"$RUN_DIR/0123/driver.log" 2>&1 &
a=$!
ULTIMATE_REUSE_ROOT="${ULTIMATE_REUSE_ROOT:+$ULTIMATE_REUSE_ROOT/4567}" NPU_DEVICES=4,5,6,7 ULTIMATE_GROUP=4567 RUN_DIR="$RUN_DIR/4567" bash run-ultimate.sh benchmark >"$RUN_DIR/4567/driver.log" 2>&1 &
b=$!
printf 'node8 groups: 0123=%s 4567=%s\n' "$a" "$b"
ra=0; rb=0
wait "$a" || ra=$?
wait "$b" || rb=$?
python3 ultimate-report.py "$RUN_DIR" --write
if [[ "${TP4_ACCEPTANCE_8688:-0}" == 1 ]]; then python3 acceptance-report.py static "$RUN_DIR"; fi
printf 'Group exit codes: 0123=%s 4567=%s\n' "$ra" "$rb"
(( ra == 0 && rb == 0 ))
status PASS
