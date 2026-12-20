#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CORE_PREFILL_RETAKE=1
export CORE_BALANCED_RETAKE=${CORE_BALANCED_RETAKE:-0}
source ./pins.sh
: "${RUN_DIR:?Choose a separate Prefill retake result directory}" "${WAVE7_BASELINE:?Set the completed Wave7 result directory}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
# The prior Wave7 baseline used physical 0-3; online owns the other quartet.
export NPU_DEVICES=0,1,2,3 PORT=38070 HCCL_IF_BASE_PORT=41000
export HCCL_HOST_SOCKET_PORT_RANGE=41000-41099 HCCL_NPU_SOCKET_PORT_RANGE=41100-41199
mkdir -p "$RUN_DIR/tmp"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
export WAVE7_BASELINE=$(cd "$WAVE7_BASELINE" && pwd -P)
if [[ "$CORE_BALANCED_RETAKE" == 1 ]]; then
    : "${PRIOR_PREFILL_RUN:?Provide the active/completed 63493da result directory}"
    export PRIOR_PREFILL_RUN=$(cd "$PRIOR_PREFILL_RUN" && pwd -P)
    [[ "$RUN_DIR" != "$PRIOR_PREFILL_RUN" && "$RUN_DIR" != "$PRIOR_PREFILL_RUN/"* ]]
fi
[[ "$RUN_DIR" != "$WAVE7_BASELINE" && "$RUN_DIR" != "$WAVE7_BASELINE/"* ]] || exit 2
export TMPDIR="$RUN_DIR/tmp" MAX_JOBS=8
if [[ "${1:-}" != bound ]]; then
    export TP4_EVAL_CPUSET=$(python3 cpu_layout.py 0123)
    exec taskset -c "$TP4_EVAL_CPUSET" bash "$0" bound
fi
export TP4_BOUND_CPUS="$TP4_EVAL_CPUSET"
exec 8>"$RUN_DIR/.prefill-retake.lock"
flock -n 8 || { echo 'Prefill retake already running' >&2; exit 2; }
if [[ "$CORE_BALANCED_RETAKE" == 1 ]]; then
    # The preceding driver holds this campaign lock through reporting and cleanup.
    exec 7<"$PRIOR_PREFILL_RUN/.prefill-retake.lock"
    echo "Queued behind 63493da: $PRIOR_PREFILL_RUN"
    while ! flock -s -w 60 7; do
        echo "Waiting for preceding 0-3 campaign to release its lock ($(date -Is))"
    done
    python3 balanced-prefill-summary.py "$WAVE7_BASELINE" "$PRIOR_PREFILL_RUN" "$RUN_DIR" --check-prior
    flock -u 7; exec 7<&-
fi
export CORE_PR27=1 CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1 CORE_REQUIRE_MTP_REUSE=1
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 CORE_GROUPED_CLOSED=0 CORE_PAGED_HISTORY_NZ=1 LONG_VERIFY_WIDTH=16
unset CORE_MTP_BASELINE CORE_RETAKE_BASELINE CORE_ORTHRUS_BASELINE CORE_MTP_MATCH_LENGTH CORE_PR27_SMOKE
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
python3 prefill-retake-summary.py "$WAVE7_BASELINE" "$RUN_DIR" --check-source
for rev in "$CORE_SOURCE_REV" "$PR27_SOURCE_REV"; do
    if [[ ! -f "$BENCH_STATE/serving-$rev/$PYPTO_SUBDIR/run.sh" ]]; then
        PYPTO_REV="$rev" PYPTO_REPO="$BENCH_STATE/serving-$rev" bash setup.sh
    fi
    [[ $(git -C "$BENCH_STATE/serving-$rev" rev-parse HEAD) == "$rev" ]]
    git -C "$BENCH_STATE/serving-$rev" diff --quiet HEAD -- "$PYPTO_SUBDIR"
done
export PYPTO_REV="$CORE_SOURCE_REV" PYPTO_REPO="$BENCH_STATE/serving-$CORE_SOURCE_REV"
git -C "$PYPTO_REPO" apply --check --directory="$PYPTO_SUBDIR" "$PWD/k32-trained-head.patch"
export CORE_FROZEN_HEAD=$(bash prepare-head.sh)
python3 - "$CORE_FROZEN_HEAD" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); m=json.loads((p/'manifest.json').read_bytes()); c=json.loads((p/'conversion.json').read_bytes())
assert c['training_step']==750 and c['input_tp']==4 and m['block_size']==32
print('Step 750 K32, source TP4 checkpoint confirmed')
PY
stage() {
    local suite=$1 mode=$2 window=$3 selected=$4 policy=tail
    local old="$WAVE7_BASELINE/$suite/$mode/$suite-full-w16/c8-4"
    local base="$RUN_DIR/$suite/$mode" dest="$RUN_DIR/$suite/$mode/$suite-full-w16/c8-4"
    if [[ "$window" == 8192 ]]; then policy=mean; fi
    if [[ -f "$dest/.prefill-retake-complete" ]]; then
        [[ $(cat "$dest/.prefill-retake-complete") == "$CORE_SOURCE_REV" ]]
        echo "Resume $dest"; return
    fi
    printf '%s\t%s\tRUNNING\n' "$suite" "$mode" | tee -a "$RUN_DIR/status.tsv"
    RUN_DIR="$base" CONCURRENCY=8,4 CORE_FIXTURE="$old/fixture.json" CORE_REPLAY_FIXTURE="$old/fixture.json" \
        CORE_CELLS="$selected" CORE_DRAFT_WINDOW_TOKENS="$window" CORE_DRAFT_WINDOW_POLICY="$policy" \
        CORE_RETAKE_BASELINE="$old" bash run-core.sh full "$suite"
    status=$(cat "$dest/resource-status.txt")
    [[ "$status" == PASS || "$status" == PARTIAL ]]
    printf '%s\n' "$CORE_SOURCE_REV" >"$dest/.prefill-retake-complete"
    printf '%s\t%s\t%s\n' "$suite" "$mode" "$status" | tee -a "$RUN_DIR/status.tsv"
}
if [[ "$CORE_BALANCED_RETAKE" == 1 ]]; then
    stage longswe full-c8-4 0 longswe-64k/c8,longswe-64k/c4
else
    stage longswe full-c8-4 0 longswe-32k/c8,longswe-32k/c4,longswe-64k/c8,longswe-64k/c4
fi
stage longswe mean128-c8-4 8192 longswe-128k/c8,longswe-128k/c4
stage speed mean100-c8-4 8192 throughput_100k-low_entropy/c8,throughput_100k-low_entropy/c4,throughput_100k-high_entropy/c8,throughput_100k-high_entropy/c4
if [[ "$CORE_BALANCED_RETAKE" != 1 ]]; then
    stage speed full-c8-4 0 throughput_32k-low_entropy/c8,throughput_32k-low_entropy/c4,throughput_32k-high_entropy/c8,throughput_32k-high_entropy/c4
fi
for suite in longswe speed; do
    python3 wave7-summary.py "$RUN_DIR" --suite "$suite" >"$RUN_DIR/$suite-retake.log"
done
if [[ "$CORE_BALANCED_RETAKE" == 1 ]]; then
    python3 balanced-prefill-summary.py "$WAVE7_BASELINE" "$PRIOR_PREFILL_RUN" "$RUN_DIR"
else
    python3 prefill-retake-summary.py "$WAVE7_BASELINE" "$RUN_DIR"
fi
