#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set the new retake result directory}" "${RETAKE_FROM:?Set the previous overnight result directory}"
old=$(cd -- "$RETAKE_FROM" && pwd -P)
mkdir -p "$RUN_DIR"
[[ "$(cd -- "$RUN_DIR" && pwd -P)" != "$old" ]]
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
unset CORE_MTP_BASELINE CORE_RETAKE_BASELINE CORE_DRAFT_WINDOW_TOKENS
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export TP4_PARALLEL=1
export TP4_ALLOW_PARALLEL_STARTUP=${TP4_ALLOW_PARALLEL_STARTUP:-1}
unset PYPTO_ORTHRUS_CACHE_TASK_ARGS
lane=${1:-}
case "$lane" in
    deep) export NPU_DEVICES=0,1,2,3 ;;
    long) export NPU_DEVICES=4,5,6,7 ;;
    *) echo "Usage: bash run-retake.sh deep|long" >&2; exit 2 ;;
esac
mkdir -p "$RUN_DIR/$lane" "$BENCH_STATE"
root=$(cd -- "$RUN_DIR/$lane" && pwd -P)
exec 8>"$root/.overnight.lock"
flock -n 8 || { echo "Retake lane already running: $root" >&2; exit 2; }
# The revision-keyed source and converted head already exist for a warm retest.
# Only a caller that actually needs setup should contend for the bootstrap lock.
setup_ready() {
    [[ -s "$BENCH_STATE/pypto-image" &&
       -f "$BENCH_STATE/serving-$CORE_SOURCE_REV/$PYPTO_SUBDIR/run.sh" &&
       -s "$HEAD_CONVERTER_DIR/serving/orthrus/checkpoint.py" ]] &&
        [[ $(git -C "$BENCH_STATE/serving-$CORE_SOURCE_REV" rev-parse HEAD) == "$CORE_SOURCE_REV" ]]
}
if setup_ready; then
    echo "Using prepared source and runtime: $CORE_SOURCE_REV"
else
    (
        if ! flock -n 9; then
            echo "Waiting for shared setup lock (up to 300 seconds): $BENCH_STATE/.overnight-bootstrap.lock"
            flock -w 300 9 || { echo "Shared setup lock timed out" >&2; exit 2; }
        fi
        if ! setup_ready; then
            bash run-core.sh setup
        fi
    ) 9>"$BENCH_STATE/.overnight-bootstrap.lock"
fi
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export CORE_FROZEN_HEAD
CORE_FROZEN_HEAD=$(bash prepare-head.sh)
cmp "$CORE_FROZEN_HEAD/conversion.json" "$old/$lane/head-conversion.json" || {
    echo "Current HEAD_PT differs from the original overnight checkpoint" >&2
    exit 2
}
if [[ -f "$root/head-conversion.json" ]]; then
    cmp "$CORE_FROZEN_HEAD/conversion.json" "$root/head-conversion.json"
else
    cp "$CORE_FROZEN_HEAD/conversion.json" "$root/head-conversion.json"
fi

old_fixture="$old/deep/main/w16/deepspec-full/c1-4-8/fixture.json"
if [[ "$lane" == long ]]; then
    mkdir -p "$root/fixtures"
    for suite in speed longswe; do
        src="$old/long/fixtures/$suite.json"
        dest="$root/fixtures/$suite.json"
        if [[ -f "$dest" ]]; then cmp "$src" "$dest"; else cp -- "$src" "$dest"; fi
    done
fi

stage() {
    local suite=$1 phase=$2 counts=$3 width=$4 baseline=${5:-}
    local base="$root/$phase/w$width" suffix=""
    if [[ "$suite" != deepspec ]]; then suffix="-w$width"; fi
    local dest="$base/$suite-full$suffix/c${counts//,/-}" fixture="$old_fixture" window=0
    if [[ "$suite" != deepspec ]]; then
        fixture="$root/fixtures/$suite.json"
    fi
    # A stage never launched last night (or stopped before MTP3) has no cells to reuse.
    if [[ -n "$baseline" && ! -d "$baseline/mtp3" ]]; then baseline=""; fi
    if [[ -s "$dest/.overnight-complete" ]]; then
        [[ $(<"$dest/.overnight-complete") == "$CORE_SOURCE_REV" ]]
        printf 'Resume completed %s\n' "$dest"
        return
    fi
    printf '%s\t%s\t%s\tW%s\tRUNNING\n' "$phase" "$suite" "$counts" "$width" | tee -a "$root/status.tsv"
    if ! RUN_DIR="$base" CONCURRENCY="$counts" LONG_VERIFY_WIDTH="$width" DEEPSPEC_VERIFY_WIDTH="$width" \
        CORE_RETAKE_BASELINE="$baseline" CORE_REPLAY_FIXTURE="$fixture" CORE_FIXTURE="$fixture" \
        CORE_DRAFT_WINDOW_TOKENS="$window" bash run-core.sh full "$suite"; then
        printf '%s\t%s\t%s\tW%s\tFAILED\n' "$phase" "$suite" "$counts" "$width" | tee -a "$root/status.tsv"
        return 1
    fi
    printf '%s\n' "$CORE_SOURCE_REV" >"$dest/.overnight-complete"
    printf '%s\t%s\t%s\tW%s\t%s\n' "$phase" "$suite" "$counts" "$width" "$(cat "$dest/resource-status.txt")" | tee -a "$root/status.tsv"
}

if [[ "$lane" == deep ]]; then
    stage deepspec main 1,4,8 16 "$old/deep/main/w16/deepspec-full/c1-4-8"
    stage deepspec main 1,4,8 8 "$root/main/w16/deepspec-full/c1-4-8"
    stage deepspec wide 16 8 "$old/deep/wide/w8/deepspec-full/c16"
    stage deepspec wide 32 8 "$old/deep/wide/w8/deepspec-full/c32"
else
    for suite in longswe speed; do
        for phase in main extension; do
            if [[ "$phase" == main ]]; then counts=8,4; else counts=1; fi
            label="c${counts//,/-}"
            stage "$suite" "$phase" "$counts" 16 "$old/long/$phase/w8/$suite-full-w8/$label"
            stage "$suite" "$phase" "$counts" 8 "$root/$phase/w16/$suite-full-w16/$label"
        done
    done
fi
