#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set new result directory}" "${WAVE5_OVERNIGHT:?Set 95a857a results root}" "${WAVE5_PREVIOUS_DEEP:?Set dc38dd7 DeepSpec results root}" "${WAVE5_PREVIOUS_LONG:?Set dc38dd7 full-history results root}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1
unset PYPTO_ORTHRUS_CACHE_TASK_ARGS CORE_MTP_BASELINE CORE_RETAKE_BASELINE CORE_CELLS CORE_MTP_MATCH_LENGTH CORE_GROUPED_CLOSED CORE_DRAFT_WINDOW_TOKENS CORE_DRAFT_WINDOW_POLICY CORE_PAGED_HISTORY_NZ
mkdir -p "$RUN_DIR" "$BENCH_STATE"
root=$(cd -- "$RUN_DIR" && pwd -P)
exec 8>"$root/.wave5.lock"
flock -n 8 || { echo "Wave5 already running in $root" >&2; exit 2; }
if [[ ! -s "$BENCH_STATE/pypto-image" || ! -f "$BENCH_STATE/serving-$CORE_SOURCE_REV/$PYPTO_SUBDIR/run.sh" ]]; then
    (
        flock -w 300 9 || { echo "Setup lock timed out" >&2; exit 2; }
        if [[ ! -s "$BENCH_STATE/pypto-image" || ! -f "$BENCH_STATE/serving-$CORE_SOURCE_REV/$PYPTO_SUBDIR/run.sh" ]]; then
            bash run-core.sh setup
        fi
    ) 9>"$BENCH_STATE/.overnight-bootstrap.lock"
fi
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export CORE_FROZEN_HEAD
CORE_FROZEN_HEAD=$(bash prepare-head.sh)
cmp "$CORE_FROZEN_HEAD/conversion.json" "$WAVE5_OVERNIGHT/long/head-conversion.json"
cmp "$CORE_FROZEN_HEAD/conversion.json" "$WAVE5_OVERNIGHT/deep/head-conversion.json"
if [[ -e "$root/head-conversion.json" ]]; then cmp "$CORE_FROZEN_HEAD/conversion.json" "$root/head-conversion.json"; else cp "$CORE_FROZEN_HEAD/conversion.json" "$root/head-conversion.json"; fi
fixture_deep="$WAVE5_OVERNIGHT/deep/main/w16/deepspec-full/c1-4-8/fixture.json"
fixture_long="$WAVE5_OVERNIGHT/long/fixtures"
# Prefer the most recent stage, which already incorporated its historical baseline.
baseline() {
    local primary=$1 fallback=$2
    if [[ -d "$primary/mtp3" ]] && find "$primary/mtp3" -name 'c*.json' -print -quit | grep -q .; then
        printf '%s\n' "$primary"
    elif [[ -d "$fallback/mtp3" ]] && find "$fallback/mtp3" -name 'c*.json' -print -quit | grep -q .; then
        printf '%s\n' "$fallback"
    fi
}
stage() {
    local suite=$1 key=$2 counts=$3 width=$4 selected=$5 reference=$6 window=$7 grouped=$8 matched=$9
    local base="$root/$suite/$key" ext="" fixture="$fixture_deep" nz=0 policy=tail
    if [[ "$suite" != deepspec ]]; then
        ext="-w$width"
        fixture="$fixture_long/$suite.json"
        nz=1
    fi
    [[ "$window" == 0 ]] || policy=mean
    local dest="$base/$suite-full$ext/c${counts//,/-}"
    if [[ -s "$dest/.wave5-complete" ]]; then
        [[ $(<"$dest/.wave5-complete") == "$CORE_SOURCE_REV" ]]
        echo "Resume completed $dest"
        return
    fi
    printf '%s\t%s\t%s\tW%s\tRUNNING\n' "$suite" "$key" "$counts" "$width" | tee -a "$root/status.tsv"
    if ! RUN_DIR="$base" CONCURRENCY="$counts" LONG_VERIFY_WIDTH="$width" DEEPSPEC_VERIFY_WIDTH="$width" \
        CORE_CELLS="$selected" CORE_RETAKE_BASELINE="$reference" CORE_REPLAY_FIXTURE="$fixture" CORE_FIXTURE="$fixture" \
        CORE_DRAFT_WINDOW_TOKENS="$window" CORE_DRAFT_WINDOW_POLICY="$policy" CORE_GROUPED_CLOSED="$grouped" \
        CORE_PAGED_HISTORY_NZ="$nz" CORE_MTP_MATCH_LENGTH="$matched" bash run-core.sh full "$suite"; then
        printf '%s\t%s\t%s\tW%s\tFAILED\n' "$suite" "$key" "$counts" "$width" | tee -a "$root/status.tsv"
        return 1
    fi
    printf '%s\n' "$CORE_SOURCE_REV" >"$dest/.wave5-complete"
    printf '%s\t%s\t%s\tW%s\t%s\n' "$suite" "$key" "$counts" "$width" "$(cat "$dest/resource-status.txt")" | tee -a "$root/status.tsv"
}
report() {
    python3 wave5-summary.py "$root" "$WAVE5_PREVIOUS_DEEP" "$WAVE5_OVERNIGHT" "$1" | tee "$root/$1-summary.tsv"
}
run_longswe() {
    export NPU_DEVICES=4,5,6,7
    local main c1
    main=$(baseline "$WAVE5_PREVIOUS_LONG/long/main/w16/longswe-full-w16/c8-4" "$WAVE5_OVERNIGHT/long/main/w8/longswe-full-w8/c8-4")
    c1=$(baseline "$WAVE5_PREVIOUS_LONG/long/extension/w16/longswe-full-w16/c1" "$WAVE5_OVERNIGHT/long/extension/w8/longswe-full-w8/c1")
    stage longswe mean128-c1 1 16 longswe-128k/c1 "$c1" 8192 0 0
    stage longswe mean128 8,4 16 longswe-128k/c4 "$main" 8192 0 0
    stage longswe mean128-matched 8,4 16 longswe-128k/c4 "$root/longswe/mean128/longswe-full-w16/c8-4" 8192 0 1
    stage longswe full32-64 8,4 16 longswe-32k/c8,longswe-32k/c4,longswe-64k/c8,longswe-64k/c4 "$main" 0 0 0
    stage longswe full64-matched 8,4 16 longswe-64k/c4 "$root/longswe/full32-64/longswe-full-w16/c8-4" 0 0 1
    report longswe
}
run_deep() {
    export NPU_DEVICES=0,1,2,3
    local c width prior
    for c in 16 32; do
        prior=$(baseline "$WAVE5_PREVIOUS_DEEP/deep/wide/w8/deepspec-full/c$c" "$WAVE5_OVERNIGHT/deep/wide/w8/deepspec-full/c$c")
        stage deepspec "grouped-w16-c$c" "$c" 16 "" "$prior" 0 1 0
        stage deepspec "grouped-w8-c$c" "$c" 8 "" "$root/deepspec/grouped-w16-c$c/deepspec-full/c$c" 0 1 0
    done
    report deepspec
}
run_speed() {
    export NPU_DEVICES=4,5,6,7
    local prior name full="" mean="" c length entropy
    prior=$(baseline "$WAVE5_PREVIOUS_LONG/long/main/w16/speed-full-w16/c8-4" "$WAVE5_OVERNIGHT/long/main/w8/speed-full-w8/c8-4")
    for length in 8k 32k 100k; do
        for entropy in low high; do
            name="throughput_${length}-${entropy}_entropy"
            for c in 8 4; do
                full="${full:+$full,}$name/c$c"
                if [[ "$length" == 100k ]]; then mean="${mean:+$mean,}$name/c$c"; fi
            done
        done
    done
    stage speed full 8,4 16 "$full" "$prior" 0 0 0
    stage speed mean100 8,4 16 "$mean" "$root/speed/full/speed-full-w16/c8-4" 8192 0 0
    report speed
}
run_agentx() {
    export NPU_DEVICES=4,5,6,7
    if [[ -f "$root/agentx/.wave5-complete" ]]; then
        report agentx
        return
    fi
    RUN_DIR="$root/agentx" CORE_AGENTX_BASELINE="${WAVE5_OLD_AGENTX:-}" ORTHRUS_HEAD="$CORE_FROZEN_HEAD" \
        CORE_PAGED_HISTORY_NZ=1 AGENTX_ARM=both bash run-agentx.sh 16
    printf '%s\n' "$CORE_SOURCE_REV" >"$root/agentx/.wave5-complete"
    report agentx
}
case "${1:-all}" in
    all) run_longswe; run_deep; run_speed; run_agentx ;;
    longswe) run_longswe ;;
    deepspec) run_deep ;;
    speed) run_speed ;;
    agentx) run_agentx ;;
    *) echo "Usage: bash run-wave5.sh [all|longswe|deepspec|speed|agentx]" >&2; exit 2 ;;
esac
