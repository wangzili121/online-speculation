#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set new result directory}" "${WAVE5_OVERNIGHT:?Set 95a857a results root}" "${WAVE5_PREVIOUS_DEEP:?Set dc38dd7 DeepSpec results root}" "${WAVE5_PREVIOUS_LONG:?Set dc38dd7 full-history results root}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 CORE_MTP_BACKEND=pypto
unset PYPTO_ORTHRUS_CACHE_TASK_ARGS CORE_MTP_BASELINE CORE_RETAKE_BASELINE CORE_CELLS CORE_MTP_MATCH_LENGTH CORE_GROUPED_CLOSED CORE_DRAFT_WINDOW_TOKENS CORE_DRAFT_WINDOW_POLICY CORE_PAGED_HISTORY_NZ
mkdir -p "$RUN_DIR" "$BENCH_STATE"
root=$(cd -- "$RUN_DIR" && pwd -P)
if [[ -f "$root/wave5-backend.txt" ]]; then
    [[ $(<"$root/wave5-backend.txt") == pypto ]] || { echo "Choose a new PyPTO MTP3 result directory" >&2; exit 2; }
elif [[ -f "$root/status.tsv" ]]; then
    echo "Existing Wave5 result directory without native MTP3 provenance; choose a new directory" >&2; exit 2
else
    echo pypto >"$root/wave5-backend.txt"
fi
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
# C1/C2/C4/C8 share the eight-slot service; high concurrencies use independent
# grouped closed-loop graphs and a common 1M long-context admission ceiling.
cells() {
    local counts=$1
    shift
    local result="" dataset c
    IFS=, read -ra active <<<"$counts"
    for dataset in "$@"; do
        for c in "${active[@]}"; do result="${result:+$result,}$dataset/c$c"; done
    done
    printf '%s\n' "$result"
}
run_longswe() {
    export NPU_DEVICES=4,5,6,7
    local low="1,2,4,8" c mean full matched
    mean=$(cells "$low" longswe-128k)
    full=$(cells "$low" longswe-32k longswe-64k)
    matched=$(cells "$low" longswe-64k)
    stage longswe mean128 "$low" 16 "$mean" "" 8192 0 0
    stage longswe mean128-matched "$low" 16 "$mean" "$root/longswe/mean128/longswe-full-w16/c1-2-4-8" 8192 0 1
    stage longswe full32-64 "$low" 16 "$full" "" 0 0 0
    stage longswe full64-matched "$low" 16 "$matched" "$root/longswe/full32-64/longswe-full-w16/c1-2-4-8" 0 0 1
    for c in 16 32; do
        full=$(cells "$c" longswe-32k longswe-64k longswe-128k)
        stage longswe "full-c$c" "$c" 16 "$full" "" 0 1 0
    done
    report longswe
}
run_deep() {
    export NPU_DEVICES=0,1,2,3
    local low="1,2,4,8" c
    stage deepspec main-w16 "$low" 16 "" "" 0 0 0
    stage deepspec main-w8 "$low" 8 "" "$root/deepspec/main-w16/deepspec-full/c1-2-4-8" 0 0 0
    for c in 16 32; do
        stage deepspec "grouped-w16-c$c" "$c" 16 "" "" 0 1 0
        stage deepspec "grouped-w8-c$c" "$c" 8 "" "$root/deepspec/grouped-w16-c$c/deepspec-full/c$c" 0 1 0
    done
    report deepspec
}
run_speed() {
    export NPU_DEVICES=4,5,6,7
    local low="1,2,4,8" c length entropy full mean
    local datasets=() means=()
    for length in 8k 32k 100k; do
        for entropy in low high; do
            datasets+=("throughput_${length}-${entropy}_entropy")
            if [[ "$length" == 100k ]]; then means+=("throughput_${length}-${entropy}_entropy"); fi
        done
    done
    full=$(cells "$low" "${datasets[@]}")
    mean=$(cells "$low" "${means[@]}")
    stage speed full "$low" 16 "$full" "" 0 0 0
    stage speed mean100 "$low" 16 "$mean" "$root/speed/full/speed-full-w16/c1-2-4-8" 8192 0 0
    for c in 16 32; do
        full=$(cells "$c" "${datasets[@]}")
        stage speed "full-c$c" "$c" 16 "$full" "" 0 1 0
    done
    report speed
}
run_agentx() {
    export NPU_DEVICES=4,5,6,7
    local counts grouped dest
    for counts in 1,2,4,8 16 32; do
        grouped=0
        if [[ "$counts" == 16 || "$counts" == 32 ]]; then grouped=1; fi
        dest="$root/agentx/c${counts//,/-}"
        if [[ -f "$dest/.wave5-complete" ]]; then continue; fi
        printf 'agentx\tfull\t%s\tW16\tRUNNING\n' "$counts" | tee -a "$root/status.tsv"
        RUN_DIR="$dest" CORE_AGENTX_BASELINE="" ORTHRUS_HEAD="$CORE_FROZEN_HEAD" \
            CORE_PAGED_HISTORY_NZ=1 CORE_GROUPED_CLOSED="$grouped" AGENTX_CONCURRENCY="$counts" AGENTX_ARM=both bash run-agentx.sh 16
        printf '%s\n' "$CORE_SOURCE_REV" >"$dest/.wave5-complete"
        printf 'agentx\tfull\t%s\tW16\tPASS\n' "$counts" | tee -a "$root/status.tsv"
    done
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
