#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set fresh Wave5 campaign directory}" "${WAVE5_OVERNIGHT:?Set 95a857a result root}" "${WAVE5_PREVIOUS_DEEP:?Set dc38dd7 DeepSpec result root}" "${WAVE5_PREVIOUS_LONG:?Set dc38dd7 full-history result root}"
lane=${1:-}
case "$lane" in
    deep) export NPU_DEVICES=0,1,2,3 ;;
    long) export NPU_DEVICES=4,5,6,7 ;;
    *) echo "Usage: bash run-wave5.sh deep|long" >&2; exit 2 ;;
esac
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 CORE_WAVE5_PAIR=1
unset PYPTO_ORTHRUS_CACHE_TASK_ARGS CORE_MTP_BASELINE CORE_RETAKE_BASELINE CORE_ORTHRUS_BASELINE CORE_CELLS CORE_MTP_MATCH_LENGTH CORE_GROUPED_CLOSED CORE_DRAFT_WINDOW_TOKENS CORE_DRAFT_WINDOW_POLICY CORE_PAGED_HISTORY_NZ
mkdir -p "$RUN_DIR" "$BENCH_STATE"
campaign=$(cd -- "$RUN_DIR" && pwd -P)
exec 8>"$campaign/.$lane.lock"
flock -n 8 || { echo "Wave5 $lane already running" >&2; exit 2; }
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
cmp "$CORE_FROZEN_HEAD/conversion.json" "$WAVE5_OVERNIGHT/$lane/head-conversion.json"
fixture_deep="$WAVE5_OVERNIGHT/deep/main/w16/deepspec-full/c1-4-8/fixture.json"
fixture_long="$WAVE5_OVERNIGHT/long/fixtures"

phase() {
    export CORE_MTP_BACKEND=$1
    if [[ "$1" == vllm ]]; then root="$campaign/vllm-mtp3"; else root="$campaign/native-mtp3"; fi
    mkdir -p "$root"
    # Both lane drivers publish the same immutable backend marker atomically.
    local marker
    marker=$(mktemp "$root/.backend.XXXXXXXX")
    printf '%s\n' "$1" >"$marker"
    mv -- "$marker" "$root/wave5-backend.txt"
    if [[ "$1" == pypto ]]; then
        printf '%s\n' "Native MTP3: upstream batch verification fast path covers only the 8192 starting page. TP4_MTP_FUSED_VERIFY stays disabled; the documented 24+1 switches are used." >"$root/native-mtp3-notes.txt"
    fi
    echo "=== $lane · $1 ==="
}
baseline() {
    local primary=$1 fallback=$2
    if [[ -d "$primary/mtp3" ]] && find "$primary/mtp3" -name 'c*.json' -print -quit | grep -q .; then
        printf '%s\n' "$primary"
    elif [[ -d "$fallback/mtp3" ]] && find "$fallback/mtp3" -name 'c*.json' -print -quit | grep -q .; then
        printf '%s\n' "$fallback"
    fi
}
result_path() {
    local suite=$1 key=$2 counts=$3 width=$4 ext=""
    [[ "$suite" == deepspec ]] || ext="-w$width"
    printf '%s/%s/%s/%s-full%s/c%s\n' "$root" "$suite" "$key" "$suite" "$ext" "${counts//,/-}"
}
stage() {
    local suite=$1 key=$2 counts=$3 width=$4 selected=$5 reference=$6 window=$7 grouped=$8 matched=$9
    local base="$root/$suite/$key" fixture="$fixture_deep" nz=0 policy=tail orth=""
    if [[ "$suite" != deepspec ]]; then fixture="$fixture_long/$suite.json"; nz=1; fi
    [[ "$window" == 0 ]] || policy=mean
    local dest
    dest=$(result_path "$suite" "$key" "$counts" "$width")
    if [[ "$CORE_MTP_BACKEND" == pypto ]]; then
        orth="$campaign/vllm-mtp3/${dest#"$root/"}"
        if [[ ! -s "$orth/.wave5-complete" ]]; then
            printf '%s\t%s\t%s\tW%s\tSKIPPED_STAGE1\n' "$suite" "$key" "$counts" "$width" | tee -a "$root/$lane-status.tsv"
            echo "Stage 1 Orthrus result is missing: $orth" >&2
            return 1
        fi
    fi
    if [[ -s "$dest/.wave5-complete" ]]; then
        [[ $(<"$dest/.wave5-complete") == "$CORE_SOURCE_REV" ]] || return 1
        echo "Resume completed $dest"
        return
    fi
    printf '%s\t%s\t%s\tW%s\tRUNNING\n' "$suite" "$key" "$counts" "$width" | tee -a "$root/$lane-status.tsv"
    if ! RUN_DIR="$base" CONCURRENCY="$counts" LONG_VERIFY_WIDTH="$width" DEEPSPEC_VERIFY_WIDTH="$width" \
        CORE_CELLS="$selected" CORE_RETAKE_BASELINE="$reference" CORE_ORTHRUS_BASELINE="$orth" \
        CORE_REPLAY_FIXTURE="$fixture" CORE_FIXTURE="$fixture" CORE_DRAFT_WINDOW_TOKENS="$window" \
        CORE_DRAFT_WINDOW_POLICY="$policy" CORE_GROUPED_CLOSED="$grouped" CORE_PAGED_HISTORY_NZ="$nz" \
        CORE_MTP_MATCH_LENGTH="$matched" bash run-core.sh full "$suite"; then
        printf '%s\t%s\t%s\tW%s\tFAILED\n' "$suite" "$key" "$counts" "$width" | tee -a "$root/$lane-status.tsv"
        return 1
    fi
    printf '%s\n' "$CORE_SOURCE_REV" >"$dest/.wave5-complete"
    printf '%s\t%s\t%s\tW%s\t%s\n' "$suite" "$key" "$counts" "$width" "$(cat "$dest/resource-status.txt")" | tee -a "$root/$lane-status.tsv"
}
report() {
    python3 wave5-summary.py "$root" "$WAVE5_PREVIOUS_DEEP" "$WAVE5_OVERNIGHT" "$1" | tee "$root/$1-summary.tsv"
}
cells() {
    local counts=$1
    shift
    local result="" dataset c
    local -a active
    IFS=, read -ra active <<<"$counts"
    for dataset in "$@"; do
        for c in "${active[@]}"; do result="${result:+$result,}$dataset/c$c"; done
    done
    printf '%s\n' "$result"
}

long_reference() {
    local suite=$1 group=$2 phase label
    if [[ "$CORE_MTP_BACKEND" != vllm ]]; then return; fi
    if [[ "$group" == 1 ]]; then phase=extension; label=c1; else phase=main; label=c8-4; fi
    baseline "$WAVE5_PREVIOUS_LONG/long/$phase/w16/$suite-full-w16/$label" "$WAVE5_OVERNIGHT/long/$phase/w8/$suite-full-w8/$label"
}
run_longswe_core() {
    local counts suffix prior full mean matched same
    for counts in 1 8,4; do
        suffix="c${counts//,/-}"
        prior=$(long_reference longswe "$counts")
        mean=$(cells "$counts" longswe-128k)
        full=$(cells "$counts" longswe-32k longswe-64k)
        matched=$(cells "$counts" longswe-64k)
        stage longswe "mean128-$suffix" "$counts" 16 "$mean" "$prior" 8192 0 0
        same=""
        if [[ "$CORE_MTP_BACKEND" == vllm ]]; then same=$(result_path longswe "mean128-$suffix" "$counts" 16); fi
        stage longswe "mean128-matched-$suffix" "$counts" 16 "$mean" "$same" 8192 0 1
        stage longswe "full32-64-$suffix" "$counts" 16 "$full" "$prior" 0 0 0
        same=""
        if [[ "$CORE_MTP_BACKEND" == vllm ]]; then same=$(result_path longswe "full32-64-$suffix" "$counts" 16); fi
        stage longswe "full64-matched-$suffix" "$counts" 16 "$matched" "$same" 0 0 1
    done
    report longswe
}
run_deep() {
    local low="1,4,8" c prior=""
    if [[ "$CORE_MTP_BACKEND" == vllm ]]; then
        prior=$(baseline "$WAVE5_PREVIOUS_DEEP/deep/main/w16/deepspec-full/c1-4-8" "$WAVE5_OVERNIGHT/deep/main/w16/deepspec-full/c1-4-8")
    fi
    stage deepspec main-w16 "$low" 16 "" "$prior" 0 0 0
    stage deepspec main-w8 "$low" 8 "" "$(result_path deepspec main-w16 "$low" 16)" 0 0 0
    for c in 16 32; do
        prior=""
        if [[ "$CORE_MTP_BACKEND" == vllm ]]; then
            prior=$(baseline "$WAVE5_PREVIOUS_DEEP/deep/wide/w8/deepspec-full/c$c" "$WAVE5_OVERNIGHT/deep/wide/w8/deepspec-full/c$c")
        fi
        stage deepspec "grouped-w16-c$c" "$c" 16 "" "$prior" 0 1 0
        stage deepspec "grouped-w8-c$c" "$c" 8 "" "$(result_path deepspec "grouped-w16-c$c" "$c" 16)" 0 1 0
    done
    report deepspec
}
speed_datasets=(throughput_8k-low_entropy throughput_8k-high_entropy throughput_32k-low_entropy throughput_32k-high_entropy throughput_100k-low_entropy throughput_100k-high_entropy)
run_speed_core() {
    local counts suffix prior full mean
    for counts in 1 8,4; do
        suffix="c${counts//,/-}"
        prior=$(long_reference speed "$counts")
        full=$(cells "$counts" "${speed_datasets[@]}")
        mean=$(cells "$counts" throughput_100k-low_entropy throughput_100k-high_entropy)
        stage speed "full-$suffix" "$counts" 16 "$full" "$prior" 0 0 0
        stage speed "mean100-$suffix" "$counts" 16 "$mean" "$(result_path speed "full-$suffix" "$counts" 16)" 8192 0 0
    done
    report speed
}
agentx() {
    local counts=$1 grouped=$2 dest prior="" orth=""
    dest="$root/agentx/c${counts//,/-}"
    if [[ -s "$dest/.wave5-complete" ]]; then return; fi
    if [[ "$CORE_MTP_BACKEND" == pypto ]]; then
        orth="$campaign/vllm-mtp3/agentx/c${counts//,/-}"
        [[ -s "$orth/.wave5-complete" ]] || { echo "Missing AgentX Stage 1: $orth" >&2; return 1; }
    elif [[ "$counts" == 1,4,8 ]]; then
        prior=${WAVE5_OLD_AGENTX:-}
    fi
    printf 'agentx\tfull\t%s\tW16\tRUNNING\n' "$counts" | tee -a "$root/$lane-status.tsv"
    if ! RUN_DIR="$dest" CORE_AGENTX_BASELINE="$prior" CORE_ORTHRUS_BASELINE="$orth" ORTHRUS_HEAD="$CORE_FROZEN_HEAD" \
        CORE_PAGED_HISTORY_NZ=1 CORE_GROUPED_CLOSED="$grouped" AGENTX_CONCURRENCY="$counts" AGENTX_ARM=both bash run-agentx.sh 16; then
        printf 'agentx\tfull\t%s\tW16\tFAILED\n' "$counts" | tee -a "$root/$lane-status.tsv"
        return 1
    fi
    printf '%s\n' "$CORE_SOURCE_REV" >"$dest/.wave5-complete"
    printf 'agentx\tfull\t%s\tW16\tPASS\n' "$counts" | tee -a "$root/$lane-status.tsv"
    report agentx
}
run_long_core() {
    run_longswe_core
    run_speed_core
}
run_long_high() {
    local c reference
    # Mean64 is currently restricted to eight slots by the serving CLI.
    # High-slot long closed loops have only checked launch configs. Preserve
    # all core results and continue independent cells if one experimental graph fails.
    for c in 16 32; do
        if stage longswe "full-c$c" "$c" 16 "$(cells "$c" longswe-32k longswe-64k longswe-128k)" "" 0 1 0; then
            reference=""
            if [[ "$CORE_MTP_BACKEND" == vllm ]]; then reference=$(result_path longswe "full-c$c" "$c" 16); fi
            stage longswe "full-matched-c$c" "$c" 16 "$(cells "$c" longswe-64k longswe-128k)" "$reference" 0 1 1 ||
                echo "EXPERIMENTAL FAILED: longswe matched C$c (core results retained)" >&2
        else
            echo "EXPERIMENTAL FAILED: longswe C$c (core results retained)" >&2
        fi
    done
    report longswe
    for c in 16 32; do
        stage speed "full-c$c" "$c" 16 "$(cells "$c" "${speed_datasets[@]}")" "" 0 1 0 ||
            echo "EXPERIMENTAL FAILED: speed C$c (core results retained)" >&2
    done
    report speed
}
run_agentx_high() {
    local c
    for c in 16 32; do
        agentx "$c" 1 || echo "EXPERIMENTAL FAILED: AgentX C$c (core results retained)" >&2
    done
    report agentx
}
if [[ "$lane" == deep ]]; then
    phase vllm; run_deep
    phase pypto; run_deep
else
    phase vllm; run_long_core
    phase pypto; run_long_core
    phase vllm; run_long_high
    phase pypto; run_long_high
    # Finish both fixed-fixture suites before starting the timed trajectory runs.
    phase vllm; agentx 1,4,8 0
    phase pypto; agentx 1,4,8 0
    phase vllm; run_agentx_high
    phase pypto; run_agentx_high
fi
