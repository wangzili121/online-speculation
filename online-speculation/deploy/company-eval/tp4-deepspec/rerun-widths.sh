#!/usr/bin/env bash
# Two independent TP4 groups. Each cell stays on one card group for all three runs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode=${1:-check}
case "$mode" in
    check|smoke|full) ;;
    *) echo "Usage: bash rerun-widths.sh check|smoke|full" >&2; exit 2 ;;
esac
: "${RUN_DIR:?Choose a result directory for the width comparison}"
unset PYPTO_REV PYPTO_REPO DEEPSPEC_BASELINE_RUN ORTHRUS_HEAD LENGTH_REFERENCE BENCH_IMAGE
source ./pins.sh
export PYPTO_REV="$CORE_SOURCE_REV" PYPTO_REPO="$BENCH_STATE/serving-$CORE_SOURCE_REV"
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
export DATA_DIR=${DATA_DIR:-${WORK:-/workspace/models/wangzili/orthrus-eval-work}/data}
export BENCH_SUITE=deepspec BLUEPRINT_PROFILE=short DEEPSPEC_M64=0 DATASET_LIMIT=64 PORT=auto
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
py=${BENCH_PYTHON:-python3}
cache_root="$RUN_DIR/jit/$PYPTO_REV"
root="$RUN_DIR/$mode"
mkdir -p "$root"
exec 7>"$RUN_DIR/.widths.lock"
flock -n 7 || { echo "Another width plan is active in $RUN_DIR" >&2; exit 1; }
names=$("$py" -c 'import core_profile as c; print(*c.RETEST)')
read -r -a datasets <<<"$names"
"$py" prepare.py --data "$DATA_DIR" --sources-only --datasets "${datasets[@]}"
vllm_image_id
export ORTHRUS_HEAD
ORTHRUS_HEAD=$(bash prepare-head.sh)
if [[ -f "$RUN_DIR/head-conversion.json" ]]; then
    cmp "$ORTHRUS_HEAD/conversion.json" "$RUN_DIR/head-conversion.json"
else
    cp "$ORTHRUS_HEAD/conversion.json" "$RUN_DIR/head-conversion.json"
fi
echo "Serving $PYPTO_REV, shared head $ORTHRUS_HEAD, results $root"
status() {
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$NPU_DEVICES" "$1" "$2" | tee -a "$root/status.tsv"
}
run_group() {
    export NPU_DEVICES="$1"
    local -a widths=(w8 w16)
    if [[ "$1" == 4,5,6,7 ]]; then widths=(w16 w8); fi
    shift
    local group width stage arms
    for group in "$@"; do
        for width in "${widths[@]}"; do
            stage="c${group//,/-}/$width"
            arms=both
            if [[ "$width" == w16 ]]; then arms=orthrus; fi
            status "$stage" RUNNING
            if ! CONCURRENCY="$group" CORE_SUITE="$width" ARM="$arms" RUN_DIR="$root/$stage" \
                PYPTO_CACHE_DIR="$cache_root/$stage" bash run.sh "$mode"; then
                status "$stage" FAILED
                return 1
            fi
            status "$stage" PASS
        done
    done
}
run_group 0,1,2,3 1 32 >>"$root/cards-0123.log" 2>&1 &
first=$!
run_group 4,5,6,7 4,8 16 >>"$root/cards-4567.log" 2>&1 &
second=$!
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
if ((failed)); then echo "Failed, see $root/status.tsv and cards-*.log" >&2; exit 1; fi
if [[ "$mode" != check ]]; then "$py" width_report.py "$root"; fi
echo "PASS $root"
