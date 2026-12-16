#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set the shared overnight result directory}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export TP4_PARALLEL=1
unset PYPTO_ORTHRUS_CACHE_TASK_ARGS
lane=${1:-}
case "$lane" in
    deep) export NPU_DEVICES=0,1,2,3 ;;
    long) export NPU_DEVICES=4,5,6,7 ;;
    *) echo "Usage: bash run-overnight.sh deep|long" >&2; exit 2 ;;
esac
mkdir -p "$RUN_DIR/$lane" "$BENCH_STATE"
root=$(cd -- "$RUN_DIR/$lane" && pwd -P)
exec 8>"$root/.overnight.lock"
flock -n 8
# The two drivers can share source/runtime setup without racing for setup.sh.
(
    flock 9
    if [[ ! -s "$BENCH_STATE/pypto-image" || ! -f "$BENCH_STATE/serving-$CORE_SOURCE_REV/$PYPTO_SUBDIR/run.sh" ]]; then
        bash run-core.sh setup
    fi
) 9>"$BENCH_STATE/.overnight-bootstrap.lock"
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export CORE_FROZEN_HEAD
CORE_FROZEN_HEAD=$(bash prepare-head.sh)
if [[ -f "$root/head-conversion.json" ]]; then
    cmp "$CORE_FROZEN_HEAD/conversion.json" "$root/head-conversion.json"
else
    cp "$CORE_FROZEN_HEAD/conversion.json" "$root/head-conversion.json"
fi

stage() {
    local suite=$1 phase=$2 counts=$3 width=$4 baseline=${5:-}
    local base="$root/$phase/w$width" suffix=""
    if [[ "$suite" != deepspec ]]; then suffix="-w$width"; fi
    local dest="$base/$suite-full$suffix/c${counts//,/-}"
    if [[ -s "$dest/.overnight-complete" ]]; then
        [[ $(<"$dest/.overnight-complete") == "$CORE_SOURCE_REV" ]]
        printf 'Resume completed %s\n' "$dest"
        return
    fi
    printf '%s\t%s\t%s\tW%s\tRUNNING\n' "$phase" "$suite" "$counts" "$width" | tee -a "$root/status.tsv"
    if ! RUN_DIR="$base" CONCURRENCY="$counts" LONG_VERIFY_WIDTH="$width" DEEPSPEC_VERIFY_WIDTH="$width" \
        CORE_MTP_BASELINE="$baseline" CORE_FIXTURE="$root/fixtures/$suite.json" bash run-core.sh full "$suite"; then
        printf '%s\t%s\t%s\tW%s\tFAILED\n' "$phase" "$suite" "$counts" "$width" | tee -a "$root/status.tsv"
        return 1
    fi
    printf '%s\n' "$CORE_SOURCE_REV" >"$dest/.overnight-complete"
    printf '%s\t%s\t%s\tW%s\t%s\n' "$phase" "$suite" "$counts" "$width" "$(cat "$dest/resource-status.txt")" | tee -a "$root/status.tsv"
}

if [[ "$lane" == deep ]]; then
    stage deepspec main 1,4,8 16
    stage deepspec main 1,4,8 8 "$root/main/w16/deepspec-full/c1-4-8"
    stage deepspec wide 16 8
    stage deepspec wide 32 8
else
    "${BENCH_PYTHON:-python3}" overnight-fixtures.py "${LONG_FIXTURE_DIR:-$WORK/data/long-fixtures-wave2}" "$root/fixtures"
    for suite in speed longswe; do
        stage "$suite" main 8,4 8
        stage "$suite" main 8,4 16 "$root/main/w8/$suite-full-w8/c8-4"
    done
    for suite in speed longswe; do
        stage "$suite" extension 1 8
        stage "$suite" extension 1 16 "$root/extension/w8/$suite-full-w8/c1"
        stage "$suite" extension 16 8
    done
fi
