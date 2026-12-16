#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${RUN_DIR:?Set a dedicated absolute result directory, reused when resuming}"
mode=${2:-full}
case "$mode" in check|smoke|full) ;; *) exit 2 ;; esac
source ./pins.sh
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export TP4_PARALLEL=1 LONG_VERIFY_WIDTH=8 PYPTO_ORTHRUS_CACHE_TASK_ARGS=1
export LONG_FIXTURE_DIR=${LONG_FIXTURE_DIR:-${WORK:-/workspace/models/wangzili/orthrus-eval-work}/data/long-fixtures-wave2}
mkdir -p "$RUN_DIR"
root=$(cd -- "$RUN_DIR" && pwd -P)
exec 8>"$root/.formal.lock"
flock -n 8

launch() {
    local cards=$1 suite=$2 counts=$3
    local -x NPU_DEVICES=$cards CONCURRENCY=$counts RUN_DIR="$root/${cards//,/}"
    local -x CORE_FIXTURE="$LONG_FIXTURE_DIR/$suite.json"
    bash run-core.sh "$mode" "$suite"
}

group() {
    local cards=$1 counts=$2
    if [[ "$1" == 0,1,2,3 ]]; then local other=32; else local other=16; fi
    case "${3}" in
        deepspec)
            launch "$cards" deepspec "$counts,$other" || return
            launch "$cards" deepspec-w8 "$counts" ;;
        long-pilot)
            local suite=longswe
            if [[ "$cards" == 0,1,2,3 ]]; then suite=speed; fi
            launch "$cards" "$suite" 1,4,8 ;;
        long)
            launch "$cards" speed "$counts,$other" || return
            launch "$cards" longswe "$counts,$other" ;;
    esac
}

case "${1:-}" in
    deepspec) ;;
    long|long-pilot)
        test -s "$LONG_FIXTURE_DIR/speed.json"
        test -s "$LONG_FIXTURE_DIR/longswe.json" ;;

    *) echo "Usage: bash run-formal.sh deepspec|long|long-pilot [check|smoke|full]" >&2; exit 2 ;;
esac
if [[ "$1" == long-pilot ]]; then
    "${BENCH_PYTHON:-python3}" prepare-pilot.py "$LONG_FIXTURE_DIR" "$root/fixtures"
    export LONG_FIXTURE_DIR="$root/fixtures"
fi
CORE_FROZEN_HEAD=$(bash prepare-head.sh)
export CORE_FROZEN_HEAD
if [[ -f "$root/head-conversion.json" ]]; then
    cmp "$CORE_FROZEN_HEAD/conversion.json" "$root/head-conversion.json"
else
    cp "$CORE_FROZEN_HEAD/conversion.json" "$root/head-conversion.json"
fi
group 0,1,2,3 1 "$1" >>"$root/0123-$mode.log" 2>&1 &
left=$!
group 4,5,6,7 4,8 "$1" >>"$root/4567-$mode.log" 2>&1 &
right=$!
trap 'kill "$left" "$right" 2>/dev/null || true' INT TERM
status=0
wait "$left" || status=1
wait "$right" || status=1
exit "$status"
