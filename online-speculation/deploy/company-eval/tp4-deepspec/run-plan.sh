#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set RUN_DIR to a new plan directory}"
: "${MODEL_ROOT:?Set MODEL_ROOT}"
mode=${1:-all}
case "$mode" in
    smoke|full|all) ;;
    *) printf 'Usage: bash run-plan.sh smoke|full|all\n' >&2; exit 2 ;;
esac
mkdir -p "$RUN_DIR"
root=$(cd "$RUN_DIR" && pwd -P)
exec 7>"$root/.plan.lock"
flock -n 7
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export DATA_DIR=${DATA_DIR:-$BENCH_STATE/data}
export ARM=all
export ORTHRUS_HEAD
ORTHRUS_HEAD=$(bash prepare-head.sh)
run() {
    local suite=$1 profile=$2 stage=$3 concurrency=$4
    RUN_DIR="$root/$suite-$profile-$stage" BENCH_SUITE="$suite" BLUEPRINT_PROFILE="$profile" \
        CONCURRENCY="$concurrency" bash run.sh "$stage"
}
if [[ "$mode" != full ]]; then
    run deepspec short smoke 1,8
    run blueprint short smoke 1,8
fi
if [[ "$mode" != smoke ]]; then
    run deepspec short full "${CONCURRENCY:-1,2,4,8}"
    run blueprint short full "${CONCURRENCY:-1,2,4,8}"
    if [[ "${RUN_BLUEPRINT_LONG:-1}" == 1 ]]; then
        run blueprint long full "${CONCURRENCY:-1,2,4,8}"
    fi
fi
