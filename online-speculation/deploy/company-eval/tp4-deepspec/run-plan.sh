#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set RUN_DIR to a plan directory}"
: "${MODEL_ROOT:?Set MODEL_ROOT}"
mode=${1:-all}
case "$mode" in
    smoke|full|all|extended) ;;
    *) printf 'Usage: bash run-plan.sh smoke|full|all|extended\n' >&2; exit 2 ;;
esac
plan=${BENCH_PLAN:-all}
case "$plan" in
    all|deepspec|blueprint) ;;
    *) printf 'BENCH_PLAN must be all, deepspec or blueprint\n' >&2; exit 2 ;;
esac
if [[ "$mode/$plan" == extended/deepspec ]]; then
    printf 'extended applies to Blueprint only\n' >&2
    exit 2
fi
mkdir -p "$RUN_DIR"
root=$(cd "$RUN_DIR" && pwd -P)
exec 7>"$root/.plan.lock"
flock -n 7
revision_record="$root/serving-revision"
if [[ -f "$revision_record" ]]; then
    if [[ $(<"$revision_record") != "$PYPTO_REV" ]]; then
        printf 'Serving revision changed. Choose a fresh RUN_DIR.\n' >&2
        exit 2
    fi
elif [[ -s "$root/status.tsv" ]]; then
    printf 'Saved results predate serving revision tracking. Choose a fresh RUN_DIR.\n' >&2
    exit 2
else
    printf '%s\n' "$PYPTO_REV" >"$revision_record"
fi
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export DATA_DIR=${DATA_DIR:-${WORK:-/workspace/models/wangzili/orthrus-eval-work}/data}
export ARM=all
export ORTHRUS_HEAD
ORTHRUS_HEAD=$(bash prepare-head.sh)
if [[ -s "$root/head-conversion.json" ]]; then
    cmp "$ORTHRUS_HEAD/conversion.json" "$root/head-conversion.json" || {
        printf 'The weights changed since this plan started. Choose a fresh RUN_DIR.\n' >&2
        exit 2
    }
else
    cp "$ORTHRUS_HEAD/conversion.json" "$root/head-conversion.json"
fi
status="$root/status.tsv"
[[ -f "$status" ]] || printf 'stage\tstatus\tresult\n' >"$status"
failed=0

note() {
    printf '%s\t%s\t%s\n' "$@" | tee -a "$status"
}

run() {
    local suite=$1 profile=$2 stage=$3 concurrency=$4 name dest
    name="$suite-$profile-$stage"
    dest="$root/$name"
    if awk -F '\t' -v name="$name" '$1 == name && $2 == "PASS" { ok=1 } END { exit !ok }' "$status"; then
        return 0
    fi
    if [[ -d "$dest" ]]; then
        dest=$(mktemp -d "$root/$name-retry.XXXXXX")
    fi
    note "$name" RUNNING "$dest"
    if RUN_DIR="$dest" BENCH_SUITE="$suite" BLUEPRINT_PROFILE="$profile" \
        CONCURRENCY="$concurrency" bash run.sh "$stage"; then
        note "$name" PASS "$dest"
    else
        note "$name" FAILED "$dest"
        failed=1
        return 1
    fi
}

matrix=${CONCURRENCY:-1,4,8}
natural_matrix=$matrix
if [[ ",$matrix," != *,1,* ]]; then natural_matrix="1,$matrix"; fi
deepspec_ready=0
blueprint_ready=0
if [[ "$plan" != blueprint && "$mode" != extended ]]; then
    if [[ "$mode" == full ]] || run deepspec short smoke 1,8; then deepspec_ready=1; fi
fi
if [[ "$plan" != deepspec ]]; then
    if [[ "$mode" == full || "$mode" == extended ]] || run blueprint short smoke 1,8; then blueprint_ready=1; fi
fi
if [[ "$mode" == all || "$mode" == full ]]; then
    if (( deepspec_ready )) && run deepspec short full "$natural_matrix"; then
        LENGTH_REFERENCE=$(awk -F '\t' '$1 == "deepspec-short-full" && $2 == "PASS" { path=$3 } END { print path }' "$status")
        export LENGTH_REFERENCE
        run deepspec matched full "$matrix" || true
    fi
    if (( blueprint_ready )); then
        run blueprint short full "$matrix" || true
        if [[ "${RUN_BLUEPRINT_LONG:-1}" == 1 ]]; then
            run blueprint long full "$matrix" || true
        fi
    fi
fi
if [[ "$mode" != smoke ]] && (( blueprint_ready )); then
    for profile in cold warm decode; do
        run blueprint "$profile" full "$matrix" || true
    done
    if bash setup-aiperf.sh agentx >>"$root/agentx-data.log" 2>&1; then
        if run agentx trace smoke 1; then
            run agentx trace full "$matrix" || true
        fi
    else
        note agentx-data FAILED "$root/agentx-data.log"
        tail -n 12 "$root/agentx-data.log" >&2
        failed=1
    fi
fi
exit "$failed"
