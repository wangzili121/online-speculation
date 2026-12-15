#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set RUN_DIR to a plan directory}"
: "${MODEL_ROOT:?Set MODEL_ROOT}"
mode=${1:-all}
case "$mode" in
    smoke|full|all) ;;
    *) printf 'Usage: bash run-plan.sh smoke|full|all\n' >&2; exit 2 ;;
esac
plan=${BENCH_PLAN:-all}
case "$plan" in
    all|deepspec|blueprint) ;;
    *) printf 'BENCH_PLAN must be all, deepspec or blueprint\n' >&2; exit 2 ;;
esac
mkdir -p "$RUN_DIR"
root=$(cd "$RUN_DIR" && pwd -P)
if [[ "$plan" != blueprint && -n "${DEEPSPEC_BASELINE_RUN:-}" ]]; then
    if [[ -f "$DEEPSPEC_BASELINE_RUN" && "${DEEPSPEC_BASELINE_RUN##*/}" == driver.log ]]; then
        DEEPSPEC_BASELINE_RUN=$(dirname -- "$DEEPSPEC_BASELINE_RUN")
    fi
    DEEPSPEC_BASELINE_RUN=$(cd -- "$DEEPSPEC_BASELINE_RUN" && pwd -P)
    if [[ "$root/" == "$DEEPSPEC_BASELINE_RUN/"* ]]; then
        printf 'Choose a fresh RUN_DIR outside the baseline plan.\n' >&2
        exit 2
    fi
    export DEEPSPEC_BASELINE_RUN
fi
exec 7>"$root/.plan.lock"
flock -n 7
revision_record="$root/serving-revision"
revision=$PYPTO_REV
if [[ "$plan" != deepspec ]]; then
    if [[ "${LONG_VERIFY_WIDTH:-8}" != 8 ]]; then
        echo 'Blueprint includes Dual-View. Use LONG_VERIFY_WIDTH=8.' >&2
        exit 2
    fi
    revision=$CORE_SOURCE_REV
    if [[ "$plan" == all ]]; then revision="$PYPTO_REV+$CORE_SOURCE_REV"; fi
    if [[ ! -d "$BENCH_STATE/serving-$CORE_SOURCE_REV/$PYPTO_SUBDIR" ]]; then
        echo 'Prepare the Blueprint checkout with bash run-core.sh setup' >&2
        exit 2
    fi
fi
if [[ -f "$revision_record" ]]; then
    if [[ $(<"$revision_record") != "$revision" ]]; then
        printf 'Serving revision changed. Choose a fresh RUN_DIR.\n' >&2
        exit 2
    fi
elif [[ -s "$root/status.tsv" ]]; then
    printf 'Saved results predate serving revision tracking. Choose a fresh RUN_DIR.\n' >&2
    exit 2
else
    printf '%s\n' "$revision" >"$revision_record"
fi
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export DATA_DIR=${DATA_DIR:-${WORK:-/workspace/models/wangzili/orthrus-eval-work}/data}
export ARM=all
export DEEPSPEC_M64=${DEEPSPEC_M64:-1}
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
    local suite=$1 profile=$2 stage=$3 concurrency=$4 name dest arm=$ARM
    if [[ "$suite/$stage" == deepspec/smoke && -n "${DEEPSPEC_BASELINE_RUN:-}" ]]; then
        arm=orthrus
    fi
    if [[ "$suite" != deepspec ]]; then
        local -x PYPTO_REV="$CORE_SOURCE_REV" PYPTO_REPO="$BENCH_STATE/serving-$CORE_SOURCE_REV"
    fi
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
        CONCURRENCY="$concurrency" ARM="$arm" bash run.sh "$stage"; then
        note "$name" PASS "$dest"
    else
        note "$name" FAILED "$dest"
        failed=1
        return 1
    fi
}

matrix=${CONCURRENCY:-1,4,8}
if [[ "$plan" != deepspec ]]; then
    export TP4_LONG_FUSED_VOCAB=1
    export BLUEPRINT_PLAN="$root/blueprint-plan.json"
    if [[ ! -f "$BLUEPRINT_PLAN" ]] && grep -Eq '^(blueprint|agentx)-' "$status"; then
        printf 'Saved results use a different Blueprint protocol. Choose a fresh RUN_DIR.\n' >&2
        exit 2
    fi
    "${BENCH_PYTHON:-python3}" blueprint.py plan --wave2 --out "$BLUEPRINT_PLAN" \
        --concurrency "$matrix" --long-fused-vocab "$TP4_LONG_FUSED_VOCAB"
fi

if [[ "$plan" != blueprint ]]; then
    deepspec_record="$root/deepspec-matrix"
    config="$matrix/$DEEPSPEC_M64"
    if [[ -n "${DEEPSPEC_BASELINE_RUN:-}" ]]; then
        config="$config/$DEEPSPEC_BASELINE_RUN"
    fi
    if [[ -s "$deepspec_record" && $(<"$deepspec_record") != "$config" ]]; then
        printf 'DeepSpec concurrency, verifier or baseline source changed. Choose a fresh RUN_DIR.\n' >&2
        exit 2
    fi
    printf '%s\n' "$config" >"$deepspec_record"
    natural_matrix=$matrix
    if [[ ",$matrix," != *,1,* ]]; then natural_matrix="1,$matrix"; fi
    if [[ "$mode" == smoke ]]; then
        run deepspec short smoke 1,8 || true
    elif { [[ "$mode" == full ]] || run deepspec short smoke 1,8; } &&
        run deepspec short full "$natural_matrix"; then
        LENGTH_REFERENCE=$(awk -F '\t' '$1 == "deepspec-short-full" && $2 == "PASS" { path=$3 } END { print path }' "$status")
        export LENGTH_REFERENCE
        run deepspec matched full "$matrix" || true
    fi
fi

if [[ "$plan" != deepspec ]] && run blueprint preflight smoke 1 && [[ "$mode" != smoke ]] &&
    run blueprint initial-c1 full 1 && run blueprint initial-c4 full 4; then
    run blueprint low full 16 || exit 1
    run blueprint normal full 32 || exit 1
    if bash setup-aiperf.sh agentx >>"$root/agentx-data.log" 2>&1; then
        if run agentx trace full "$matrix"; then
            for profile in cold warm decode; do
                run blueprint "$profile" full "$matrix" || true
            done
        fi
    else
        note agentx-data FAILED "$root/agentx-data.log"
        tail -n 12 "$root/agentx-data.log" >&2
        failed=1
    fi
fi
exit "$failed"
