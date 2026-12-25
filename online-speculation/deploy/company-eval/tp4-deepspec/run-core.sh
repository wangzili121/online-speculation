#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYPTO_REV PYPTO_REPO DEEPSPEC_BASELINE_RUN ORTHRUS_HEAD LENGTH_REFERENCE
source ./pins.sh
export PYPTO_REV="$CORE_SOURCE_REV" PYPTO_REPO="$BENCH_STATE/serving-$CORE_SOURCE_REV"
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
mode=${1:-check}
case "$mode" in
    setup) exec bash setup.sh ;;
    smoke|full|check) ;;
    *) echo "Usage: bash run-core.sh setup|check|smoke|full [short|deepspec|deepspec-w8|speed|longswe]" >&2; exit 2 ;;
esac
export CORE_SUITE=${2:-short} ARM=both BENCH_SUITE=deepspec BLUEPRINT_PROFILE=short DEEPSPEC_M64=0 DATASET_LIMIT=64
preview=()
case "$CORE_SUITE" in
    deepspec-w8) groups=(1,4,8) ;;
    short|deepspec) groups=(1,4,8 16 32) ;;
    speed|longswe)
        : "${CORE_FIXTURE:?Set CORE_FIXTURE to a frozen prompt JSON for this length group}"
        : "${CONCURRENCY:?Select the planned concurrencies for this length group}"
        preview=(--fixture "$CORE_FIXTURE")
        ;;
    *) echo "Unknown core suite $CORE_SUITE" >&2; exit 2 ;;
esac
if [[ -n "${CONCURRENCY:-}" ]]; then
    [[ "$CONCURRENCY" =~ ^(1|2|4|8|16|32)(,(1|2|4|8|16|32))*$ ]] || exit 2
    IFS=, read -ra counts <<<"$CONCURRENCY"
    small=
    wide=()
    seen=,
    for c in "${counts[@]}"; do
        [[ "$seen" != *",$c,"* ]] || { echo "Duplicate C$c" >&2; exit 2; }
        seen+="$c,"
        if ((c <= 8)); then small="${small:+$small,}$c"; else wide+=("$c"); fi
    done
    groups=()
    if [[ -n "$small" ]]; then groups+=("$small"); fi
    if (( ${#wide[@]} )); then groups+=("${wide[@]}"); fi
fi
if [[ "${CORE_ULTIMATE:-0}" == 1 ]]; then
    : "${CONCURRENCY:?Ultimate campaign requires explicit ordered concurrencies}"
    groups=("$CONCURRENCY")
fi
: "${RUN_DIR:?Choose a result directory}" "${NPU_DEVICES:?Select four physical A2 cards}"
for group in "${groups[@]}"; do
    "${BENCH_PYTHON:-python3}" core_profile.py "$CORE_SUITE" "$group" --preview "${preview[@]}"
done
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export ORTHRUS_HEAD
ORTHRUS_HEAD=${CORE_FROZEN_HEAD:-$(bash prepare-head.sh)}
root="$RUN_DIR/$CORE_SUITE-$mode"
if [[ "$CORE_SUITE" == speed || "$CORE_SUITE" == longswe ]]; then
    root="$root-w${LONG_VERIFY_WIDTH:-8}"
fi
mkdir -p "$root"
exec 7>"$root/.plan.lock"
flock -n 7 || { echo "Benchmark stage already running: $root" >&2; exit 2; }
if [[ -e "$root/head-conversion.json" ]]; then
    cmp "$ORTHRUS_HEAD/conversion.json" "$root/head-conversion.json"
else
    cp "$ORTHRUS_HEAD/conversion.json" "$root/head-conversion.json"
fi
for group in "${groups[@]}"; do
    name="c${group//,/-}"
    echo "$CORE_SOURCE_REV $CORE_SUITE $mode $group on $NPU_DEVICES"
    printf '%s\tRUNNING\n' "$name" >> "$root/status.tsv"
    if [[ "${CORE_ULTIMATE_MATCHED:-0}" == 1 && -n "${ULTIMATE_REUSE_ROOT:-}" ]]; then
        "$BENCH_PYTHON" - "$ULTIMATE_REUSE_ROOT/$CORE_SUITE/${root##*/}/$name" "$root/$name" "$CORE_REPLAY_FIXTURE" "$CORE_SUITE" "$group" "$NPU_DEVICES" "$PYPTO_IMAGE" <<'PYSEED'
import sys,socket,json
from pathlib import Path
import ultimate_match,core_profile
source,dest,fixture=map(Path,sys.argv[1:4]);suite,counts,cards,image=sys.argv[4:]
p=core_profile.profile(suite,tuple(map(int,counts.split(','))),json.loads(fixture.read_bytes()))
print('Reused equal-length MTP3 cells:',ultimate_match.seed_baseline(source,dest,fixture,p,socket.gethostname(),cards,image))
PYSEED
    fi
    if [[ "${TP4_ACCEPTANCE_8688:-0}" == 1 ]]; then
        [[ "$CORE_ULTIMATE_MATCHED" == 1 && -n "$ULTIMATE_REUSE_ROOT" && "$mode" == full ]] || exit 2
        python3 acceptance-report.py seed "$root/$name" "$ULTIMATE_REUSE_ROOT/$CORE_SUITE/${root##*/}/$name"
        export ARM=orthrus
    fi
    if ! RUN_DIR="$root/$name" CONCURRENCY="$group" bash run.sh "$mode"; then
        printf '%s\tFAILED\n' "$name" | tee -a "$root/status.tsv"
        exit 1
    fi
    status=$(cat "$root/$name/resource-status.txt")
    printf '%s\t%s\n' "$name" "$status" | tee -a "$root/status.tsv"
done
