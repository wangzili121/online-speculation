#!/usr/bin/env bash
# Wait for the corresponding existing quartet campaign; never terminate it.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set a fresh follow-up result directory}"
case "${1:-}" in
    agentx)
        : "${AGENTX_MTP3_BASELINE:?Set the active PR28 MTP3 campaign}"
        prior=$AGENTX_MTP3_BASELINE
        lock=.agentx-campaign.lock
        group=4567
        cards=(4 5 6 7)
        ;;
    fixed32)
        : "${PRIOR_AGENTX_C32:?Set the completed official C32 Orthrus campaign}"
        prior=$PRIOR_AGENTX_C32
        lock=.agentx-campaign.lock
        group=4567
        cards=(4 5 6 7)
        ;;
    remaining)
        : "${PRIOR_PR28_RUN:?Set the active PR28 priority campaign}"
        prior=$PRIOR_PR28_RUN
        lock=.new-head.lock
        group=0123
        cards=(0 1 2 3)
        ;;
    *) echo "Usage: bash run-pr28-queued.sh agentx|fixed32|remaining" >&2; exit 2 ;;
esac
prior=$(cd "$prior" && pwd -P)
mkdir -p "$RUN_DIR" "$BENCH_STATE"
RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
export RUN_DIR
[[ "$RUN_DIR" != "$prior" && "$RUN_DIR" != "$prior/"* ]]
exec {queue_fd}>"$BENCH_STATE/pr28-followup-$group.lock"
flock -n "$queue_fd" || { echo "A follow-up is already queued on $group" >&2; exit 2; }
echo "Waiting for $group predecessor: $prior"
while [[ ! -f "$prior/$lock" ]]; do sleep 15; done
exec 7<"$prior/$lock"
while ! flock -s -w 60 7; do
    echo "Predecessor still running on $group ($(date -Is))"
done
if [[ "$1" == agentx ]]; then
    for c in 32 16; do
        awk -v c="C$c" '$1=="mtp3" && $2==c {status=$5} END{exit status!="PASS"}' "$prior/status.tsv" || {
            echo "Predecessor MTP3 C$c did not finish validly: $prior" >&2; exit 2;
        }
    done
elif [[ "$1" == fixed32 ]]; then
    awk '$1=="orthrus" && $2=="C32" {status=$5} END{exit status!="PASS"}' "$prior/status.tsv" || {
        echo "Official Orthrus C32 did not finish validly: $prior" >&2; exit 2;
    }
else
    for entry in 'speed high-32k-c1' 'speed high-32k-c4-8' 'deepspec weak-low' 'deepspec weak-c16'; do
        read -r suite stage <<<"$entry"
        awk -v s="$suite" -v m="$stage" '$1==s && $2==m {status=$3}
            END{exit !(status=="PASS" || status=="PARTIAL" || status=="REVIEW" || status=="SKIPPED_KV")}' "$prior/status.tsv" || {
            echo "Predecessor stage $entry did not finish: $prior" >&2; exit 2;
        }
    done
    test -f "$prior/head-conversion.json"
    test -s "$prior/speed-summary.tsv" && test -s "$prior/deepspec-summary.tsv"
fi
flock -u 7
exec 7<&-
echo "Predecessor finished; checking idle cards $group"
while true; do
    snapshot=$(timeout 10s npu-smi info) || { sleep 15; continue; }
    idle=1
    for card in "${cards[@]}"; do
        if ! grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<<"$snapshot"; then idle=0; fi
    done
    if (( idle )); then break; fi
    echo "Waiting for physical cards $group to become idle"
    sleep 30
done
if [[ "$1" == agentx ]]; then
    export AGENTX_MTP3_BASELINE="$prior" AGENTX_CAMPAIGN=orthrus-only
    exec bash run-pr28-agentx.sh
elif [[ "$1" == fixed32 ]]; then
    export PRIOR_AGENTX_C32="$prior" AGENTX_CAMPAIGN=fixed32 AGENTX_CONCURRENCIES=32
    exec bash run-pr28-agentx.sh
else
    export PRIOR_PR28_RUN="$prior" PR28_NEW_HEAD_PHASE=remaining
    exec bash run-pr28-new-head.sh
fi
