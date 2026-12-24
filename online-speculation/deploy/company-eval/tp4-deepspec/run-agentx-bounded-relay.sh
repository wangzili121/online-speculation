#!/usr/bin/env bash
# Reserve the second quartet and run the explicitly gated bounded campaign.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $(hostname -s) == node7 ]] || { echo 'This relay runs on node7 only'; exit 2; }
: "${RUN_DIR:?Set a fresh campaign directory}"
root=$(cd "$RUN_DIR" && pwd -P)
exec 9>"$root/.relay.lock"
flock -n 9
[[ ! -e "$root/status.tsv" ]] || { echo 'Use a fresh result directory'; exit 2; }

status() { printf '%s\n' "$1" | tee -a "$root/status.tsv"; }
trap 'rc=$?; if (( rc )) && [[ $(tail -n 1 "$root/status.tsv") != GATE_FAILED ]]; then status FAILED; fi' EXIT
status SETUP
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
mkdir -p "$lock_dir"
for card in 4 5 6 7; do
    exec {fd}>"$lock_dir/npu${card}.lock"
    flock -n "$fd" || { echo "Physical card $card is locked"; exit 2; }
done
all_idle() {
    local snapshot card
    snapshot=$(timeout 15s npu-smi info) || return 1
    for card in {0..7}; do
        grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<<"$snapshot" ||
            { echo "Physical card $card is busy"; return 1; }
    done
}
all_idle
mkdir "$root/official"
status OFFICIAL_RUNNING
rc=0
AGENTX_BOUNDED_RELAY=1 RUN_DIR="$root/official" bash run-agentx-scheduler.sh official 0123 \
    >"$root/official/driver.log" 2>&1 || rc=$?
if ! python3 agentx-bounded-relay.py "$root" --gate "$rc"; then
    status GATE_FAILED
    exit 1
fi

# The first server has exited. Allow time for device teardown before starting the second.
for attempt in {1..12}; do
    if all_idle; then break; fi
    if [[ "$attempt" == 12 ]]; then exit 2; fi
    sleep 5
done
mkdir "$root/fixed"
status FIXED_RUNNING
RUN_DIR="$root/fixed" bash run-agentx-scheduler.sh fixed 0123 >"$root/fixed/driver.log" 2>&1
ln -s fixed/0123/agentx-32trees.html "$root/agentx-32trees.html"
status PASS
