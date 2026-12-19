#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set a fresh Wave7 result directory}" "${NPU_DEVICES:?Choose 0,1,2,3 or 4,5,6,7}" "${WAVE5_OVERNIGHT:?Set frozen fixture root}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
case "$NPU_DEVICES" in
    0,1,2,3) export PORT=38070 HCCL_IF_BASE_PORT=41000 HCCL_HOST_SOCKET_PORT_RANGE=41000-41099 HCCL_NPU_SOCKET_PORT_RANGE=41100-41199 ;;
    4,5,6,7) export PORT=39070 HCCL_IF_BASE_PORT=42000 HCCL_HOST_SOCKET_PORT_RANGE=42000-42099 HCCL_NPU_SOCKET_PORT_RANGE=42100-42199 ;;
    *) echo 'Choose one complete physical TP4 group' >&2; exit 2 ;;
esac
mkdir -p "$RUN_DIR/tmp"
campaign=$(cd "$RUN_DIR" && pwd -P)
export RUN_DIR="$campaign" TMPDIR="$campaign/tmp"
if [[ "${1:-}" != bound ]]; then
    export TP4_EVAL_CPUSET
    TP4_EVAL_CPUSET=$(python3 cpu_layout.py "${NPU_DEVICES//,/}")
    exec taskset -c "$TP4_EVAL_CPUSET" bash "$0" bound
fi
export TP4_BOUND_CPUS="$TP4_EVAL_CPUSET"
exec 8>"$campaign/.wave7.lock"
flock -n 8 || { echo 'Wave7 campaign already running' >&2; exit 2; }
export CORE_PR27=1 CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1 TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1
unset CORE_MTP_BASELINE CORE_RETAKE_BASELINE CORE_ORTHRUS_BASELINE CORE_MTP_MATCH_LENGTH CORE_PR27_SMOKE
# Set up distinct immutable serving checkouts, sharing only the pinned runtime image.
for rev in "$CORE_SOURCE_REV" "$PR27_SOURCE_REV"; do
    if [[ ! -f "$BENCH_STATE/serving-$rev/$PYPTO_SUBDIR/run.sh" || ! -s "$BENCH_STATE/pypto-image" ]]; then
        PYPTO_REV="$rev" PYPTO_REPO="$BENCH_STATE/serving-$rev" bash setup.sh
    fi
    [[ $(git -C "$BENCH_STATE/serving-$rev" rev-parse HEAD) == "$rev" ]]
done
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export CORE_FROZEN_HEAD
CORE_FROZEN_HEAD=$(bash prepare-head.sh)
python3 - "$CORE_FROZEN_HEAD" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); m=json.loads((p/'manifest.json').read_bytes()); c=json.loads((p/'conversion.json').read_bytes())
assert c['training_step']==750 and c['input_tp']==4 and m['block_size']==32, (m['block_size'],c['training_step'])
print('Step 750 K32, source TP4 checkpoint confirmed')
PY
cmp "$CORE_FROZEN_HEAD/conversion.json" "$WAVE5_OVERNIGHT/deep/head-conversion.json"
fixture_deep="$WAVE5_OVERNIGHT/deep/main/w16/deepspec-full/c1-4-8/fixture.json"
fixture_long="$WAVE5_OVERNIGHT/long/fixtures"
read -ra historical <<<"${WAVE7_HISTORICAL:-$WAVE5_OVERNIGHT}"
report() { python3 wave7-summary.py "$campaign" --suite "$1" --historical "${historical[@]}"; }
stage() {
    local suite=$1 key=$2 counts=$3 width=$4 selected=$5 window=$6 grouped=$7 reference=${8:-}
    local base="$campaign/$suite/$key" suffix="" fixture="$fixture_deep" nz=0 policy=tail
    if [[ "$suite" != deepspec ]]; then suffix="-w$width"; fixture="$fixture_long/$suite.json"; nz=1; fi
    if [[ "$window" == 8192 ]]; then policy=mean; fi
    local dest="$base/$suite-full$suffix/c${counts//,/-}"
    if [[ -f "$dest/.wave7-complete" ]]; then echo "Resume $dest"; return; fi
    printf '%s\t%s\t%s\tW%s\tRUNNING\n' "$suite" "$key" "$counts" "$width" | tee -a "$campaign/status.tsv"
    RUN_DIR="$base" CONCURRENCY="$counts" LONG_VERIFY_WIDTH="$width" DEEPSPEC_VERIFY_WIDTH="$width" CORE_REPLAY_FIXTURE="$fixture" CORE_FIXTURE="$fixture" CORE_CELLS="$selected" CORE_PAGED_HISTORY_NZ="$nz" CORE_DRAFT_WINDOW_TOKENS="$window" CORE_DRAFT_WINDOW_POLICY="$policy" CORE_GROUPED_CLOSED="$grouped" CORE_RETAKE_BASELINE="$reference" bash run-core.sh full "$suite"
    printf '%s\n' "$CORE_SOURCE_REV" >"$dest/.wave7-complete"
    printf '%s\t%s\t%s\tW%s\t%s\n' "$suite" "$key" "$counts" "$width" "$(cat "$dest/resource-status.txt")" | tee -a "$campaign/status.tsv"
    report "$suite"
}
cells() {
    local counts=$1 result="" d c; shift
    local -a slots; IFS=, read -ra slots <<<"$counts"
    for d in "$@"; do for c in "${slots[@]}"; do result="${result:+$result,}$d/c$c"; done; done
    printf '%s' "$result"
}
# Smoke runs eight natural-EOS GSM8K prompts at both C1 and C4 and refuses
# to proceed on the old serial baseline, irrespective of accepted length.
smoke_dir="$campaign/smoke/deepspec-full/c1-4"
if [[ ! -s "$smoke_dir/mtp3/gsm8k/c1.json" || ! -s "$smoke_dir/mtp3/gsm8k/c4.json" ]]; then
    CORE_PR27_SMOKE=1 RUN_DIR="$campaign/smoke" CONCURRENCY=1,4 CORE_REPLAY_FIXTURE="$fixture_deep" CORE_CELLS=gsm8k/c1,gsm8k/c4 DEEPSPEC_VERIFY_WIDTH=16 CORE_GROUPED_CLOSED=0 CORE_DRAFT_WINDOW_TOKENS=0 CORE_DRAFT_WINDOW_POLICY=tail CORE_PAGED_HISTORY_NZ=0 bash run-core.sh full deepspec
fi
cmp "$fixture_deep" "$smoke_dir/fixture.json"
python3 wave7-summary.py --smoke "$smoke_dir"
if [[ ! -f "$smoke_dir/resource-status.txt" ]]; then
    printf 'PASS\n' >"$smoke_dir/resource-status.txt"
    printf 'c1-4\tPASS\n' >>"$campaign/smoke/deepspec-full/status.tsv"
fi
stage deepspec w16-low 1,4,8 16 '' 0 0
for c in 16 32; do stage deepspec "w16-c$c" "$c" 16 '' 0 1; done
if [[ "${WAVE7_W8:-0}" == 1 ]]; then
    stage deepspec w8-low 1,4,8 8 '' 0 0 "$campaign/deepspec/w16-low/deepspec-full/c1-4-8"
fi
for counts in 1 8,4; do
    stage longswe "full-c${counts//,/-}" "$counts" 16 "$(cells "$counts" longswe-32k longswe-64k)" 0 0
    stage longswe "mean128-c${counts//,/-}" "$counts" 16 "$(cells "$counts" longswe-128k)" 8192 0
done
for counts in 1 8,4; do
    stage speed "full-c${counts//,/-}" "$counts" 16 "$(cells "$counts" throughput_32k-low_entropy throughput_32k-high_entropy)" 0 0
    stage speed "mean100-c${counts//,/-}" "$counts" 16 "$(cells "$counts" throughput_100k-low_entropy throughput_100k-high_entropy)" 8192 0
done
