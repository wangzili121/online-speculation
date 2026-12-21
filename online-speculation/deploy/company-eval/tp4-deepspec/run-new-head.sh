#!/usr/bin/env bash
# Evaluate a new four-shard Orthrus checkpoint with the original Wave7 native MTP3 baseline.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset CORE_PREFILL_RETAKE CORE_BALANCED_RETAKE
source ./pins.sh
: "${HEAD_PT:?Point HEAD_PT at the new four-shard TP4 checkpoint}" "${RUN_DIR:?Choose a fresh result directory}" "${WAVE7_BASELINE:?Set the completed original Wave7 result directory}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export NPU_DEVICES=0,1,2,3 PORT=38070 HCCL_IF_BASE_PORT=41000
export HCCL_HOST_SOCKET_PORT_RANGE=41000-41099 HCCL_NPU_SOCKET_PORT_RANGE=41100-41199
mkdir -p "$RUN_DIR/tmp"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
export WAVE7_BASELINE=$(cd "$WAVE7_BASELINE" && pwd -P)
export HEAD_PT=$(cd "$HEAD_PT" && pwd -P)
[[ "$RUN_DIR" != "$WAVE7_BASELINE" && "$RUN_DIR" != "$WAVE7_BASELINE/"* ]]
export TMPDIR="$RUN_DIR/tmp" MAX_JOBS=8
if [[ "${1:-}" != bound ]]; then
    export TP4_EVAL_CPUSET=$(python3 cpu_layout.py 0123)
    exec taskset -c "$TP4_EVAL_CPUSET" bash "$0" bound
fi
export TP4_BOUND_CPUS="$TP4_EVAL_CPUSET"
exec 8>"$RUN_DIR/.new-head.lock"
flock -n 8 || { echo 'New-head evaluation already running' >&2; exit 2; }
export CORE_PR27=1 CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1 CORE_REQUIRE_MTP_REUSE=1 CORE_RETAKE_NEW_HEAD=1
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 CORE_GROUPED_CLOSED=0 LONG_VERIFY_WIDTH=16 DEEPSPEC_VERIFY_WIDTH=16
unset CORE_MTP_BASELINE CORE_RETAKE_BASELINE CORE_ORTHRUS_BASELINE CORE_MTP_MATCH_LENGTH CORE_PR27_SMOKE
for rev in "$CORE_SOURCE_REV" "$PR27_SOURCE_REV"; do
    if [[ ! -f "$BENCH_STATE/serving-$rev/$PYPTO_SUBDIR/run.sh" || ! -s "$BENCH_STATE/pypto-image" ]]; then
        PYPTO_REV="$rev" PYPTO_REPO="$BENCH_STATE/serving-$rev" bash setup.sh
    fi
    [[ $(git -C "$BENCH_STATE/serving-$rev" rev-parse HEAD) == "$rev" ]]
    git -C "$BENCH_STATE/serving-$rev" diff --quiet HEAD -- "$PYPTO_SUBDIR"
done
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
export CORE_FROZEN_HEAD
CORE_FROZEN_HEAD=$(bash prepare-head.sh)
old_deep="$WAVE7_BASELINE/deepspec/w16-low/deepspec-full/c1-4-8"
if cmp -s "$CORE_FROZEN_HEAD/conversion.json" "$old_deep/head-conversion.json"; then
    echo 'Selected checkpoint is identical to the original Wave7 head' >&2
    exit 2
fi
if [[ -f "$RUN_DIR/head-conversion.json" ]]; then
    cmp "$CORE_FROZEN_HEAD/conversion.json" "$RUN_DIR/head-conversion.json"
else
    cp "$CORE_FROZEN_HEAD/conversion.json" "$RUN_DIR/head-conversion.json"
fi
python3 - "$CORE_FROZEN_HEAD" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); c=json.loads((p/'conversion.json').read_bytes()); m=json.loads((p/'manifest.json').read_bytes())
assert c['input_tp']==4 and m['block_size'] in (16,32)
print('New Orthrus checkpoint:', c['training_step'], 'trained_block_size:', m['block_size'], flush=True)
PY
cells() {
    local counts=$1 datasets=$2 dataset c selected=""
    local -a slots names
    IFS=, read -ra slots <<<"$counts"
    IFS=, read -ra names <<<"$datasets"
    for dataset in "${names[@]}"; do
        for c in "${slots[@]}"; do selected="${selected:+$selected,}$dataset/c$c"; done
    done
    printf '%s' "$selected"
}
stage() {
    local suite=$1 mode=$2 counts=$3 dataset=$4 window=$5 source_mode=$6
    local suffix="" policy=tail nz=0
    if [[ "$suite" == speed ]]; then suffix=-w16; nz=1; fi
    if [[ "$window" == 8192 ]]; then policy=mean; fi
    local old="$WAVE7_BASELINE/$suite/$source_mode/$suite-full$suffix/c${counts//,/-}"
    local dest="$RUN_DIR/$suite/$mode/$suite-full$suffix/c${counts//,/-}"
    if [[ -f "$dest/.new-head-complete" ]]; then
        cmp "$RUN_DIR/head-conversion.json" "$dest/head-conversion.json"
        echo "Resume $dest"; return
    fi
    printf '%s\t%s\tRUNNING\n' "$suite" "$mode" | tee -a "$RUN_DIR/status.tsv"
    RUN_DIR="$RUN_DIR/$suite/$mode" CONCURRENCY="$counts" CORE_FIXTURE="$old/fixture.json" CORE_REPLAY_FIXTURE="$old/fixture.json" \
        CORE_CELLS="$(cells "$counts" "$dataset")" CORE_PAGED_HISTORY_NZ="$nz" CORE_DRAFT_WINDOW_TOKENS="$window" \
        CORE_DRAFT_WINDOW_POLICY="$policy" CORE_RETAKE_BASELINE="$old" bash run-core.sh full "$suite"
    status=$(cat "$dest/resource-status.txt")
    [[ "$status" == PASS ]]
    python3 - "$old" "$dest" "$dataset" "$counts" <<'PYTHON'
import csv, json, sys
from pathlib import Path
old, new = map(Path, sys.argv[1:3]); datasets, counts = sys.argv[3:]
columns = ("dataset", "C", "old_accept", "new_accept", "old_tok/s", "new_tok/s", "native_mtp3_tok/s", "new_vs_native_pct")
with (new/"head-comparison.tsv").open("w") as f:
    writer=csv.writer(f,delimiter="\t",lineterminator="\n")
    writer.writerow(columns)
    for dataset in datasets.split(","):
        for c in counts.split(","):
            relative=Path(dataset)/f"c{c}.json"
            a,b,m=[json.loads(p.read_bytes())["summary"] for p in (old/"orthrus"/relative,new/"orthrus"/relative,new/"mtp3"/relative)]
            writer.writerow((dataset,c,f'{a["draft_accepted_per_round"]:.3f}',f'{b["draft_accepted_per_round"]:.3f}',f'{a["tok_s"]:.2f}',f'{b["tok_s"]:.2f}',f'{m["tok_s"]:.2f}',f'{100*(b["tok_s"]/m["tok_s"]-1):+.2f}'))
PYTHON
    cat "$dest/head-comparison.tsv"
    touch "$dest/.new-head-complete"
    printf '%s\t%s\t%s\n' "$suite" "$mode" "$status" | tee -a "$RUN_DIR/status.tsv"
    # Summarize after every completed stage, with native MTP3 and acceptance metrics.
    python3 wave7-summary.py "$RUN_DIR" --suite "$suite" >"$RUN_DIR/$suite-report.log"
}
stage deepspec alpaca 1,4,8 alpaca 0 w16-low
stage deepspec weak-extra 1,4,8 aime25,livecodebench,mt-bench,arena-hard-v2 0 w16-low
# Both high-entropy lengths and concurrencies finish before any low-entropy request.
for entropy in high low; do
    for counts in 1 8,4; do
        stage speed "${entropy}-32k-c${counts//,/-}" "$counts" "throughput_32k-${entropy}_entropy" 0 "full-c${counts//,/-}"
    done
    for counts in 1 8,4; do
        stage speed "${entropy}-100k-c${counts//,/-}" "$counts" "throughput_100k-${entropy}_entropy" 8192 "mean100-c${counts//,/-}"
    done
done
echo "New-head evaluation complete: $RUN_DIR"
