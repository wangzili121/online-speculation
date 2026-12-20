#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
ONLINE_SOURCE_REV=6ab92b12b2a06753ad46096ac61e256c43fb1a0a
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
export NPU_DEVICES=${NPU_DEVICES:-4,5,6,7}
export ONLINE_OVERNIGHT=${ONLINE_OVERNIGHT:-0}
export ONLINE_DIAGNOSIS=${ONLINE_DIAGNOSIS:-0}
if [[ "$ONLINE_OVERNIGHT" == 1 ]]; then export ONLINE_DIAGNOSIS=1; fi
if [[ "$ONLINE_DIAGNOSIS" == 1 ]]; then
    : "${ONLINE_DIAGNOSIS_BASE:?Provide previous online result directory}"
    [[ "$NPU_DEVICES" == 4,5,6,7 ]] || { echo "Diagnosis is reserved for physical cards 4-7" >&2; exit 2; }
fi
: "${RUN_DIR:?Choose an online-evaluation result directory}" "${WAVE5_OVERNIGHT:?Provide prior frozen DeepSpec fixture root}"
case "$NPU_DEVICES" in
    4,5,6,7) export PORT=39080 HCCL_IF_BASE_PORT=43000 HCCL_HOST_SOCKET_PORT_RANGE=43000-43099 HCCL_NPU_SOCKET_PORT_RANGE=43100-43199 ;;
    0,1,2,3) export PORT=38080 HCCL_IF_BASE_PORT=44000 HCCL_HOST_SOCKET_PORT_RANGE=44000-44099 HCCL_NPU_SOCKET_PORT_RANGE=44100-44199 ;;
    *) echo 'Choose one complete physical quartet' >&2; exit 2 ;;
esac
mkdir -p "$RUN_DIR/tmp"
RUN_DIR=$(cd "$RUN_DIR" && pwd -P); export RUN_DIR TMPDIR="$RUN_DIR/tmp" MAX_JOBS=8
if [[ "$ONLINE_DIAGNOSIS" == 1 ]]; then
    ONLINE_DIAGNOSIS_BASE=$(cd "$ONLINE_DIAGNOSIS_BASE" && pwd -P)
    export ONLINE_DIAGNOSIS_BASE
    [[ "$RUN_DIR" != "$ONLINE_DIAGNOSIS_BASE" && "$RUN_DIR" != "$ONLINE_DIAGNOSIS_BASE/"* ]]
    [[ $(cat "$ONLINE_DIAGNOSIS_BASE/physical-cards.txt") == "$NPU_DEVICES" ]]
    test -f "$ONLINE_DIAGNOSIS_BASE/experiments/baseline/complete.json"
fi
if [[ "${1:-}" != bound ]]; then
    export TP4_BOUND_CPUS
    TP4_BOUND_CPUS=$(python3 cpu_layout.py "${NPU_DEVICES//,/}")
    exec taskset -c "$TP4_BOUND_CPUS" bash "$0" bound
fi
exec 8>"$RUN_DIR/.online.lock"
flock -n 8 || { echo 'Online campaign already running' >&2; exit 2; }
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}; mkdir -p "$lock_dir"
IFS=, read -ra cards <<<"$NPU_DEVICES"
for card in "${cards[@]}"; do
    exec {fd}>"$lock_dir/npu$card.lock"
    flock -n "$fd" || { echo "Card $card reserved by another task" >&2; exit 2; }
done
exec {fd}>"$lock_dir/port${PORT}.lock"; flock -n "$fd" || exit 2
smi=$(command -v npu-smi || echo /usr/local/sbin/npu-smi)
check_idle() {
    local snapshot card
    snapshot=$(timeout 15s "$smi" info)
    for card in "${cards[@]}"; do
        printf '%s\n' "$snapshot" | grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" || { echo "Physical card $card busy" >&2; exit 2; }
    done
}
check_idle
printf 'Online cards=%s CPUs=%s HTTP=%s HCCL=%s/%s\n' "$NPU_DEVICES" "$TP4_BOUND_CPUS" "$PORT" "$HCCL_HOST_SOCKET_PORT_RANGE" "$HCCL_NPU_SOCKET_PORT_RANGE"
printf '%s\n' "$NPU_DEVICES" >"$RUN_DIR/physical-cards.txt"
printf '%s\n' "$TP4_BOUND_CPUS" >"$RUN_DIR/cpuset.txt"
# Keep all writable source, converter state, head, JIT and workspaces separate
# from the existing 0–3 Wave7 campaign. The runtime image itself is immutable.
base_state="$BENCH_STATE"
export BENCH_STATE="$WORK/online-eval-state-${NPU_DEVICES//,/}"
export PYPTO_REV="$ONLINE_SOURCE_REV" PYPTO_REPO="$BENCH_STATE/serving-$ONLINE_SOURCE_REV"
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$base_state/pypto-image")}
mkdir -p "$BENCH_STATE" "$BENCH_STATE/jit"
if [[ ! -f "$PYPTO_REPO/$PYPTO_SUBDIR/run.sh" || ! -f "$BENCH_STATE/converter-$HEAD_CONVERTER_REV/serving/orthrus/checkpoint.py" ]]; then
    bash setup.sh
fi
[[ $(git -C "$PYPTO_REPO" rev-parse HEAD) == "$ONLINE_SOURCE_REV" ]]
git -C "$PYPTO_REPO" diff --quiet HEAD -- "$PYPTO_SUBDIR"
source_copy="$RUN_DIR/serving"
overlay_files=(online-eval/overlay.py online-eval/eval_control.py)
if [[ "$ONLINE_DIAGNOSIS" == 1 ]]; then
    overlay_files+=(online-eval/diagnostic_overlay.py online-eval/diagnostic_control.py)
fi
overlay_id=$(sha256sum "${overlay_files[@]}" | sha256sum | cut -d' ' -f1)
if [[ ! -f "$source_copy/.evaluation-overlay" ]]; then
    mkdir -p "$source_copy"
    git -C "$PYPTO_REPO" archive HEAD "$PYPTO_SUBDIR" | tar -x -C "$source_copy" --strip-components=1
    python3 online-eval/overlay.py "$source_copy"
    if [[ "$ONLINE_DIAGNOSIS" == 1 ]]; then
        python3 online-eval/diagnostic_overlay.py "$source_copy"
    fi
    printf '%s/%s\n' "$ONLINE_SOURCE_REV" "$overlay_id" >"$source_copy/.evaluation-overlay"
fi
[[ $(cat "$source_copy/.evaluation-overlay") == "$ONLINE_SOURCE_REV/$overlay_id" ]]
raw_head=$(bash prepare-head.sh)
python3 - "$raw_head" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); c=json.loads((p/'conversion.json').read_bytes()); m=json.loads((p/'manifest.json').read_bytes())
assert c['training_step']==750 and c['input_tp']==4 and m['tp_size']==2 and m['block_size']==32
print('Step 750 K32/TP2 head verified')
PY
fixture="$WAVE5_OVERNIGHT/deep/main/w16/deepspec-full/c1-4-8/fixture.json"
if [[ -f "$RUN_DIR/frozen-deepspec.json" ]]; then cmp "$fixture" "$RUN_DIR/frozen-deepspec.json"; else cp "$fixture" "$RUN_DIR/frozen-deepspec.json"; fi
data="$WORK/data"
if [[ "$ONLINE_DIAGNOSIS" == 1 ]]; then
    cmp "$fixture" "$ONLINE_DIAGNOSIS_BASE/frozen-deepspec.json"
    cmp "$RUN_DIR/cpuset.txt" "$ONLINE_DIAGNOSIS_BASE/cpuset.txt"
    if [[ -e "$RUN_DIR/split.json" ]]; then cmp "$ONLINE_DIAGNOSIS_BASE/split.json" "$RUN_DIR/split.json"; else cp "$ONLINE_DIAGNOSIS_BASE/split.json" "$RUN_DIR/split.json"; fi
    original="$ONLINE_DIAGNOSIS_BASE/experiments/baseline/complete.json"
    if [[ -e "$RUN_DIR/original-baseline.json" ]]; then cmp "$original" "$RUN_DIR/original-baseline.json"; else cp "$original" "$RUN_DIR/original-baseline.json"; fi
    if [[ "$ONLINE_OVERNIGHT" == 1 ]]; then
        python3 - "$data" <<'PYDATA'
import sys
from pathlib import Path
from prepare import DATASETS,verified_source
p=Path(sys.argv[1])
for name in ("alpaca","livecodebench"):
    verified_source(p,name,DATASETS[name][1])
print("Verified local DeepSpec sources; no data download required")
PYDATA
    else
        python3 prepare.py --data "$data" --sources-only --datasets livecodebench
    fi
else
    python3 prepare.py --data "$data" --sources-only --datasets alpaca mt-bench arena-hard-v2
fi
check_idle
opts=(--rm --name "orthrus-online-${PORT}-$$" --label "qwen38.deepspec.run=$RUN_DIR" --network host --runtime runc --pull never --shm-size 96g --cpuset-cpus "$TP4_BOUND_CPUS"
      -e MAX_JOBS=8 -e ONLINE_DIAGNOSIS -e ONLINE_OVERNIGHT -e HCCL_IF_BASE_PORT -e HCCL_HOST_SOCKET_PORT_RANGE -e HCCL_NPU_SOCKET_PORT_RANGE
      -e PIP_INDEX_URL -e OMP_NUM_THREADS=4 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
      -e PYPTO_CACHE=1 -e PYPTO_CACHE_DIR=/jit -e TMPDIR=/result/tmp -e ASCEND_PROCESS_LOG_PATH=/result/ascend-log -e ASCEND_GLOBAL_LOG_LEVEL=3
      -v "$PWD:/eval:ro" -v "$RUN_DIR:/result" -v "$raw_head:/raw-head:ro" -v "$data:/data:ro" -v "$MODEL_ROOT:$MODEL_ROOT:ro" -v "$BENCH_STATE/jit:/jit")
if [[ "$ONLINE_DIAGNOSIS" == 1 ]]; then opts+=(-v "$ONLINE_DIAGNOSIS_BASE:/previous:ro"); fi
for dev in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do opts+=(--device "$dev"); done
for i in "${!cards[@]}"; do opts+=(--device "/dev/davinci${cards[$i]}:/dev/davinci$i"); done
for mount in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info; do [[ ! -e "$mount" ]] || opts+=(-v "$mount:$mount:ro"); done
while IFS= read -r mount; do [[ -z "$mount" ]] || opts+=(-v "$mount:$mount:ro"); done < <(python3 - "$MODEL_ROOT" <<'PY'
import sys
from pathlib import Path
print(*sorted({p.resolve().parent for p in Path(sys.argv[1]).iterdir() if p.is_symlink()}),sep='\n')
PY
)
mkdir -p "$RUN_DIR/ascend-log"
docker run "${opts[@]}" --entrypoint /bin/bash "$PYPTO_IMAGE" -ec '
    source /opt/runtime-env.sh
    unset ASCEND_RT_VISIBLE_DEVICES
    export PYTHON=/opt/orthrus-runtime/bin/python PYTHONPATH="/eval:${PYTHONPATH:-}"
    cd /result/serving
    if [[ ! -f /result/head/manifest.json ]]; then
        "$PYTHON" -m benchmarks.prepare_orthrus_online_head --model "$1" --head /raw-head --output /result/head
    fi
    "$PYTHON" -m benchmarks.prepare_orthrus_online_head --model "$1" --head /raw-head --output /result/head --verify-only
    if [[ "$ONLINE_DIAGNOSIS" == 1 ]]; then
        "$PYTHON" -m benchmarks.prepare_orthrus_online_head --model "$1" --head /raw-head --output /previous/head --verify-only
        "$PYTHON" /eval/prepare.py --model "$1" --data /data --limit 0 --datasets livecodebench --output /result/code-pool.json
        "$PYTHON" - /result "$1" <<PY
import sys
from pathlib import Path
sys.path.insert(0,"/eval/online-eval")
from diagnosis import domain_split
from experiment import load
from prepare import digest,write_json
from transformers import AutoTokenizer
p=Path(sys.argv[1]); original=load(p/"split.json"); pool=load(p/"code-pool.json")
frozen=load(p/"frozen-deepspec.json")
assert original["frozen_sha256"]==digest((p/"frozen-deepspec.json").read_bytes())
assert frozen["model_files"]==pool["model_files"] and pool["context"]==4096 and pool["max_tokens"]==2048
assert original["heldout"]==frozen["rows"]["alpaca"] and original["canary"]==frozen["rows"]["gsm8k"][:16]
tokenizer=AutoTokenizer.from_pretrained(sys.argv[2],local_files_only=True,trust_remote_code=False)
normalize=lambda row:" ".join(tokenizer.decode(row["tokens"],skip_special_tokens=True).casefold().split())
domain=domain_split(original,pool,normalize)
dest=p/"domain-split.json"
if dest.exists(): assert load(dest)==domain
write_json(dest,domain)
print("LiveCodeBench domain split",len(domain["adaptation"]),len(domain["heldout"]))
PY
        if [[ "$ONLINE_OVERNIGHT" == 1 ]]; then
            "$PYTHON" /eval/online-eval/overnight.py --source /result/serving --model "$1" --head /result/head --split /result/split.json --domain /result/domain-split.json --pack /eval/offline-data --data /data --output /result/experiments --port "$2"
        else
            "$PYTHON" /eval/online-eval/diagnosis.py --source /result/serving --model "$1" --head /result/head --split /result/split.json --baseline /result/original-baseline.json --domain /result/domain-split.json --output /result/experiments --port "$2"
        fi
        exit 0
    fi
    "$PYTHON" /eval/prepare.py --model "$1" --data /data --limit 0 --datasets alpaca mt-bench arena-hard-v2 --output /result/pool.json
    "$PYTHON" - /result "$1" <<PY
import sys
from pathlib import Path
sys.path.insert(0,"/eval/online-eval")
from experiment import prepare_split
p=Path(sys.argv[1]);prepare_split(p/"frozen-deepspec.json",p/"pool.json",p/"split.json",sys.argv[2])
PY
    "$PYTHON" /eval/online-eval/experiment.py --source /result/serving --model "$1" --head /result/head --split /result/split.json --output /result/experiments --port "$2" --gate "$3"
    if [[ -f /result/experiments/results-v3.json ]]; then
        "$PYTHON" /eval/online-eval/report.py /result/experiments /result/experiments/results-v3.json
    else
        echo "Screening stopped before main matrix; see /result/experiments/screening-v3.tsv"
    fi
' _ "$MODEL_ROOT" "$PORT" "${SPECO_GATE:-6}"
