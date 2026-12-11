#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh

: "${MODEL_ROOT:?Set MODEL_ROOT to the shared BF16 Qwen3.8-27B directory}"
: "${RUN_DIR:?Set RUN_DIR to a new result directory or the directory to resume}"
: "${NPU_DEVICES:?Set NPU_DEVICES to four idle physical A2 cards}"
BENCH_PYTHON=${BENCH_PYTHON:-python3}
if [[ -z "${PYPTO_IMAGE:-}" && -z "${PYPTO_ENV:-}" && -s "$BENCH_STATE/pypto-image" ]]; then
    read -r PYPTO_IMAGE <"$BENCH_STATE/pypto-image"
fi
PYPTO_IMAGE=${PYPTO_IMAGE:-}
BENCH_IMAGE=${BENCH_IMAGE-$PYPTO_IMAGE}
PORT=${PORT:-18761}
CONCURRENCY=${CONCURRENCY:-1,2,4,8}
MODE=${1:-full}
arm_selection=${ARM:-both}
case "$arm_selection" in
    both) arms=(mtp3 orthrus) ;;
    mtp3|orthrus) arms=("$arm_selection") ;;
    *) printf 'ARM must be both, mtp3 or orthrus\n' >&2; exit 2 ;;
esac
if [[ "$MODE" != full && "$MODE" != smoke ]] || (( $# > 1 )); then
    printf 'Usage: bash run.sh smoke|full\n' >&2
    exit 2
fi
mkdir -p "$RUN_DIR"
RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
MODEL_ROOT=$(cd "$MODEL_ROOT" && pwd -P)
DATA_DIR=${DATA_DIR:-"$RUN_DIR/data"}
mkdir -p "$DATA_DIR"
DATA_DIR=$(cd "$DATA_DIR" && pwd -P)
if [[ "$arm_selection" != mtp3 ]]; then
    : "${PYPTO_REPO:?Set PYPTO_REPO to the Qwen3.8-27B checkout}"
    PYPTO_REPO=$(cd "$PYPTO_REPO" && pwd -P)
    GIT_REV=$(git -C "$PYPTO_REPO" rev-parse HEAD)
    if [[ "$GIT_REV" != "$PYPTO_REV" ]] || ! git -C "$PYPTO_REPO" diff --quiet HEAD -- "$PYPTO_SUBDIR"; then
        printf 'Expected a clean PyPTO serving tree at %s, found %s\n' "$PYPTO_REV" "$GIT_REV" >&2
        exit 2
    fi
    if [[ -z "${ORTHRUS_HEAD:-}" ]]; then
        ORTHRUS_HEAD=$(MODEL_ROOT="$MODEL_ROOT" PYPTO_IMAGE="$PYPTO_IMAGE" bash prepare-head.sh)
    fi
    ORTHRUS_HEAD=$(cd "$ORTHRUS_HEAD" && pwd -P)
    printf 'Orthrus head: %s\n' "$ORTHRUS_HEAD"
fi

bench() {
    if [[ -z "${BENCH_IMAGE:-}" ]]; then
        "$BENCH_PYTHON" "$@"
        return
    fi
    local opts=(--rm -i --pull=never --network=host --user "$(id -u):$(id -g)" -e HOME=/tmp
        -e "BENCH_HOST=$(hostname)"
        -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY -e ALL_PROXY
        -e https_proxy -e http_proxy -e no_proxy -e all_proxy
        -v "$PWD:$PWD:ro" -v "$MODEL_ROOT:$MODEL_ROOT:ro"
        -v "$RUN_DIR:$RUN_DIR" -v "$DATA_DIR:$DATA_DIR" -w "$PWD")
    if [[ "$arm_selection" != mtp3 ]]; then
        opts+=(-v "$ORTHRUS_HEAD:$ORTHRUS_HEAD:ro")
    fi
    docker run "${opts[@]}" --entrypoint "${BENCH_IMAGE_PYTHON:-/opt/orthrus-runtime/bin/python}" \
        "$BENCH_IMAGE" "$@"
}

exec 9>"$RUN_DIR/.lock"
flock -n 9 || { printf 'This result directory is already running\n' >&2; exit 2; }
npu_smi=$(command -v npu-smi || true)
[[ -n "$npu_smi" ]] || npu_smi=/usr/local/sbin/npu-smi
readarray -t card_ids < <(bench - "$NPU_DEVICES" "$PORT" <<'PY'
import socket, sys
cards = sys.argv[1].split(",")
if len(cards) != 4 or len(set(cards)) != 4 or any(x not in "01234567" or len(x) != 1 for x in cards):
    raise SystemExit("NPU_DEVICES must identify four distinct physical cards 0–7")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[2])))
print(*cards, sep="\n")
PY
)
[[ "${#card_ids[@]}" == 4 ]] || exit 2
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
mkdir -p "$lock_dir"
for card in "${card_ids[@]}"; do
    exec {card_lock}>"$lock_dir/npu${card}.lock"
    flock -n "$card_lock" || { printf 'Card %s is reserved by another benchmark\n' "$card" >&2; exit 2; }
done

wait_for_cards() {
    local snapshot card attempt ready
    for ((attempt=0; attempt<12; attempt++)); do
        snapshot=$("$npu_smi" info)
        ready=1
        for card in "${card_ids[@]}"; do
            if ! printf '%s\n' "$snapshot" | grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)"; then
                ready=0
            fi
        done
        if [[ "$ready" == 1 ]]; then
            return 0
        fi
        sleep 5
    done
    printf 'Cannot confirm all four cards are idle. Check npu-smi info.\n' >&2
    return 1
}

# This keeps source, data and runtime preparation outside the timed region.
if [[ "$arm_selection" != orthrus ]]; then
    docker_id=$(vllm_image_id)
fi
bench -c 'import httpx'
incoming="$RUN_DIR/fixture.pending.json"
bench prepare.py --model "$MODEL_ROOT" --data "$DATA_DIR" --output "$incoming"
if [[ -f "$RUN_DIR/fixture.json" ]]; then
    cmp "$incoming" "$RUN_DIR/fixture.json" || { printf 'Fixture differs from saved results\n' >&2; exit 2; }
    rm -- "$incoming"
else
    mv -- "$incoming" "$RUN_DIR/fixture.json"
fi
if [[ "$arm_selection" != mtp3 ]]; then
head_hash=$(bench - "$ORTHRUS_HEAD" "$MODEL_ROOT" <<'PY'
import hashlib, json, pathlib, sys
head, model = map(pathlib.Path, sys.argv[1:])
manifest = json.loads((head / "manifest.json").read_bytes())
tp = manifest.get("tp_size")
if (manifest.get("format") != "orthrus-qwen38-native-tp-v1" or tp not in (2, 4)
        or manifest.get("block_size") not in (16, 32)
        or manifest.get("hybrid_policy") != "orthrus_qwen35_reference"):
    raise SystemExit("Provide a converted full Orthrus deployment head with TP2 or TP4 shards")
for key, filename in (("base_config_sha256", "config.json"),
                      ("base_index_sha256", "model.safetensors.index.json")):
    if manifest.get(key) != hashlib.sha256((model / filename).read_bytes()).hexdigest():
        raise SystemExit(f"Orthrus head model identity mismatch: {filename}")
digest = hashlib.sha256()
for path in [head / f"rank{i}.safetensors" for i in range(tp)] + [head / "manifest.json"]:
    digest.update(path.name.encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
print(digest.hexdigest())
PY
)
    printf 'Orthrus head SHA256: %s\n' "$head_hash"
    if [[ -f "$ORTHRUS_HEAD/conversion.json" ]]; then
        if [[ -f "$RUN_DIR/head-conversion.json" ]]; then
            cmp "$ORTHRUS_HEAD/conversion.json" "$RUN_DIR/head-conversion.json" || {
                printf 'The requested head differs from the one recorded in this RUN_DIR. Use a new RUN_DIR.\n' >&2
                exit 2
            }
        else
            cp -- "$ORTHRUS_HEAD/conversion.json" "$RUN_DIR/head-conversion.json"
        fi
    fi
fi

smoke_flag=()
[[ "$MODE" == full ]] || smoke_flag=(--smoke)
server_pid=
container=
cleanup() {
    if [[ -n "$container" ]]; then
        docker stop --time 20 "$container" >/dev/null 2>&1 || true
        container=
    elif [[ -n "$server_pid" ]]; then
        kill -TERM "$server_pid" 2>/dev/null || true
        for ((i=0; i<30; i++)); do
            kill -0 "$server_pid" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$server_pid" 2>/dev/null; then
            printf 'The PyPTO service has not exited. Check pid %s\n' "$server_pid" >&2
            return 1
        fi
    fi
    if [[ -n "$server_pid" ]]; then
        wait "$server_pid" 2>/dev/null || true
        server_pid=
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

pypto_devices=$NPU_DEVICES
if [[ -n "$PYPTO_IMAGE" ]]; then
    pypto_devices=0,1,2,3
fi
pypto_args=(--model-root "$MODEL_ROOT" --orthrus-head "${ORTHRUS_HEAD:-}"
    --devices "$pypto_devices" --tp 4 --ep 1 --dp 1 --speculative-method orthrus --mtp-draft-count 0
    --max-model-len 4096 --max-output-tokens 2048 --max-num-seqs 8 --max-num-batched-tokens 2048
    --mixed-prefill-chunk-tokens 0 --kv-page-tokens 128 --kv-admission-budget-tokens 0
    --no-enable-prefix-caching --startup-timeout-s 1500 --simpler-device-strace 0 --clock-alignment 0
    --host 127.0.0.1 --port "$PORT" --served-model-name qwen38-tp4)
start_pypto() {
    if [[ -n "$PYPTO_IMAGE" ]]; then
        local opts=() dev mount logical
        if [[ -n "$container" ]]; then
            opts+=(--name "$container" --label "qwen38.deepspec.run=$RUN_DIR")
            for dev in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
                opts+=(--device "$dev")
            done
            for logical in "${!card_ids[@]}"; do
                opts+=(--device "/dev/davinci${card_ids[$logical]}:/dev/davinci$logical")
                printf 'PyPTO physical card %s maps to logical device %s\n' "${card_ids[$logical]}" "$logical"
            done
            opts+=(-e TP4_DEVICE_PREFLIGHT=1 -v "$(dirname "$PWD")/device_probe.py:/device_probe.py:ro")
        fi
        # Host device configuration uses physical IDs and can break low-level access after remapping.
        for mount in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info; do
            [[ ! -e "$mount" ]] || opts+=(-v "$mount:$mount:ro")
        done
        mkdir -p "$RUN_DIR/pypto-work/ascend-log"
        exec docker run --rm --pull=never --network=host --runtime=runc --shm-size=16g \
            "${opts[@]}" -v "$PYPTO_REPO:/serving:ro" \
            -v "$MODEL_ROOT:$MODEL_ROOT:ro" -v "$ORTHRUS_HEAD:$ORTHRUS_HEAD:ro" \
            -v "$RUN_DIR/pypto-work:/work" -w /work --entrypoint /bin/bash "$PYPTO_IMAGE" -c '
            set -eo pipefail
            source /opt/runtime-env.sh
            unset ASCEND_RT_VISIBLE_DEVICES PYPTO_SERVICE_TRACE_FILE
            export PYTHON=/opt/orthrus-runtime/bin/python TORCH_DEVICE_BACKEND_AUTOLOAD=0
            export ASCEND_PROCESS_LOG_PATH=/work/ascend-log ASCEND_GLOBAL_LOG_LEVEL=3
            export PYPTO_ORTHRUS_DIRECT_COMMIT=1 PYPTO_ORTHRUS_PACKED_DRAFT=1
            export PYPTO_ORTHRUS_PAIRED_VERIFY=1 PYPTO_ORTHRUS_FOUR_LANE=1 PYPTO_ORTHRUS_EIGHT_LANE=1
            export PYPTO_ORTHRUS_REDUCE_WORKERS=16 TP4_HOST_PROFILE=0 PYPTO_RUNTIME_LOG=warn
            export PYPTO_CACHE=1 PYPTO_CACHE_DIR=/work/jit-cache SIMPLER_HOST_STRACE_ENABLE=0
            export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
            if [[ "${TP4_DEVICE_PREFLIGHT:-0}" == 1 ]]; then
                "$PYTHON" /device_probe.py 0 1 2 3
            fi
            exec bash "$@"
        ' _ "/serving/$PYPTO_SUBDIR/run.sh" "${pypto_args[@]}" "$@"
    fi
    if [[ -n "${PYPTO_ENV:-}" ]]; then
        set +u
        source "$PYPTO_ENV"
        set -u
    fi
    unset ASCEND_RT_VISIBLE_DEVICES PYPTO_SERVICE_TRACE_FILE
    export PYPTO_ORTHRUS_DIRECT_COMMIT=1 PYPTO_ORTHRUS_PACKED_DRAFT=1
    export PYPTO_ORTHRUS_PAIRED_VERIFY=1 PYPTO_ORTHRUS_FOUR_LANE=1 PYPTO_ORTHRUS_EIGHT_LANE=1
    export PYPTO_ORTHRUS_REDUCE_WORKERS=16 TP4_HOST_PROFILE=0
    export PYPTO_RUNTIME_LOG=warn SIMPLER_HOST_STRACE_ENABLE=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0
    export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    mkdir -p "$RUN_DIR/pypto-work/ascend-log"
    cd "$RUN_DIR/pypto-work"
    export PYPTO_CACHE=1 PYPTO_CACHE_DIR="${PYPTO_CACHE_DIR:-$PWD/jit-cache}"
    exec bash "$PYPTO_REPO/$PYPTO_SUBDIR/run.sh" "${pypto_args[@]}" "$@"
}
if [[ "$arm_selection" != mtp3 ]]; then
    pypto_id=host
    if [[ -n "$PYPTO_IMAGE" ]]; then
        pypto_id=$(docker image inspect --format '{{.Id}}' "$PYPTO_IMAGE")
        bash setup.sh --check-runtime "$pypto_id" >"$RUN_DIR/pypto-runtime.log"
    fi
    (start_pypto --check-config) >"$RUN_DIR/pypto-config.json"
fi

start_vllm() {
    local route iface ip dev mount
    route=$(ip -4 route get 1.1.1.1)
    read -r iface ip < <(awk '{for (i=1;i<NF;i++) {if ($i=="dev") dev=$(i+1); if ($i=="src") src=$(i+1)} print dev, src}' <<<"$route")
    [[ -n "$iface" && -n "$ip" ]] || { printf 'Cannot determine HCCL interface\n' >&2; exit 2; }
    local opts=(--rm --name "$container" --label "qwen38.deepspec.run=$RUN_DIR"
        --network=host --runtime=runc --pull=never --shm-size=16g
        -e "HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-$iface}" -e "HCCL_IF_IP=${HCCL_IF_IP:-$ip}"
        -e "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$iface}" -e "VLLM_HOST_IP=${VLLM_HOST_IP:-$ip}"
        -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_USE_V2_MODEL_RUNNER=0
        -e HCCL_BUFFSIZE=200 -e HCCL_SOCKET_FAMILY=AF_INET
        -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
        -v "$MODEL_ROOT:/models/qwen:ro")
    for dev in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc "${card_ids[@]/#//dev/davinci}"; do
        opts+=(--device "$dev")
    done
    for mount in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info /etc/hccn.conf /etc/vnpu.cfg; do
        [[ ! -e "$mount" ]] || opts+=(-v "$mount:$mount:ro")
    done
    while IFS= read -r mount; do
        [[ -z "$mount" ]] || opts+=(-v "$mount:$mount:ro")
    done < <(bench - "$MODEL_ROOT" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
print(*sorted({p.resolve().parent for p in root.iterdir() if p.is_symlink()}), sep="\n")
PY
    )
    exec docker run "${opts[@]}" --entrypoint bash "$docker_id" -lc '
      export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/dcmi:${LD_LIBRARY_PATH:-}
      exec env -u ASCEND_RT_VISIBLE_DEVICES python -u -m vllm.entrypoints.openai.api_server "$@"
    ' _ --host 127.0.0.1 --port "$PORT" --model /models/qwen --served-model-name qwen38-tp4 \
        --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 8 \
        --max-num-batched-tokens 2048 --gpu-memory-utilization .75 --enable-chunked-prefill \
        --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,24,32]}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
}

for arm in "${arms[@]}"; do
    wait_for_cards
    printf '\nStarting %s on physical cards %s\n' "$arm" "$NPU_DEVICES"
    if [[ "$arm" == mtp3 ]]; then
        container="qwen38-deepspec-${PORT}-$$"
        identity="$VLLM_IMAGE/$docker_id/mtp3/tp4"
        (start_vllm) >>"$RUN_DIR/mtp3-server.log" 2>&1 &
    else
        [[ -z "$PYPTO_IMAGE" ]] || container="qwen38-deepspec-pypto-${PORT}-$$"
        identity="$GIT_REV/$pypto_id/$head_hash/orthrus-k16/tp4"
        (start_pypto) >>"$RUN_DIR/orthrus-server.log" 2>&1 &
    fi
    server_pid=$!
    for ((attempt=0; attempt<900; attempt++)); do
        kill -0 "$server_pid" 2>/dev/null || {
            printf '%s exited during startup. See %s/%s-server.log\n' "$arm" "$RUN_DIR" "$arm" >&2
            exit 1
        }
        if curl --noproxy '*' --silent --fail --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
            break
        fi
        sleep 2
    done
    bench bench.py "$arm" --fixture "$RUN_DIR/fixture.json" --output "$RUN_DIR" \
        --cards "$NPU_DEVICES" --url "http://127.0.0.1:$PORT" --concurrency "$CONCURRENCY" \
        --orthrus-runtime-devices "$pypto_devices" \
        --launch-identity "$identity" --ready-timeout 10 "${smoke_flag[@]}"
    cleanup
done
if [[ -d "$RUN_DIR/mtp3" && -d "$RUN_DIR/orthrus" ]]; then
    bench bench.py report --output "$RUN_DIR" --concurrency "$CONCURRENCY"
fi
