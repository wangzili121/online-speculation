#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$here/pins.sh"

: "${MODEL_ROOT:?Set MODEL_ROOT to the shared BF16 Qwen3.8-27B directory}"
: "${PYPTO_IMAGE:?Run setup.sh first or provide a compatible PyPTO runtime image}"
head_source=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft_step_500}
expected_step=
while (( $# )); do
    case "$1" in
        --head-dir) head_source=${2:?Missing checkpoint directory} ;;
        --step) expected_step=${2:?Missing step} ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift 2
done
head_source=$(cd "$head_source" && pwd -P)
model=$(cd "$MODEL_ROOT" && pwd -P)
test -s "$HEAD_CONVERTER_DIR/serving/orthrus/checkpoint.py" || {
    printf 'Missing checkpoint schema. Run bash setup.sh first.\n' >&2
    exit 2
}

python=${BENCH_PYTHON:-python3}
printf 'Checking four HEAD_PT shard SHA256 values in %s\n' "$head_source" >&2
input_hashes=$("$python" - "$head_source" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

shards = sorted(Path(sys.argv[1]).glob("*.pt"))
if len(shards) != 4 or not all(path.is_file() for path in shards):
    raise SystemExit("HEAD_PT must contain exactly four TP4 deployment .pt files")
hashes = {}
for path in shards:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    hashes[path.name] = digest.hexdigest()
print(json.dumps(hashes, sort_keys=True))
PY
)

# Include the converter version so a format or sharding change gets a fresh export.
cache_key=$(printf '%s\n' "$input_hashes" "$HEAD_CONVERTER_REV" \
    "$(sha256sum "$here/../convert_head.py" "$here/../modelscope-shards.json" | cut -d ' ' -f1)" |
    sha256sum | cut -d ' ' -f1)
cache_root="$BENCH_STATE/heads"
mkdir -p "$cache_root"
target="$cache_root/$cache_key"
check_converted() {
    "$python" - "$1" "$input_hashes" "$expected_step" <<'PY'
import json
import sys
from pathlib import Path

head = Path(sys.argv[1])
meta = json.loads((head / "conversion.json").read_bytes())
manifest = json.loads((head / "manifest.json").read_bytes())
if (meta.get("input_tp") != 4 or meta.get("input_rank_sha256") != json.loads(sys.argv[2])
        or type(meta.get("training_step")) is not int
        or (sys.argv[3] and meta["training_step"] != int(sys.argv[3]))
        or manifest.get("tp_size") != 2
        or not all((head / f"rank{i}.safetensors").is_file() for i in range(2))):
    raise SystemExit("Converted head does not match the four current checkpoint files")
print(f"Orthrus training step {meta['training_step']}, source TP{meta['input_tp']}", file=sys.stderr)
PY
}

# The converter publishes a completed directory by atomic rename.
# Readers of an existing immutable export do not need the writer's lock.
if [[ -d "$target" ]]; then
    check_converted "$target"
    printf '%s\n' "$target"
    exit
fi
exec 8>"$cache_root/$cache_key.lock"
if ! flock -n 8; then
    printf 'Waiting for head conversion lock (up to 300 seconds): %s\n' "$cache_root/$cache_key.lock" >&2
    flock -w 300 8 || { echo "Head conversion lock timed out" >&2; exit 2; }
fi
if [[ ! -d "$target" ]]; then
    printf 'Converting current checkpoint files in %s\n' "$head_source" >&2
    scratch=$(mktemp -d "$cache_root/.conversion.XXXXXXXX")
    trap 'rm -rf -- "$scratch"' EXIT
    model_mounts=(-v "$model:/model:ro")
    if [[ ! -s "$model/.cache/huggingface/download/config.json.metadata" ]]; then
        "$python" "$here/../depth-study/model_view.py" \
            "$model" "$here/../modelscope-shards.json" "$scratch/model-view" >&2
        model_mounts=(-v "$model:/model-assets:ro" -v "$scratch/model-view:/model:ro")
    fi
    cpu_opts=()
    if [[ -n "${TP4_BOUND_CPUS:-}" ]]; then cpu_opts+=(--cpuset-cpus "$TP4_BOUND_CPUS"); fi
    docker run "${cpu_opts[@]}" --rm --pull=never --network=none --user "$(id -u):$(id -g)" \
        -e HOME=/tmp -e OMP_NUM_THREADS=4 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -v "$head_source:/checkpoint:ro" "${model_mounts[@]}" \
        -v "$(dirname "$here"):/company:ro" -v "$HEAD_CONVERTER_DIR:/convert-src:ro" \
        -v "$scratch:/output" --entrypoint /bin/bash "$PYPTO_IMAGE" -ec '
        source /opt/runtime-env.sh
        export PYTHONPATH="/convert-src:$PYTHONPATH"
        exec python /company/convert_head.py /checkpoint --model /model --output /output/head
    ' >&2
    check_converted "$scratch/head"
    mv -- "$scratch/head" "$target"
else
    check_converted "$target"
fi
printf '%s\n' "$target"
