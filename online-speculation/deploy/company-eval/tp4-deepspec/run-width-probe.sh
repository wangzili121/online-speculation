#!/usr/bin/env bash
# Standalone TP4 greedy quality probe; no HTTP/PyPTO serving process.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set a new result directory}"
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export HEAD_PT=${HEAD_PT:-/workspace/models/wangzili/best_tpf_draft}
export NPU_DEVICES=4,5,6,7
export PROBE_OFFSETS=${PROBE_OFFSETS:-0,8} PROBE_TIME_BUDGET=${PROBE_TIME_BUDGET:-900}
mkdir -p "$RUN_DIR"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
if [[ "${1:-}" != bound ]]; then
    export TP4_BOUND_CPUS=$(python3 cpu_layout.py 4567)
    exec taskset -c "$TP4_BOUND_CPUS" bash "$0" bound
fi
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
mkdir -p "$lock_dir"
exec 8>"$RUN_DIR/.width-probe.lock"
flock -n 8 || { echo 'This probe is already running' >&2; exit 2; }
for card in 4 5 6 7; do
    exec {card_lock}>"$lock_dir/npu${card}.lock"
    flock -n "$card_lock" || { echo "Card $card is reserved" >&2; exit 2; }
done
snapshot=$(timeout 10s npu-smi info)
for card in 4 5 6 7; do
    grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<<"$snapshot" || { echo "Card $card is not confirmed idle" >&2; exit 2; }
done
printf 'Reserved physical cards 4,5,6,7; CPU group 4567\n'
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
image=$(vllm_image_id)
[[ "$image" == sha256:* ]]
head=$(bash prepare-head.sh)
prior=${PRIOR_PR28_RUN:-$(cat "$WORK/results/latest-pr28-new-head.txt")}
deep="$prior/deepspec/weak-low/deepspec-full/c1-4-8/fixture.json"
speed="$prior/speed/high-32k-c1/speed-full-w16/c1/fixture.json"
for input in "$deep" "$speed" "$head/manifest.json" "$head/conversion.json" "$MODEL_ROOT/config.json"; do test -s "$input"; done
route=$(ip -4 route get 1.1.1.1)
read -r iface ip < <(awk '{for (i=1;i<NF;i++) {if ($i=="dev") dev=$(i+1); if ($i=="src") src=$(i+1)} print dev,src}' <<<"$route")
[[ -n "$iface" && -n "$ip" ]]
src=$(cd ../../../src && pwd -P)
name="orthrus-width-probe-$$"
opts=(--rm --name "$name" --label "qwen38.deepspec.run=$RUN_DIR" --network=host --runtime=runc --pull=never --shm-size=16g
    --cpuset-cpus "$TP4_BOUND_CPUS" -e "HCCL_SOCKET_IFNAME=$iface" -e "HCCL_IF_IP=$ip" -e "GLOO_SOCKET_IFNAME=$iface" -e "VLLM_HOST_IP=$ip"
    -e HCCL_IF_BASE_PORT=44000 -e HCCL_HOST_SOCKET_PORT_RANGE=44000-44099 -e HCCL_NPU_SOCKET_PORT_RANGE=44100-44199
    -e VLLM_PORT=39560 -e MASTER_PORT=39559 -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_USE_V2_MODEL_RUNNER=0
    -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 -e HCCL_BUFFSIZE=200 -e HCCL_SOCKET_FAMILY=AF_INET
    -e OMP_NUM_THREADS=4 -e MAX_JOBS=8 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
    -v "$PWD/width-probe:/probe:ro" -v "$src:/blockspec-src:ro" -v "$RUN_DIR:/results"
    -v "$MODEL_ROOT:$MODEL_ROOT:ro" -v "$head:$head:ro" -v "$deep:/deep.json:ro" -v "$speed:/speed.json:ro")
for card in 4 5 6 7; do opts+=(--device "/dev/davinci$card"); done
for dev in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do opts+=(--device "$dev"); done
for mount in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info /etc/hccn.conf /etc/vnpu.cfg; do
    [[ ! -e "$mount" ]] || opts+=(-v "$mount:$mount:ro")
done
while IFS= read -r mount; do [[ -z "$mount" ]] || opts+=(-v "$mount:$mount:ro"); done < <(python3 - "$MODEL_ROOT" "$head" <<'PY'
from pathlib import Path
import sys
print(*sorted({x.resolve().parent for name in sys.argv[1:] for x in Path(name).iterdir() if x.is_symlink()}),sep='\n')
PY
)
printf '%s\n' "$image" > "$RUN_DIR/image-id.txt"
exec docker run "${opts[@]}" --entrypoint /bin/bash "$image" -lc '
    set -euo pipefail
    export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/dcmi:${LD_LIBRARY_PATH:-}
    unset ASCEND_RT_VISIBLE_DEVICES
    export PYTHONPATH=/probe:/blockspec-src:${PYTHONPATH:-}
    cd /results
    mkdir -p home tmp cache vllm-cache
    export HOME=/results/home TMPDIR=/results/tmp XDG_CACHE_HOME=/results/cache VLLM_CACHE_ROOT=/results/vllm-cache
    exec python3 -u /probe/width_main.py --model "$1" --head "$2" --deep-fixture /deep.json --speed-fixture /speed.json --output /results --offsets "$3" --time-budget "$4"
' _ "$MODEL_ROOT" "$head" "$PROBE_OFFSETS" "$PROBE_TIME_BUDGET"
