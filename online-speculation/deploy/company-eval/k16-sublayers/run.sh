#!/usr/bin/env bash
set -euo pipefail
umask 077

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 2 || ${1:-} == --help ]]; then
  echo 'Usage: NPU_DEVICES=4,5 MODEL_ROOT=/model/path bash run.sh COMPANY_EVAL_DIR K16_RUN_DIR [measure.py options]'
  echo 'Optional: HEAD_ROOT, MODEL_ASSETS, WORK_ROOT, RUN_DIR, EVAL_IMAGE, NPU_MODE, ARMS'
  exit "$(( $# < 2 && $# != 1 ))"
fi
company="$(cd -- "$1" && pwd)"
ref="$(cd -- "$2" && pwd)"
shift 2
: "${MODEL_ROOT:?Set MODEL_ROOT to the BF16 base model used in the saved K16 run}"
: "${NPU_DEVICES:?Set NPU_DEVICES to the two assigned physical card IDs}"
[[ "$NPU_DEVICES" =~ ^[0-7],[0-7]$ && "${NPU_DEVICES%,*}" != "${NPU_DEVICES#*,}" ]] || {
  echo 'Expected two distinct physical cards from 0..7' >&2
  exit 2
}
[[ -s "$ref/report.json" && -s "$ref/workload.json" && -s "$company/benchmark.py" ]] || {
  echo 'Need the original company evaluation scripts plus report.json and workload.json' >&2
  exit 2
}
state="${WORK_ROOT:-${STORAGE_ROOT:-/workspace/models/wangzili}/orthrus-eval-work}"
assets="$(python3 "$company/resolve_ubtree_reference.py" "$ref/report.json" "$state/heads" "${HEAD_ROOT:-}")"
head="${assets%%$'\n'*}"
image="${EVAL_IMAGE:-${assets#*$'\n'}}"
[[ -n "$image" ]] || { echo 'Set EVAL_IMAGE to the image used for the K16 report' >&2; exit 2; }
image_id="$(docker image inspect --format '{{.Id}}' "$image")"
model="$(cd -- "$MODEL_ROOT" && pwd)"
head="$(cd -- "$head" && pwd)"
model_mounts=(-v "$model:/model:ro")
if [[ -n "${MODEL_ASSETS:-}" ]]; then
  assets_root="$(cd -- "$MODEL_ASSETS" && pwd)"
  model_mounts+=(-v "$assets_root:$assets_root:ro")
fi
out="${RUN_DIR:-$state/results/k16-sublayers-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
out="$(cd -- "$out" && pwd)"
mkdir -p "$out/source" "$state/jit"
state="$(cd -- "$state" && pwd)"
printf 'Results: %s\n' "$out"

# Use the exact serving source from the existing image. Patches live only in RUN_DIR.
kernels=/opt/orthrus/qwen/serving/orthrus/kernels
for name in draft.py row_reduce.py; do
  docker run --rm --pull=never --network=none --entrypoint /bin/cat "$image_id" \
    "$kernels/$name" > "$out/source/$name"
done
read -r -a arms <<< "${ARMS:-base ffn-middle4 gdn-middle3 full-middle1 layer-middle4}"
[[ "${arms[0]:-}" == base ]] || { echo 'ARMS must begin with base' >&2; exit 2; }
for arm in "${arms[@]}"; do
  python3 "$here/overlay.py" "$out/source" "$out/$arm" "$arm"
done

first="${NPU_DEVICES%,*}"
second="${NPU_DEVICES#*,}"
devices=()
case "${NPU_MODE:-ascend}" in
  ascend) devices=(--runtime=ascend -e "ASCEND_VISIBLE_DEVICES=$NPU_DEVICES");;
  manual)
    devices=(--device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc
             --device "/dev/davinci$first:/dev/davinci0" --device "/dev/davinci$second:/dev/davinci1")
    for path in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info; do
      if [[ -e "$path" ]]; then devices+=(-v "$path:$path:ro"); fi
    done;;
  *) echo 'Expected NPU_MODE=ascend or manual' >&2; exit 2;;
esac

printf 'arm,status\n' > "$out/status.csv"
failed=0
for arm in "${arms[@]}"; do
  inventory="$(npu-smi info)"
  for card in "$first" "$second"; do
    grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<< "$inventory" || {
      echo "NPU $card is not confirmed idle" >&2
      exit 1
    }
  done
  folder="$out/$arm"
  mkdir "$folder/ascend-log"
  echo "Starting $arm"
  if docker run --rm --pull=never --network=host --shm-size=32g "${devices[@]}" \
      -e "EXPERIMENT_IMAGE=$image_id" -e "EXPERIMENT_DEVICES=$NPU_DEVICES" -e "EXPERIMENT_HOST=$(hostname)" \
      -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e PYPTO_CACHE=1 -e PYPTO_CACHE_DIR=/jit \
      -e ASCEND_PROCESS_LOG_PATH=/output/ascend-log -e PYPTO_RUNTIME_LOG=warn -e OMP_NUM_THREADS=4 \
      -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_OFFLINE=1 \
      "${model_mounts[@]}" -v "$head:/head:ro" -v "$ref:/reference:ro" \
      -v "$folder:/output" -v "$folder/overlay.json:/overlay/overlay.json:ro" \
      -v "$here:/experiment:ro" -v "$company:/company:ro" -v "$state/jit:/jit" \
      -v "$folder/draft.py:$kernels/draft.py:ro" -v "$folder/row_reduce.py:$kernels/row_reduce.py:ro" \
      -w /output --entrypoint /bin/bash "$image_id" -c '
        set -e
        source /opt/runtime-env.sh
        export PYTHONPATH="/company:/opt/orthrus/qwen:/opt/orthrus/learner/src${PYTHONPATH:+:$PYTHONPATH}"
        exec python -u /experiment/measure.py "$@"
      ' benchmark --arm "$arm" "$@" > "$folder/run.log" 2>&1; then
    printf '%s,passed\n' "$arm" >> "$out/status.csv"
    tail -n 3 "$folder/run.log"
  else
    printf '%s,failed\n' "$arm" >> "$out/status.csv"
    tail -n 30 "$folder/run.log"
    [[ "$arm" != base ]] || exit 1
    failed=1
  fi
done
python3 "$here/summary.py" "$out"
exit "$failed"
