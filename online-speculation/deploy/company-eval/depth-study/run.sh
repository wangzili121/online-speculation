#!/usr/bin/env bash
set -euo pipefail
umask 077

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
company="$(dirname "$here")"
storage="${STORAGE_ROOT:-/workspace/models/wangzili}"
state="${WORK_ROOT:-$storage/orthrus-eval-work}"
model="${MODEL_ROOT:-$storage/Qwen3.8-27B}"
checkpoint="${HEAD_PT:-$storage/best_tpf_draft}"
runtime="${RUNTIME_IMAGE:-orthrus-qwen38-runtime:cann911-9875278}"
dataset="${GSM8K_JSONL:-${DATA_ROOT:-$state/data}/deepspec-gsm8k.jsonl}"
dataset_hash=63330a20a17f416fdfca978ebcd5124f8da5546affb3a079b65a6e8daf42b41f
native_rev=3e5d21ce475a24d41d6ba933e0376cc6f5cee38a
orth_rev=004e377c2b9b7065a95a15e9f6ceb8f4cfb96406

case "${1:-}" in
  smoke) requests=2; output_cap=64;;
  gsm8k) requests=32; output_cap=4096;;
  -h|--help|'')
    echo 'Usage: NPU_DEVICES=4,5 bash run.sh smoke|gsm8k'
    echo 'Optional: RUN_DIR, MODEL_ROOT, HEAD_PT, HEAD_ROOT, GSM8K_JSONL, WORK_ROOT, RUNTIME_IMAGE, NPU_MODE'
    exit 0;;
  *) echo 'Expected smoke or gsm8k' >&2; exit 2;;
esac
stage="$1"
: "${NPU_DEVICES:?Set NPU_DEVICES to two assigned physical card IDs}"
[[ "$NPU_DEVICES" =~ ^[0-7],[0-7]$ ]] || { echo 'Expected a pair of card IDs in 0..7' >&2; exit 2; }
IFS=, read -r first second <<<"$NPU_DEVICES"
[[ "$first" != "$second" ]] || { echo 'Expected distinct card IDs' >&2; exit 2; }
runtime_id="$(docker image inspect --format '{{.Id}}' "$runtime")" || {
  echo 'Build the pinned runtime with bash ../runtime.sh, then retry.' >&2; exit 2;
}
model="$(cd "$model" && pwd)"
for name in config.json model.safetensors.index.json tokenizer.json; do
  [[ -s "$model/$name" ]] || { printf 'Missing model file %s\n' "$model/$name" >&2; exit 2; }
done
mkdir -p "$state/jit"
if [[ ! -f "$dataset" ]]; then
  mkdir -p "$(dirname "$dataset")"
  download="$(mktemp "${dataset}.XXXXXXXX")"
  url=https://raw.githubusercontent.com/deepseek-ai/DeepSpec/005e03b81cec38b7da6399833d609ee89a2587f2/eval_datasets/gsm8k.jsonl
  curl -fsSL --retry 2 --connect-timeout 15 --max-time 120 "$url" -o "$download"
  printf '%s  %s\n' "$dataset_hash" "$download" | sha256sum -c -
  mv "$download" "$dataset"
fi
dataset="$(cd "$(dirname "$dataset")" && pwd)/$(basename "$dataset")"
printf '%s  %s\n' "$dataset_hash" "$dataset" | sha256sum -c -
(cd "$here/sources" && sha256sum -c SHA256SUMS)
out="${RUN_DIR:-$state/results/depth-$stage-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
out="$(cd "$out" && pwd)"
printf 'Results: %s\n' "$out"
python3 "$here/model_view.py" "$model" "$company/modelscope-shards.json" "$out/model"
model_mount=(-v "$model:/model-assets:ro" -v "$out/model:/model:ro")
mkdir -p "$out"/source/{native,orth64,orth48,orth32} "$out"/ascend-log
tar -xzf "$here/sources/native.tar.gz" -C "$out/source/native"
for depth in 64 48 32; do
  tar -xzf "$here/sources/orth.tar.gz" -C "$out/source/orth$depth"
  if ((depth < 64)); then python3 "$here/skip_layers.py" "$out/source/orth$depth" "$depth"; fi
done

check_head() {
  if [[ -z "${HEAD_ROOT:-}" ]]; then
    checkpoint="$(cd "$checkpoint" && pwd)"
    local digest
    digest="$(cd "$checkpoint" && sha256sum -- *.pt | sha256sum | cut -d ' ' -f1)"
    HEAD_ROOT="$state/heads/$digest/embedded"
    mkdir -p "$(dirname "$HEAD_ROOT")"
    if [[ ! -s "$HEAD_ROOT/conversion.json" ]]; then
      docker run --rm --pull=never --network=none --user "$(id -u):$(id -g)" \
        -e HOME=/tmp -e OMP_NUM_THREADS=4 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -v "$out/source/orth64:/weights-code:ro" -v "$company:/company:ro" \
        -v "$checkpoint:/checkpoint:ro" "${model_mount[@]}" -v "$(dirname "$HEAD_ROOT"):/converted" \
        --entrypoint /bin/bash "$runtime_id" -c '
          set -e
          source /opt/runtime-env.sh
          export PYTHONPATH="/weights-code:$PYTHONPATH"
          exec python /company/convert_head.py /checkpoint --model /model --output /converted/embedded
        ' 2>&1 | tee "$out/convert.log"
    fi
  fi
  HEAD_ROOT="$(cd "$HEAD_ROOT" && pwd)"
  [[ -s "$HEAD_ROOT/conversion.json" && -s "$HEAD_ROOT/manifest.json" ]]
  printf 'Head: %s\n' "$HEAD_ROOT"
}

ensure_cards_idle() {
  local inventory card
  inventory="$(npu-smi info)"
  for card in "$first" "$second"; do
    if ! grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<<"$inventory"; then
      printf 'NPU %s is not confirmed idle\n' "$card" >&2
      return 1
    fi
  done
}

ensure_cards_idle
check_head
cp "$HEAD_ROOT/conversion.json" "$out/head-conversion.json"
cp "$HEAD_ROOT/manifest.json" "$out/head-manifest.json"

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

run() {
  local label="$1" folder="$2" revision="$3" method="$4" candidates="$5"
  shift 5
  ensure_cards_idle || return
  printf 'Starting %s\n' "$label"
  if ! docker run --rm --pull=never --network=host --shm-size=32g "${devices[@]}" \
    -e "BENCH_PHYSICAL_DEVICES=$NPU_DEVICES" -e "BENCH_HOST=$(hostname)" -e "BENCH_IMAGE=$runtime_id" \
    -e "BENCH_SERVING_REVISION=$revision" -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e TASK_DEVICE=0,1 \
    -e MODEL_ROOT=/model -e PREFIX_CACHE=0 -e ASYNC_SCHEDULING=0 -e MAX_NUM_SEQS=1 \
    -e MAX_MODEL_LEN=8192 -e MAX_NUM_BATCHED_TOKENS=128 -e LONG_PREFILL_TOKEN_THRESHOLD=128 \
    -e "SPECULATIVE_METHOD=$method" -e "NUM_SPECULATIVE_TOKENS=$candidates" \
    -e ORTHRUS_HEAD=/head -e ORTHRUS_BLOCK_SIZE=8 -e ORTHRUS_VERIFY_ROWS=8 -e ORTHRUS_ONLINE_LAYERS=0 \
    -e PYPTO_CACHE=1 -e PYPTO_CACHE_DIR=/jit -e PYPTO_RUNTIME_LOG=warn -e PYPTO_CODEGEN_MAX_WORKERS=4 \
    -e ASCEND_PROCESS_LOG_PATH=/output/ascend-log -e ASCEND_GLOBAL_LOG_LEVEL=3 -e OMP_NUM_THREADS=4 \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_OFFLINE=1 \
    "${model_mount[@]}" -v "$HEAD_ROOT:/head:ro" -v "$here:/experiment:ro" \
    -v "$out/source/$folder:/serving-src:ro" -v "$out:/output" -v "$dataset:/output/gsm8k.jsonl:ro" \
    -v "$state/jit:/jit" -w /output --entrypoint /bin/bash "$runtime_id" -c '
      set -e
      source /opt/runtime-env.sh
      export PYTHONPATH="/serving-src:$PYTHONPATH"
      python -c '"'"'from pathlib import Path; from pypto.runtime.runtime_pin import check_runtime_pin; p = check_runtime_pin(); assert p.matches and not p.off_pin, p; assert Path("/serving-src/pypto.pin").read_text().strip() == "98752784548b777b2377a9084411c3716eb341d6"'"'"'
      exec python -u /experiment/formal_depth.py "$@"
    ' benchmark --requests "$requests" --max-new-tokens "$output_cap" --output "$label.json" "$@" \
    >"$out/$label.log" 2>&1; then
      tail -c 65536 "$out/$label.log" | tail -n 30
      return 1
  fi
  tail -n 2 "$out/$label.log"
}

printf 'case,status\n' > "$out/status.csv"
if ! run mtp3 native "$native_rev" qwen3_5_mtp 3; then
  printf 'mtp3,failed\n' >> "$out/status.csv"
  exit 1
fi
printf 'mtp3,passed\n' >> "$out/status.csv"
passed=()
failed=0
for depth in 64 48 32; do
  if run "orth$depth" "orth$depth" "$orth_rev" orthrus 7 --depth "$depth"; then
    printf 'orth%s,passed\n' "$depth" >> "$out/status.csv"
    passed+=("$out/orth$depth.json")
  else
    printf 'orth%s,failed\n' "$depth" >> "$out/status.csv"
    failed=1
  fi
done
if ((${#passed[@]})); then
  python3 "$here/compare.py" "$out/mtp3.json" "${passed[@]}"
fi
exit "$failed"
