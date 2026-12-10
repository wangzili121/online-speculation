#!/usr/bin/env bash
set -euo pipefail
umask 077

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
storage="${STORAGE_ROOT:-/workspace/models/wangzili}"
state="${WORK_ROOT:-$storage/orthrus-eval-work}"
mkdir -p "$state"
state="$(cd -- "$state" && pwd)"
data="${DATA_ROOT:-$state/data}"
export PYPTO_BASE_IMAGE="${RUNTIME_IMAGE:-orthrus-qwen38-runtime:cann911-9875278}"
export MODEL_ROOT="${MODEL_ROOT:-$storage/Qwen3.8-27B}"
export HEAD_PT="${HEAD_PT:-$storage/best_tpf_draft}"
model_revision=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
profile="${ORTHRUS_EVAL_PROFILE:-baseline}"
case "${1:-}" in
  inference|dspark|dspark-matrix|dspark-compact|replay-native) profile=fixed;;
  dspark-serving) profile=serving;;
  dspark-k32) profile=k32;;
  dspark-widths) profile=widths;;
  dspark-4k|k16-one-pass|deepspec-online|arena-writing|ubtree-probe|ubtree-replay|ubtree-live|ubtree-parallel|ubtree-suite|ddtree32|ubtree-train) profile=widths-4k;;
esac
native_pin=
gdn_prefill_patch=
case "$profile" in
  baseline)
    qwen_pin=de3a3358c6781cfeb79b748cfa03cae7188c673c
    learner_pin=51774d35e4b408c50bc54acaf1bc5b1a9983a3d8
    default_image=orthrus-qwen38-company:de3a335-mtp
    verifier_rows=4;;
  forward)
    qwen_pin=0ae5958b66059a6e687f96e810cdac5e437c8d00
    learner_pin=d06690bf7fde3d9ac6cae8293fd80ea9e977fa8b
    default_image=orthrus-qwen38-company:0ae5958-forward
    verifier_rows=8;;
  fixed|serving|k32|widths|widths-4k)
    qwen_pin=e1a0f70776b90a8db2eb79a00a214b4ecfa92834
    native_pin=3e5d21ce475a24d41d6ba933e0376cc6f5cee38a
    learner_pin=d06690bf7fde3d9ac6cae8293fd80ea9e977fa8b
    gdn_prefill_patch="$(git hash-object "$here/gdn-prefill-tail.patch")"
    if [[ "$profile" == serving ]]; then
      qwen_pin=f28b1de3a9f159dfc91a389e90aa1f3fc9078a32
    elif [[ "$profile" == k32 ]]; then
      qwen_pin=45c05b48bd76feb1bde70a8b0b90a0cc045700d8
      learner_pin=
    elif [[ "$profile" == widths ]]; then
      qwen_pin=348ee8f93cc4a3058deabbc3dbb275e10a943be8
      learner_pin=
    elif [[ "$profile" == widths-4k ]]; then
      qwen_pin=cf702309e9826679bf89e4c6a8bb3354e10c9182
      learner_pin=
    fi
    default_image="orthrus-qwen38-company:${qwen_pin:0:7}-${native_pin:0:7}-gdn-tail-fixed"
    if [[ "$profile" == widths* ]]; then default_image="${default_image%-fixed}-dspark-$profile"; fi
    verifier_rows=8;;
  *) echo 'Unknown ORTHRUS_EVAL_PROFILE' >&2; exit 2;;
esac
image="${EVAL_IMAGE:-$default_image}"
case "${1:-}" in
  dspark|dspark-matrix|replay-native) image="${default_image%-fixed}-dspark-official";;
  dspark-compact) image="${default_image%-fixed}-dspark-compact";;
  dspark-serving) image="${EVAL_IMAGE:-${default_image%-fixed}-dspark-serving-4k}";;
  dspark-k32) image="${EVAL_IMAGE:-${default_image%-fixed}-dspark-k32-inference}";;
esac

usage() {
  cat <<'EOF'
Usage: run.sh {dspark|dspark-matrix|dspark-compact|dspark-serving|dspark-k32|dspark-widths|dspark-4k|k16-one-pass|ubtree-probe|ubtree-replay|ubtree-live|ubtree-parallel|ubtree-suite|ddtree32|ubtree-train|replay-native|inference|gsm8k|overnight|overnight-optimized|all|prepare|sources|smoke|full|build|download|model|inspect-head|check-head|convert|run} [benchmark options]
dspark       Compare AR, MTP3 and fixed Orthrus K8/7 on DeepSpec at a selected concurrency (default 1)
dspark-matrix   Run a fixed DeepSpec subset at concurrency 1, 2 and 4, with two repeats
dspark-compact  Run GSM8K, HumanEval and MT-Bench at concurrency 1 and 2, with two repeats
dspark-serving  Run the same subset once per concurrency with a 2048-token output cap and streaming refill
dspark-k32     Compare AR, MTP3 and fixed Orthrus K32/31 on the three DeepSpec subsets at concurrency 1
dspark-widths  Run AR, MTP3 and K8/7, K16/15, K32/31 once on the same three datasets at concurrency 1
               Pass --widths 8,16 as the first option to run K8 and K16 only
               Set RESUME_K8_FROM to the completed k8 directory to reuse its results in a fresh RUN_DIR
               With --widths 8,16,32, also set RESUME_K16_FROM to run only K32
dspark-4k      Run greedy AR, MTP3 and K8/K16 on nine DeepSpec tasks at context 4096, output cap 2048
k16-one-pass K16_DIR   Rerun fixed K16 on all saved requests with one verifier call per draft round
deepspec-online K16_DIR   Compare last-1 and frozen heads (select DeepSpec tasks with ONLINE_DATASETS)
arena-writing-data      Download and verify official Arena category/language labels
arena-writing K16_DIR  Compare focused and mixed updates on the same English writing holdout
ubtree-probe K16_DIR   Measure candidate ranks at first rejection using a completed nine-dataset 4K run
ubtree-replay K16_DIR  Compare fixed-budget small-tree policies on MBPP and HumanEval using saved AR
ubtree-live K16_DIR    Measure live K16 branch reuse on MBPP and HumanEval
ubtree-parallel K16_DIR  Compare ordinary K16 with two lanes in one target call
ubtree-suite K16_DIR     Measure linear and two-lane serving and replay DDTree coverage
ddtree32 K16_DIR          Measure one-pass DDTree32 against one-pass linear K16 (add --ddtree-compare-16 for DDTree16)
ubtree-train TRACE OUT  Fit an Orthrus selector on sampled target distributions
replay-native FAILED_DIR [--stage warmup|stream] [--from-start]   Replay a failed native greedy request
inference    Compare AR, MTP3 and fixed-head Orthrus on TP2 with no learner
gsm8k        Prepare and compare native AR, MTP3 and three Orthrus modes at concurrency 1
overnight    Compare AR, MTP3 and Orthrus K8/7 on the same TP2 pair
overnight-optimized   Check the forward candidate on a short K8 run, then run the full K8 evaluation
all          Prepare from public sources, run smoke, then all datasets
prepare      Pull the public CANN image, build pinned PyPTO and evaluation images, download data and BF16 model
sources      Fetch and verify the pinned GitHub sources used in the image
smoke        Run a paired GSM8K sanity check on two assigned NPUs
full         Run paired arms for each DATASETS entry and create summary.md and results.csv
inspect-head Inspect tensor names/shapes inside HEAD_PT using the built container
check-head   Check all Goal Plus ranks and pinned training-base hashes without loading the base model
convert      Convert HEAD_PT (.pt or a complete Goal Plus rank directory) into native TP2
Run: NPU_DEVICES=4,5, HEAD_PT or HEAD_ROOT can override the default draft
Storage: STORAGE_ROOT (default: /workspace/models/wangzili), MODEL_ROOT, HEAD_PT, WORK_ROOT, RUN_DIR, DATA_ROOT
Optional: BASELINE_REPORT, HEAD_META, DATASETS='bird cfbench gsm8k spoc', SAVE_IMAGE, EVAL_IMAGE_TAR
Reuse: SKIP_RUNTIME_BUILD=1 for an existing runtime image, SKIP_MODEL_DOWNLOAD=1 for a complete base directory
Model download: MODEL_SOURCE=modelscope|huggingface (default: modelscope), MODEL_DOWNLOAD_WORKERS=4
Source overrides: QWEN_URL, QWEN_UPSTREAM_URL, LEARNER_URL
EOF
}

download() {
  local -a domains
  read -r -a domains <<< "${DATASETS:-bird cfbench gsm8k spoc}"
  if [[ "${DATASETS:-}" == dspark ]]; then
    python3 "$here/prepare_data.py" "$data" dspark
  else
    python3 "$here/prepare_data.py" "$data" "${domains[@]}" gsm8k
  fi
}

source_git() {
  local label="$1" path="$2" attempt
  shift 2
  for attempt in 1 2 3; do
    if git -C "$path" -c http.version=HTTP/1.1 "$@"; then return 0; fi
    printf '%s failed (attempt %s/3)\n' "$label" "$attempt" >&2
    if (( attempt < 3 )); then sleep "$attempt"; fi
  done
  return 1
}

fetch() {
  local path="$1" url="$2" sha="$3"
  if [[ ! -d "$path/.git" ]]; then
    git init -q "$path" || return
  fi
  if ! git -C "$path" cat-file -e "$sha^{commit}" 2>/dev/null; then
    source_git "Fetch $sha" "$path" fetch --depth 1 "$url" "$sha" || return
  fi
}

archive_into() (
  local repo="$1" revision="$2" target="$3" archive
  shift 3
  printf 'Packaging Git source %s -> %s\n' "$revision" "$target"
  archive="$(mktemp "$state/source-archive.XXXXXXXX")" || return
  trap 'rm -f -- "$archive"' EXIT
  source_git "Archive $revision" "$repo" archive --format=tar -o "$archive" "$revision" "$@" || return
  tar xf "$archive" -C "$target"
)

copy_git_tree() (
  local repo="$1" tree="$2" target="$3" scratch
  printf 'Preparing Git source %s -> %s\n' "$tree" "$target"
  mkdir -p "$target" || return
  scratch="$(mktemp -d "$state/source-index.XXXXXXXX")" || return
  trap 'rm -rf -- "$scratch"' EXIT
  export GIT_INDEX_FILE="$scratch/index"
  git -C "$repo" read-tree "$tree" || return
  source_git "Checkout $tree" "$repo" checkout-index --all --prefix="$target/"
)

sources() {
  local qwen_checkout="$state/qwen.git"
  local qwen=pypto-serving-qwen3.8-27B
  local qwen_url="${QWEN_URL:-https://github.com/wangzili121/Qwen3.8-27B.git}"
  local learner_checkout qwen_runtime native_runtime
  fetch "$qwen_checkout" "$qwen_url" "$qwen_pin" || return
  if [[ -n "$native_pin" ]]; then
    fetch "$qwen_checkout" "${QWEN_UPSTREAM_URL:-$qwen_url}" "$native_pin" || return
    qwen_runtime="$(source_git 'Read Orthrus PyPTO pin' "$qwen_checkout" show "$qwen_pin:$qwen/pypto.pin")" || return
    native_runtime="$(source_git 'Read native PyPTO pin' "$qwen_checkout" show "$native_pin:$qwen/pypto.pin")" || return
    [[ "$qwen_runtime" == "$native_runtime" ]] || {
      echo 'Orthrus and upstream require different PyPTO revisions' >&2; return 2;
    }
    printf 'Native AR/MTP3: %s\n' "$native_pin"
  fi
  if [[ -n "$learner_pin" ]]; then
    learner_checkout="$(git -C "$here" rev-parse --show-toplevel)"
    if ! git -C "$learner_checkout" cat-file -e "$learner_pin:online-speculation/src" 2>/dev/null; then
      learner_checkout="$state/learner.git"
      fetch "$learner_checkout" "${LEARNER_URL:-https://github.com/wangzili121/online-speculation.git}" "$learner_pin" || return
    fi
  fi
  printf 'Serving: %s\nLearner: %s\n' "$qwen_pin" "${learner_pin:-disabled}"
  if [[ -n "${1:-}" ]]; then
    local ctx="$1"
    mkdir -p "$ctx/learner"
    copy_git_tree "$qwen_checkout" "$qwen_pin:$qwen" "$ctx/qwen" || return
    mkdir "$ctx/native"
    if [[ -n "$native_pin" ]]; then
      copy_git_tree "$qwen_checkout" "$native_pin:$qwen" "$ctx/native/qwen" || return
      # The serving release already contains the same short-tail recurrence.
      if [[ "$profile" == fixed ]]; then
        git -C "$ctx/qwen" apply --no-index "$here/gdn-prefill-tail.patch" || return
      fi
      git -C "$ctx/native/qwen" apply --no-index "$here/gdn-prefill-tail.patch" || return
    fi
    if [[ -n "$learner_pin" ]]; then
      archive_into "$learner_checkout" "$learner_pin:online-speculation" "$ctx/learner" \
        src scripts/reshard_qwen38_pypto_head.py || return
      mv "$ctx/learner/scripts/reshard_qwen38_pypto_head.py" "$ctx/learner/"
    fi
  fi
}

build() {
  if [[ -n "${BASE_IMAGE_TAR:-}" ]]; then docker load -i "$BASE_IMAGE_TAR"; fi
  local ctx
  ctx="$(mktemp -d "$state/docker-context.XXXXXXXX")"
  cp "$here"/{Dockerfile,benchmark.py,prepare_data.py,convert_head.py,device_probe.py,container-start.sh,modelscope-shards.json} "$ctx/"
  sources "$ctx" || return
  docker build --network="${DOCKER_BUILD_NETWORK:-host}" \
    --build-arg "PYPTO_BASE_IMAGE=$PYPTO_BASE_IMAGE" --build-arg "QWEN_PIN=$qwen_pin" \
    --build-arg "NATIVE_PIN=$native_pin" --build-arg "LEARNER_PIN=$learner_pin" \
    --build-arg "GDN_PREFILL_PATCH=$gdn_prefill_patch" \
    --build-arg "VERIFIER_ROWS=$verifier_rows" -t "$image" "$ctx"
  if [[ -n "${SAVE_IMAGE:-}" ]]; then docker save -o "$SAVE_IMAGE" "$image"; fi
}

model() {
  local source="${MODEL_SOURCE:-modelscope}"
  local -a filters=(--include '*.json' --include '*.jinja' --include 'merges.txt')
  case "$source" in
    huggingface) filters+=(--include '*.safetensors');;
    modelscope) ;;
    *) echo 'MODEL_SOURCE must be huggingface or modelscope' >&2; return 2;;
  esac
  mkdir -p "$MODEL_ROOT"
  docker run --rm --pull=never --network=host \
    -e HF_ENDPOINT -e HF_TOKEN -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY -e ALL_PROXY \
    -e https_proxy -e http_proxy -e no_proxy -e all_proxy \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$(cd "$MODEL_ROOT" && pwd):/model" --entrypoint /opt/orthrus-runtime/bin/hf "$image" \
    download Qwen/Qwen3.8-27B --revision "$model_revision" --local-dir /model \
    "${filters[@]}"
  if [[ "$source" == modelscope ]]; then
    python3 "$here/download_model_shards.py" "$MODEL_ROOT" "$model_revision" \
      --workers "${MODEL_DOWNLOAD_WORKERS:-4}"
  fi
}

prepare() {
  if [[ "${SKIP_RUNTIME_BUILD:-0}" == 1 ]]; then
    docker image inspect "$PYPTO_BASE_IMAGE" >/dev/null
  else
    WORK_ROOT="$state" bash "$here/runtime.sh"
  fi
  if [[ "${SKIP_EVAL_BUILD:-0}" == 1 ]]; then
    load_eval_image
    docker image inspect "$image" >/dev/null
  else
    build
  fi
  download
  if [[ "${SKIP_MODEL_DOWNLOAD:-0}" != 1 ]]; then model; fi
}

file_path() {
  [[ -f "$1" ]] || { printf 'File not found: %s\n' "$1" >&2; return 1; }
  printf '%s/%s\n' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"
}

load_eval_image() {
  if [[ -n "${EVAL_IMAGE_TAR:-}" ]] && ! docker image inspect "$image" >/dev/null 2>&1; then
    docker load -i "$EVAL_IMAGE_TAR"
  fi
}

convert() {
  load_eval_image
  : "${HEAD_PT:?Set HEAD_PT to the offline checkpoint path}"
  local checkpoint checkpoint_sha
  local -a converter=(-v "$here/convert_head.py:/opt/orthrus/convert_head.py:ro"
                     -v "$here/modelscope-shards.json:/opt/orthrus/modelscope-shards.json:ro")
  if [[ -d "$HEAD_PT" ]]; then
    checkpoint="$(cd "$HEAD_PT" && pwd)"
  else
    checkpoint="$(file_path "$HEAD_PT")"
  fi
  if [[ "${1:-}" == --inspect || "${1:-}" == --check ]]; then
    if [[ "$1" == --inspect && ! -f "$checkpoint" ]]; then
      echo 'Inspect a single rank .pt file' >&2
      return 2
    fi
    local -a model_check=()
    if [[ "$1" == --check && -f "$MODEL_ROOT/config.json" ]]; then
      converter+=(-v "$(cd "$MODEL_ROOT" && pwd):/model:ro")
      model_check=(--model /model)
    fi
    docker run --rm --network=none --pull=never --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -v "$checkpoint:/checkpoint.pt:ro" "${converter[@]}" \
      "$image" convert /checkpoint.pt "$1" ${model_check[@]+"${model_check[@]}"}
    return
  fi
  local metadata meta_sha target
  local -a options extra
  options=()
  extra=()
  meta_sha=embedded
  if [[ -n "${HEAD_META:-}" || -f "${checkpoint%.pt}.meta.json" ]]; then
    metadata="$(file_path "${HEAD_META:-${checkpoint%.pt}.meta.json}")"
    meta_sha="$(sha256sum "$metadata" | cut -d ' ' -f1)"
    options=(-v "$metadata:/checkpoint.json:ro")
    extra=(--metadata /checkpoint.json)
  fi
  if [[ -d "$checkpoint" ]]; then
    checkpoint_sha="$(cd "$checkpoint" && sha256sum -- *.pt | sha256sum | cut -d ' ' -f1)"
  else
    checkpoint_sha="$(sha256sum "$checkpoint" | cut -d ' ' -f1)"
  fi
  target="$state/heads/$checkpoint_sha/$meta_sha"
  mkdir -p "$(dirname "$target")"
  if [[ ! -f "$target/manifest.json" ]]; then
    docker run --rm --network=none --pull=never --user "$(id -u):$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS=4 \
      -v "$checkpoint:/checkpoint.pt:ro" "${converter[@]}" ${options[@]+"${options[@]}"} \
      -v "$(cd "$MODEL_ROOT" && pwd):/model:ro" -v "$(dirname "$target"):/converted" \
      "$image" convert /checkpoint.pt ${extra[@]+"${extra[@]}"} --model /model --output "/converted/$meta_sha"
  fi
  export HEAD_ROOT="$target"
  printf 'Head: %s\n' "$HEAD_ROOT"
}

ensure_head() {
  if [[ -z "${HEAD_ROOT:-}" ]]; then convert; fi
}

run() {
  if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    python3 "$here/benchmark.py" --help
    return
  fi
  local replay=
  if [[ "${1:-}" == --replay-native ]]; then
    if [[ "$#" -lt 2 ]]; then
      echo "Usage: bash run.sh replay-native FAILED_DIR [--stage warmup|stream] [--from-start]" >&2
      return 2
    fi
    replay="$(cd "$2" && pwd)"
    shift 2
    [[ -f "$replay/report.json" && -f "$replay/workload.json" ]] || {
      echo "FAILED_DIR must contain report.json and workload.json" >&2; return 2;
    }
  else
    ensure_head
    : "${HEAD_ROOT:?Set HEAD_ROOT to the TP2 Orthrus head directory}"
  fi
  load_eval_image
  : "${MODEL_ROOT:?Set MODEL_ROOT to Qwen3.8-27B BF16}"
  : "${NPU_DEVICES:?Set NPU_DEVICES to two assigned physical card IDs, e.g. 4,5}"
  [[ "$NPU_DEVICES" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] || { echo "Expected two comma-separated card IDs" >&2; return 2; }
  local first second id out image_id
  IFS=',' read -r first second <<< "$NPU_DEVICES"
  [[ "$first" != "$second" && -d "$MODEL_ROOT" ]] || {
    echo 'Cards must be distinct and MODEL_ROOT must exist' >&2; return 2;
  }
  if [[ -z "$replay" && ( ! -d "$HEAD_ROOT" || ! -d "$data" ) ]]; then
    echo 'HEAD_ROOT and DATA_ROOT must exist' >&2; return 2
  fi
  image_id="$(docker image inspect --format '{{.Id}}' "$image")"
  out="${RUN_DIR:-$state/results/$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  mkdir -p "$out/ascend-log" "$state/jit"
  [[ ! -e "$out/report.json" && ! -e "$out/replay.json" && ! -e "$out/diagnostics.json" ]] || {
    echo "Use a new RUN_DIR" >&2; return 2;
  }
  local -a opt extra command
  opt=(--rm --pull=never "--network=${DOCKER_NETWORK:-host}" --shm-size=32g
       -e "ORTHRUS_EVAL_PHYSICAL_DEVICES=$NPU_DEVICES" -e "ORTHRUS_EVAL_IMAGE_ID=$image_id"
       -e "ORTHRUS_EVAL_HOST=$(hostname)"
       -e "OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}"
       -e "PYPTO_RUNTIME_LOG=${PYPTO_RUNTIME_LOG:-warn}"
       -e ASCEND_PROCESS_LOG_PATH=/output/ascend-log
       -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e PYPTO_CACHE=1 -e PYPTO_CACHE_DIR=/jit
       -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_OFFLINE=1
       -v "$(cd "$MODEL_ROOT" && pwd):/model:ro"
       -v "$(cd "$out" && pwd):/output" -v "$state/jit:/jit")
  extra=()
  if [[ -n "$replay" ]]; then
    opt+=(-v "$replay:/replay:ro"
          -v "$here/replay_native_failure.py:/opt/orthrus/replay_native_failure.py:ro"
          --entrypoint /bin/bash)
  else
    opt+=(-v "$(cd "$HEAD_ROOT" && pwd):/head:ro" -v "$(cd "$data" && pwd):/data:ro")
    if [[ -n "${benchmark_override:-}" ]]; then
      opt+=(-v "$benchmark_override:/opt/orthrus/benchmark.py:ro")
    fi
    if [[ -n "${learner_overlay:-}" ]]; then
      opt+=(-v "$learner_overlay:/opt/orthrus/learner:ro"
           -v "$here/prepare_data.py:/opt/orthrus/prepare_data.py:ro"
           -e "ORTHRUS_EVAL_LEARNER_PIN=$learner_pin")
    fi
    if [[ -n "${serving_overlay:-}" ]]; then
      opt+=(-v "$serving_overlay/serving/distributed.py:/opt/orthrus/qwen/serving/distributed.py:ro"
           -v "$serving_overlay/serving/orthrus/runner.py:/opt/orthrus/qwen/serving/orthrus/runner.py:ro"
           -e "ORTHRUS_EVAL_ONLINE_CONTEXT_PATCH=$online_context_patch")
    fi
    if [[ -n "${ubtree_probe_script:-}" ]]; then
      opt+=(-v "$ubtree_probe_script:/opt/orthrus/ubtree_probe.py:ro")
    fi
    if [[ -n "${ubtree_replay_script:-}" ]]; then
      opt+=(-v "$ubtree_replay_script:/opt/orthrus/ubtree_replay.py:ro")
    fi
    if [[ -n "${ubtree_live_script:-}" ]]; then
      opt+=(-v "$ubtree_live_script:/opt/orthrus/ubtree_live.py:ro")
    fi
    if [[ "${ubtree_parallel:-0}" == 1 ]]; then
      local module
      for module in ubtree_parallel ubtree_search ubtree_copy_state ubtree_selector ubtree_topk ubtree_verify ubtree_verify_kernel ubtree_vocab ubtree_attention; do
        opt+=(-v "$here/$module.py:/opt/orthrus/$module.py:ro")
      done
      if [[ -n "${UBTREE_SELECTOR:-}" ]]; then
        opt+=(-v "$(file_path "$UBTREE_SELECTOR"):/selector.pt:ro")
        extra+=(--ubtree-selector /selector.pt)
      fi
      if [[ -n "${UBTREE_TRAINING_PROMPTS:-}" ]]; then
        opt+=(-v "$(file_path "$UBTREE_TRAINING_PROMPTS"):/ubtree-prompts.jsonl:ro")
        extra+=(--ubtree-training-prompts /ubtree-prompts.jsonl)
      fi
    fi
    if [[ -n "${BASELINE_REPORT:-}" ]]; then
      local baseline_file baseline_workload
      baseline_file="$(file_path "$BASELINE_REPORT")"
      baseline_workload="$(file_path "$(dirname "$baseline_file")/workload.json")"
      opt+=(-v "$baseline_file:/baseline/report.json:ro" -v "$baseline_workload:/baseline/workload.json:ro")
      extra+=(--baseline-report /baseline/report.json)
    fi
    if [[ -n "${BUSINESS_JSONL:-}" ]]; then
      [[ -f "$BUSINESS_JSONL" ]] || return 2
      opt+=(-v "$(cd "$(dirname "$BUSINESS_JSONL")" && pwd)/$(basename "$BUSINESS_JSONL"):/business.jsonl:ro")
      extra+=(--business /business.jsonl)
    fi
    if [[ -n "${TRAIN_EXCLUDE_JSONL:-}" ]]; then
      [[ -f "$TRAIN_EXCLUDE_JSONL" ]] || return 2
      opt+=(-v "$(cd "$(dirname "$TRAIN_EXCLUDE_JSONL")" && pwd)/$(basename "$TRAIN_EXCLUDE_JSONL"):/exclude.jsonl:ro")
      extra+=(--exclude /exclude.jsonl)
    fi
  fi
  case "${NPU_MODE:-ascend}" in
    ascend) opt+=(--runtime=ascend -e "ASCEND_VISIBLE_DEVICES=$NPU_DEVICES");;
    manual)
      for id in davinci_manager devmm_svm hisi_hdc; do opt+=(--device "/dev/$id"); done
      opt+=(--device "/dev/davinci$first:/dev/davinci0" --device "/dev/davinci$second:/dev/davinci1")
      for id in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info; do
        if [[ -e "$id" ]]; then opt+=(-v "$id:$id:ro"); fi
      done;;
    *) echo 'NPU_MODE must be ascend or manual' >&2; return 2;;
  esac
  printf 'Results: %s\n' "$out"
  if [[ -n "$replay" ]]; then
    command=(docker run "${opt[@]}" "$image" -c '
      set -e
      source /opt/runtime-env.sh
      export PYTHONPATH="/opt/orthrus/native/qwen:/opt/orthrus/learner/src${PYTHONPATH:+:$PYTHONPATH}"
      exec python /opt/orthrus/replay_native_failure.py "$@"' replay-native "$@")
  else
    command=(docker run "${opt[@]}" "$image" --model /model --head /head --data /data --output /output
             ${extra[@]+"${extra[@]}"} "$@")
  fi
  if [[ "${EVAL_LOG_TO_CONSOLE:-1}" == 0 ]]; then
    local code=0
    "${command[@]}" > "$out/run.log" 2>&1 || code=$?
    if (( code != 0 )); then tail -c 65536 "$out/run.log" | tail -n 30; fi
    return "$code"
  fi
  "${command[@]}" 2>&1 | tee "$out/run.log"
}

full() {
  ensure_head
  local domain base
  local -a domains flags summary_flags
  read -r -a domains <<< "${DATASETS:-bird cfbench gsm8k spoc}"
  base="${RUN_DIR:-$state/results/full-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  flags=(--replay-seen)
  summary_flags=()
  local option
  for option in "$@"; do
    if [[ "$option" == --mtp ]]; then summary_flags=(--require-mtp); fi
  done
  if [[ "${SAVE_UPDATED_HEADS:-0}" == 1 ]]; then flags+=(--export-head); fi
  for domain in "${domains[@]}"; do
    if [[ -f "$base/$domain/report.json" ]]; then
      python3 - "$base/$domain/report.json" "$qwen_pin" "$learner_pin" <<'PY' || {
import json
import sys

with open(sys.argv[1]) as stream:
    report = json.load(stream)
raise SystemExit(not report["complete"] or report.get("source_pins") != dict(qwen=sys.argv[2], learner=sys.argv[3]))
PY
        echo "Prior run in $base/$domain is incomplete or uses different sources; choose a new RUN_DIR" >&2
        return 2
      }
    else
      RUN_DIR="$base/$domain" run "$@" --domain "$domain" "${flags[@]}"
    fi
  done
  python3 "$here/summary.py" ${summary_flags[@]+"${summary_flags[@]}"} "$base" "${domains[@]}"
  cat "$base/summary.md"
}

inference() {
  if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then run --help; return; fi
  : "${NPU_DEVICES:?Set NPU_DEVICES to the two assigned physical card IDs}"
  export DATASETS="${DATASETS:-gsm8k}"
  local base domain
  local -a domains
  read -r -a domains <<< "$DATASETS"
  base="${RUN_DIR:-$state/results/inference-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  prepare
  ensure_head
  for domain in "${domains[@]}"; do
    RUN_DIR="$base/$domain" run --width 8 --candidates 7 "$@" \
      --domain "$domain" --temperature 0 --layers 0 --mtp
  done
}

ensure_cards_idle() {
  local inventory card
  local -a cards
  inventory="$(npu-smi info)"
  IFS=, read -r -a cards <<< "$NPU_DEVICES"
  for card in "${cards[@]}"; do
    if ! grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)" <<< "$inventory"; then
      printf 'NPU %s is not confirmed idle\n' "$card" >&2
      return 1
    fi
  done
}

dspark_run() {
  local -a options=("$@" --domain dspark --width "$draft_width" --candidates "$draft_candidates"
                    --temperature 0 --layers 0 --holdout 0 --mtp)
  RUN_DIR="$RUN_DIR/preflight" run "${options[@]}" --preflight
  cat "$RUN_DIR/preflight/run.log"
  if [[ "$profile" == widths* ]]; then
    ensure_cards_idle
  fi
  run "${options[@]}" --device-probe
  python3 "$here/summary_dspark.py" "$RUN_DIR"
}

use_saved_k16_assets() {
  : "${1:?Supply the k16 directory of the completed nine-dataset 4K run}"
  : "${NPU_DEVICES:?Set NPU_DEVICES to the original assigned physical card pair}"
  local prior="$1" reference saved_image
  [[ -s "$prior/report.json" && -s "$prior/workload.json" ]] || {
    echo 'The saved K16 directory must contain report.json and workload.json' >&2
    return 2
  }
  reference="$(python3 "$here/resolve_ubtree_reference.py" "$prior/report.json" "$state/heads" "${HEAD_ROOT:-}")" || return
  export HEAD_ROOT="${reference%%$'\n'*}"
  if [[ "$reference" == *$'\n'* ]]; then
    saved_image="${reference#*$'\n'}"
    if [[ -z "${EVAL_IMAGE:-}" ]] && docker image inspect "$saved_image" >/dev/null 2>&1; then
      image="$saved_image"
    fi
  fi
  printf 'Head: %s\nEvaluation image: %s\n' "$HEAD_ROOT" "$image"
}

run_saved_k16() {
  local prior="${1:?Supply the completed nine-dataset 4K K16 directory}"
  local benchmark_override="$here/benchmark.py" ubtree_probe_script="$here/ubtree_probe.py"
  shift
  use_saved_k16_assets "$prior"
  export BASELINE_REPORT="$prior/report.json" EVAL_LOG_TO_CONSOLE=0
  export RUN_DIR="${RUN_DIR:-$state/results/ubtree-probe-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  ensure_cards_idle
  run --stream official --official-limit 64 --context 4096 --max-input-tokens 2048 \
    --prefill-chunk 0 --batch-token-budget 1024 --serving-stream --max-tokens 2048 \
    --deepspec-datasets gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench alpaca arena-hard-v2 \
    --domain dspark --width 16 --candidates 15 --temperature 0 --layers 0 --holdout 0 \
    --concurrency 1 --repeats 1 --mtp --device-probe "$@"
}

deepspec_online() {
  local prior="${1:?Supply the completed nine-dataset 4K K16 directory}"
  shift
  local -a domains
  read -r -a domains <<< "${ONLINE_DATASETS:-mt-bench alpaca arena-hard-v2}"
  PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" python3 - "${domains[@]}" <<'PY'
import sys
from prepare_data import DEEPSPEC_COUNTS

domains = sys.argv[1:]
if not domains or len(set(domains)) != len(domains) or any(name not in DEEPSPEC_COUNTS for name in domains):
    raise SystemExit("ONLINE_DATASETS must list distinct DeepSpec tasks: " + ", ".join(DEEPSPEC_COUNTS))
PY
  use_saved_k16_assets "$prior"
  docker image inspect "$image" >/dev/null
  local BASELINE_REPORT= EVAL_LOG_TO_CONSOLE=0 benchmark_override="$here/benchmark.py"
  local base="${RUN_DIR:-$state/results/deepspec-online-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  local learner_checkout domain source
  learner_checkout="$(git -C "$here" rev-parse --show-toplevel)"
  local learner_pin=26549946d80fee64b7155e902537d87c2dd48c10
  local learner_tree=a7615700ce112718d5a02f8ad6f9ab76f184f1c7
  [[ "$(git -C "$learner_checkout" rev-parse HEAD:online-speculation/src)" == "$learner_tree" ]] || {
    echo 'This checkout does not contain the pinned learner sources. Update the ubtree branch.' >&2
    return 2
  }
  mkdir -p "$base"
  local overlay learner_overlay serving_overlay online_context_patch
  overlay="$(mktemp -d "$base/.online.XXXXXXXX")"
  learner_overlay="$overlay/learner"
  serving_overlay="$overlay/qwen"
  copy_git_tree "$learner_checkout" "$learner_tree" "$learner_overlay/src"
  for source in serving/distributed.py serving/orthrus/runner.py; do
    mkdir -p "$serving_overlay/$(dirname "$source")"
    docker run --rm --pull=never --network=none --entrypoint /bin/cat "$image" \
      "/opt/orthrus/qwen/$source" > "$serving_overlay/$source"
  done
  git -C "$serving_overlay" apply --no-index "$here/online-4k-serving.patch"
  git -C "$learner_overlay" apply --no-index "$here/online-4k-learner.patch"
  online_context_patch="$(cat "$here/online-4k-serving.patch" "$here/online-4k-learner.patch" | git hash-object --stdin)"
  for domain in "${domains[@]}"; do
    ensure_cards_idle
    RUN_DIR="$base/$domain" run --stream official --official-limit 64 --deepspec-datasets "$domain" \
      --domain dspark --context 4096 --max-input-tokens 2048 --max-tokens 2048 \
      --prefill-chunk 0 --batch-token-budget 1024 --serving-stream --width 8 --candidates 7 \
      --concurrency 1 --repeats 1 --temperature 0 --mtp --holdout 16 --layers 1 \
      --stride 16 --publish-every 4 --lr 1e-5 --export-head --device-probe --deepspec-online "$@"
  done
  python3 "$here/summary.py" "$base" "${domains[@]}" --require-mtp
}

arena_writing() {
  local prior="${1:?Supply the completed nine-dataset 4K K16 directory}"
  shift
  local base="${RUN_DIR:-$state/results/arena-writing-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  local cohort
  for cohort in writing mixed; do
    ONLINE_DATASETS=arena-hard-v2 RUN_DIR="$base/$cohort" deepspec_online "$prior" \
      --arena-cohort "$cohort" --update-limit 128 "$@"
  done
  python3 "$here/summary.py" "$base" --arena-pair
}

ubtree_probe() {
  local prior="${1:?Supply the completed nine-dataset 4K K16 directory}"
  shift
  run_saved_k16 "$prior" --ubtree-probe-count 12 "$@"
}

ubtree_train() {
  : "${1:?Supply ubtree_teacher.pt}" "${2:?Supply the selector output path}"
  local trace="$1" out="$2"
  shift 2
  mkdir -p "$(dirname "$out")"
  out="$(cd "$(dirname "$out")" && pwd)/$(basename "$out")"
  docker run --rm --network=none --pull=never -e OMP_NUM_THREADS=4 \
    --user "$(id -u):$(id -g)" -e HOME=/tmp --entrypoint /bin/bash \
    -v "$(file_path "$trace"):/trace.pt:ro" -v "$here/ubtree_selector.py:/selector.py:ro" \
    -v "$(dirname "$out"):/save" "$image" -c '
      set -e
      source /opt/runtime-env.sh
      exec python /selector.py /trace.pt "$@"' ubtree-train "/save/$(basename "$out")" "$@"
}

dspark() {
  local mode="$1"
  shift
  if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then run --help; return; fi
  : "${NPU_DEVICES:?Set NPU_DEVICES to the two assigned physical card IDs}"
  local draft_width=8 draft_candidates=7
  if [[ "$mode" == dspark-k32 ]]; then
    draft_width=32
    draft_candidates="${K32_CANDIDATES:-31}"
    case "$draft_candidates" in
      7|15|31) ;;
      *) echo 'K32_CANDIDATES must be 7, 15 or 31' >&2; return 2;;
    esac
  fi
  export DATASETS=dspark BASELINE_REPORT= EVAL_LOG_TO_CONSOLE=0
  export RUN_DIR="${RUN_DIR:-$state/results/$mode-k$draft_width-c$draft_candidates-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  prepare
  ensure_head
  if [[ "$mode" != dspark ]]; then
    local concurrency limit=128 repeats=2 context=2048 max_tokens=256
    local -a levels=(1 2 4) datasets=() serving_options=()
    if [[ "$mode" == dspark-compact || "$mode" == dspark-serving || "$mode" == dspark-k32 ]]; then
      levels=(1 2)
      limit=64
      datasets=(--deepspec-datasets gsm8k humaneval mt-bench)
    fi
    if [[ "$mode" == dspark-serving || "$mode" == dspark-k32 ]]; then
      repeats=1
      context=4096
      max_tokens=2048
      serving_options=(--max-input-tokens 1792 --prefill-chunk 0 --batch-token-budget 1024 --serving-stream)
    fi
    if [[ "$mode" == dspark-k32 ]]; then
      levels=(1)
      context=2048
      max_tokens=256
    fi
    for concurrency in "${levels[@]}"; do
      RUN_DIR="$RUN_DIR/c$concurrency" dspark_run --stream official --official-limit "$limit" --context "$context" \
        --max-tokens "$max_tokens" --repeats "$repeats" ${datasets[@]+"${datasets[@]}"} \
        ${serving_options[@]+"${serving_options[@]}"} "$@" --concurrency "$concurrency"
    done
    python3 "$here/summary_dspark.py" "$RUN_DIR" --matrix "${levels[@]}"
  else
    dspark_run --stream 24 --context 1024 --max-tokens 192 "$@"
  fi
  cat "$RUN_DIR/summary.md"
}

dspark_widths() {
  if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then run --help; return; fi
  local -a widths=(8 16 32)
  local -a datasets=(gsm8k humaneval mt-bench)
  local context=2048 input_cap=1792 output_cap=256
  if [[ "$profile" == widths-4k ]]; then
    widths=(8 16)
    datasets=(gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench alpaca arena-hard-v2)
    context=4096 input_cap=2048 output_cap=2048
  fi
  if [[ "${1:-}" == --widths ]]; then
    case "${2:-}" in
      8,16) widths=(8 16);;
      8,16,32) widths=(8 16 32);;
      *) echo 'dspark-widths: --widths must be 8,16 or 8,16,32' >&2; return 2;;
    esac
    shift 2
  fi
  export DATASETS=dspark EVAL_LOG_TO_CONSOLE=0 BASELINE_REPORT=
  local root="${RUN_DIR:-$state/results/dspark-widths-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  local draft_width draft_candidates k8_source="${RESUME_K8_FROM:-}" k16_source="${RESUME_K16_FROM:-}"
  local benchmark_override= image_id
  local SKIP_EVAL_BUILD="${SKIP_EVAL_BUILD:-0}"
  if [[ -n "$k16_source" && ( -z "$k8_source" || "${widths[*]}" != '8 16 32' ) ]]; then
    echo 'RESUME_K16_FROM requires RESUME_K8_FROM and --widths 8,16,32' >&2
    return 2
  fi
  if [[ -n "$k8_source" ]]; then
    SKIP_EVAL_BUILD=1
    benchmark_override="$here/benchmark.py"
  fi
  prepare
  ensure_head
  if [[ -n "$k8_source" ]]; then
    image_id="$(docker image inspect --format '{{.Id}}' "$image")"
    python3 - "$root" "$image_id" "$k8_source" "$k16_source" <<'PY'
import json
import sys
from pathlib import Path

root, image_id, *sources = sys.argv[1:]
root = Path(root)
links = {}
for width, path in zip((8, 16), sources):
    if not path:
        continue
    source = Path(path).resolve(strict=True)
    with (source / 'report.json').open() as stream:
        report = json.load(stream)
    if (not report['complete'] or report['config']['width'] != width or report['image_id'] != image_id
            or not (source / 'workload.json').is_file()):
        sys.exit(f'K{width} resume requires a completed report and workload from the current evaluation image')
    links[root / f'k{width}'] = source
root.mkdir(parents=True, exist_ok=True)
for link, source in links.items():
    link.symlink_to(source, target_is_directory=True)
PY
  fi
  if [[ -n "$k16_source" ]]; then
    python3 "$here/summary_dspark.py" "$root" --widths 8 16
  fi
  for draft_width in "${widths[@]}"; do
    draft_candidates=$((draft_width - 1))
    if [[ ( "$draft_width" != 8 || -z "$k8_source" ) && ( "$draft_width" != 16 || -z "$k16_source" ) ]]; then
      RUN_DIR="$root/k$draft_width" dspark_run --stream official --official-limit 64 --context "$context" \
        --max-input-tokens "$input_cap" --prefill-chunk 0 --batch-token-budget 1024 --serving-stream \
        --deepspec-datasets "${datasets[@]}" --max-tokens "$output_cap" "$@" --concurrency 1 --repeats 1
    fi
    export BASELINE_REPORT="$root/k8/report.json"
  done
  python3 "$here/summary_dspark.py" "$root" --widths "${widths[@]}"
  printf 'Results: %s\n' "$root"
}

overnight() {
  : "${NPU_DEVICES:?Set NPU_DEVICES to two assigned physical card IDs, e.g. 4,5}"
  local base result code=0 baseline="${BASELINE_REPORT:-}"
  if [[ -n "$baseline" ]]; then baseline="$(file_path "$baseline")"; fi
  base="${RUN_DIR:-$state/results/gsm8k-overnight-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  mkdir -p "$base"
  base="$(cd "$base" && pwd)"
  (set -o noclobber; printf 'draft_width\tcandidates\texit_code\n' > "$base/status.tsv") || {
    echo "Choose a fresh RUN_DIR for the overnight evaluation" >&2; return 2;
  }
  printf 'Results: %s\n' "$base"
  export DATASETS="${DATASETS:-gsm8k}"
  prepare
  ensure_head
  result="$base/k8-c7"
  BASELINE_REPORT="$baseline" RUN_DIR="$result" EVAL_LOG_TO_CONSOLE=0 \
    bash "$here/run.sh" full "$@" --width 8 --candidates 7 \
    --concurrency 1 --temperature 0 --mtp --device-probe || code=$?
  printf '8\t7\t%s\n' "$code" >> "$base/status.tsv"
  if (( code != 0 )); then
    printf 'K8 / 7 candidates failed (exit %s). See the dataset run.log files under %s\n' "$code" "$result" >&2
    return "$code"
  fi
  sed '1s/^/draft_width,candidates,/; 2,$s/^/8,7,/' "$result/results.csv" > "$base/results.csv"
  printf 'K8 results: %s/results.csv\n' "$base"
}

smoke() {
  run --domain gsm8k --context 512 --stream 4 --holdout 2 --max-tokens 32 \
      --candidates 3 --stride 2 --publish-every 1 --replay-seen --device-probe "$@"
}

overnight_optimized() {
  : "${NPU_DEVICES:?Set NPU_DEVICES to the two assigned physical card IDs}"
  local base stable_reuse
  base="${RUN_DIR:-$state/results/gsm8k-forward-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
  mkdir -p "$base"
  base="$(cd "$base" && pwd)"
  printf 'Results: %s\n' "$base"
  if env -u EVAL_IMAGE ORTHRUS_EVAL_PROFILE=forward SKIP_EVAL_BUILD=0 DATASETS=gsm8k \
       bash "$here/run.sh" prepare &&
     env -u EVAL_IMAGE ORTHRUS_EVAL_PROFILE=forward BASELINE_REPORT= RUN_DIR="$base/smoke" EVAL_LOG_TO_CONSOLE=0 \
       bash "$here/run.sh" smoke --context 1024 --width 8 --candidates 7 --mtp &&
     python3 - "$base/smoke/report.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    report = json.load(stream)
assert report["complete"]
assert report["arm_settings"]["fixed"]["verify_rows"] == 8
for arm in ("mtp_stream", "fixed_stream", "online_stream", "frozen_holdout"):
    assert not report["phases"][arm]["greedy_mismatches"], arm
for arm in ("fixed_stream", "online_stream"):
    stats = report["phases"][arm]["total"]["counters"]
    assert stats["verify_calls"] == stats["rounds"] > 0, arm
assert report["phases"]["online_stream"]["total"]["counters"]["publications"] > 0
PY
  then
    echo 'Forward smoke passed. Running the optimized K8 evaluation.'
    env -u EVAL_IMAGE ORTHRUS_EVAL_PROFILE=forward SKIP_EVAL_BUILD=1 BASELINE_REPORT= \
      RUN_DIR="$base/optimized" bash "$here/run.sh" overnight "$@"
  else
    echo 'Forward smoke did not pass. Running the K8 evaluation with the previous image.'
    stable_reuse=0
    if docker image inspect orthrus-qwen38-company:de3a335-mtp >/dev/null 2>&1; then stable_reuse=1; fi
    env -u EVAL_IMAGE ORTHRUS_EVAL_PROFILE=baseline SKIP_EVAL_BUILD="$stable_reuse" BASELINE_REPORT= \
      RUN_DIR="$base/baseline" bash "$here/run.sh" overnight "$@"
  fi
}

case "${1:-}" in
  dspark|dspark-matrix|dspark-compact|dspark-serving|dspark-k32) mode="$1"; shift; dspark "$mode" "$@";;
  dspark-widths|dspark-4k) shift; dspark_widths "$@";;
  k16-one-pass)
    shift
    reference_dir="${1:?Supply the completed nine-dataset 4K K16 directory}"
    shift
    export RUN_DIR="${RUN_DIR:-$state/results/k16-one-pass-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
    run_saved_k16 "$reference_dir" "$@" --one-pass-k16
    python3 "$here/summary_dspark.py" "$RUN_DIR";;
  deepspec-online) shift; deepspec_online "$@";;
  arena-writing-data) python3 "$here/prepare_data.py" "$data" dspark --arena-tagged;;
  arena-writing) shift; arena_writing "$@";;
  ubtree-probe) shift; ubtree_probe "$@";;
  ubtree-replay)
    shift
    replay_dir="${1:?Supply the completed k16 result directory}"
    shift
    ubtree_replay_script="$here/ubtree_replay.py" ubtree_probe "$replay_dir" --ubtree-replay "$@";;
  ubtree-live)
    shift
    reference_dir="${1:?Supply the completed k16 result directory}"
    shift
    ubtree_live_script="$here/ubtree_live.py" ubtree_probe "$reference_dir" --ubtree-live --ubtree-probe-count 24 "$@";;
  ubtree-parallel)
    shift
    reference_dir="${1:?Supply the completed k16 result directory}"
    shift
    ubtree_parallel=1 ubtree_probe "$reference_dir" --ubtree-parallel "$@";;
  ubtree-suite)
    shift
    reference_dir="${1:?Supply the completed k16 result directory}"
    shift
    ubtree_parallel=1 ubtree_probe "$reference_dir" --ubtree-parallel --ubtree-suite "$@";;
  ddtree32)
    shift
    : "${1:?Supply the k16 directory of the completed nine-dataset 4K run}"
    reference_dir="$1"; shift
    ubtree_parallel=1 ubtree_probe "$reference_dir" --ubtree-parallel --ddtree32 "$@";;
  ubtree-train) shift; ubtree_train "$@";;
  replay-native) shift; run --replay-native "$@";;
  inference) shift; inference "$@";;
  gsm8k) shift; export DATASETS=gsm8k; prepare; full "$@" --concurrency 1 --temperature 0 --mtp --device-probe;;
  overnight) shift; overnight "$@";;
  overnight-optimized) shift; overnight_optimized "$@";;
  all) shift; prepare; ensure_head; RUN_DIR="$state/results/smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$" smoke; full "$@";;
  prepare) prepare;;
  sources) sources;;
  full) shift; full "$@";;
  smoke) shift; smoke "$@";;
  download) download;;
  model) model;;
  inspect-head) convert --inspect;;
  check-head) convert --check;;
  convert) convert;;
  build) build;;
  run) shift; run "$@";;
  -h|--help|'') usage;;
  *) usage >&2; exit 2;;
esac
