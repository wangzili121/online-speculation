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
PORT=${PORT:-auto}
CONCURRENCY=${CONCURRENCY:-1,4,8}
core=${CORE_SUITE:-}
native_mtp=0
if [[ "${CORE_MTP_BACKEND:-vllm}" == pypto ]]; then native_mtp=1; fi
cpu_opts=()
group=${NPU_DEVICES//,/}
if [[ "${TP4_PARALLEL:-0}" == 1 ]]; then
    cpus=${TP4_EVAL_CPUSET:-$("$BENCH_PYTHON" cpu_layout.py "$group")}
    cpu_opts=(--cpuset-cpus "$cpus")
    echo "TP4 group $group CPU affinity $cpus"
fi
if [[ -z "$core" && "${BENCH_SUITE:-deepspec}" == deepspec && ! "$CONCURRENCY" =~ ^[1-8](,[1-8])*$ ]]; then
    printf 'Choose supported client concurrencies from 1 to 8\n' >&2
    exit 2
fi
MODE=${1:-full}
BENCH_SUITE=${BENCH_SUITE:-deepspec}
BLUEPRINT_PROFILE=${BLUEPRINT_PROFILE:-short}
EVAL_CONTEXT=4096
STEP_BUDGET=2048
KV_BUDGET=32768
GPU_FRACTION=.75
pypto_shm_size=16g
MAX_OUTPUT=2048
prefix_flag=--no-enable-prefix-caching
vllm_prefix_metrics=()
case "$BENCH_SUITE/$BLUEPRINT_PROFILE" in
    deepspec/short|deepspec/matched|blueprint/preflight|blueprint/initial-c1|blueprint/initial-c4) ;;
    blueprint/low|blueprint/normal|blueprint/cold|blueprint/warm|blueprint/decode|agentx/*)
        EVAL_CONTEXT=262144
        STEP_BUDGET=4096
        KV_BUDGET=262144
        GPU_FRACTION=.85
        # A 256K AR KV tensor spans slightly more than 16 GiB per rank
        # during the distributed worker's host-to-device staging copy.
        pypto_shm_size=32g
        if [[ "$BLUEPRINT_PROFILE" == decode ]]; then
            MAX_OUTPUT=4096
        fi
        if [[ "$BLUEPRINT_PROFILE" == warm || "$BENCH_SUITE" == agentx ]]; then
            prefix_flag=--enable-prefix-caching
            vllm_prefix_metrics=(--enable-prompt-tokens-details)
        fi
        if [[ "$BENCH_SUITE" == agentx ]]; then
            MAX_OUTPUT=$((EVAL_CONTEXT - 1))
        fi
        ;;
    *) printf 'Invalid benchmark suite/profile
' >&2; exit 2 ;;
esac
slots=8
capture_sizes=1,2,4,8,16,24,32
vllm_args=()
vllm_step=$STEP_BUDGET
core_args=()
dataset_args=()
diagnose=${TP4_DISPATCH_TRACE:-0}
if [[ "$diagnose" != 0 && "$diagnose/$core/$CONCURRENCY/${ARM:-both}" != 1/w8/1/orthrus ]]; then
    echo "TP4_DISPATCH_TRACE requires CORE_SUITE=w8 CONCURRENCY=1 ARM=orthrus" >&2
    exit 2
fi
expected_rev=$CORE_SOURCE_REV
profile_opts=()
if [[ "$diagnose" == 1 ]]; then
    [[ "$MODE" == full ]] || exit 2
    if [[ "$PYPTO_REV" == ffebc0f1a90bf221f22bb7b0b833d66a71b88ece ]]; then
        expected_rev=$PYPTO_REV
        profile_opts=(--legacy-c1)
    fi
fi
if [[ -n "$core" ]]; then
    if [[ "$PYPTO_REV" != "$expected_rev" || "$BENCH_SUITE/$BLUEPRINT_PROFILE" != deepspec/short ||
          ( "${ARM:-both}" != both && "$core/${ARM:-both}" != w16/orthrus && "$diagnose" != 1 &&
            "${CORE_DEEPSPEC_WIDE_RETAKE:-0}" != 1 && "${TP4_ACCEPTANCE_8688:-0}" != 1 ) || "${DEEPSPEC_M64:-0}" != 0 || -z "$PYPTO_IMAGE" ]]; then
        echo "Use bash run-core.sh with the pinned PyPTO container" >&2
        exit 2
    fi
    core_args=(--core "$core")
    if [[ "$core" != speed && "$core" != longswe ]]; then
        names=$("$BENCH_PYTHON" -c 'import core_profile as c, sys; print(*c.datasets({}, {"suite": sys.argv[1]}, False))' "$core")
        read -r -a datasets <<<"$names"
        dataset_args=(--datasets "${datasets[@]}")
    fi
fi
export EVAL_CONTEXT
wave_bp=0
if [[ "$BENCH_SUITE" != deepspec && "$PYPTO_REV" == "$CORE_SOURCE_REV" ]]; then
    wave_bp=1
    prefix=0
    if [[ "$prefix_flag" == --enable-prefix-caching ]]; then prefix=1; fi
    bp_args=(blueprint "$CONCURRENCY" --blueprint "$EVAL_CONTEXT" "$MAX_OUTPUT" "$prefix" --out "$RUN_DIR")
    if [[ "$BENCH_SUITE" == agentx ]]; then
        bp_args+=(--agentx-width "${AGENTX_VERIFY_WIDTH:-8}")
    fi
    pypto_shm_size=96g
    vllm_args=(--async-scheduling --generation-config vllm --block-size 128)
    GPU_FRACTION=.85
fi
arm_selection=${ARM:-both}
if [[ "${CORE_DEEPSPEC_WIDE_RETAKE:-0}" == 1 ]]; then
    [[ $(hostname -s) == node8 && "$NPU_DEVICES" == 0,1,2,3 && "$core" == deepspec &&
       "$MODE" == full && "$arm_selection" == orthrus && "$CONCURRENCY" == 32,16 ]] || {
        echo 'DeepSpec wide retake is restricted to node8/0123 and the C32/C16 Orthrus arm' >&2; exit 2;
    }
fi
case "$arm_selection" in
    all) arms=(ar mtp3 orthrus) ;;
    both) arms=(mtp3 orthrus) ;;
    ar|mtp3|orthrus|orthrus-m64) arms=("$arm_selection") ;;
    *) printf 'ARM must be all, both, ar, mtp3, orthrus or orthrus-m64\n' >&2; exit 2 ;;
esac
use_m64=0
if [[ "$arm_selection" == orthrus-m64 ]]; then
    if [[ "$BENCH_SUITE" != deepspec || "$CONCURRENCY" != 8 ]]; then
        printf 'The M64 comparison arm requires DeepSpec C8\n' >&2
        exit 2
    fi
    use_m64=1
elif [[ "$BENCH_SUITE" == deepspec && "${DEEPSPEC_M64:-0}" == 1 && ",$CONCURRENCY," == *,8,* &&
        "$arm_selection" =~ ^(all|both|orthrus)$ ]]; then
    use_m64=1
    arms+=(orthrus-m64)
fi
if [[ "$MODE" != full && "$MODE" != smoke && ! ( "$MODE" == check && -n "$core" ) ]] || (( $# > 1 )); then
    printf 'Usage: bash run.sh smoke|full\n' >&2
    exit 2
fi
mkdir -p "$RUN_DIR"
RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
MODEL_ROOT=$(cd "$MODEL_ROOT" && pwd -P)
DATA_DIR=${DATA_DIR:-${WORK:-/workspace/models/wangzili/orthrus-eval-work}/data}
mkdir -p "$DATA_DIR"
DATA_DIR=$(cd "$DATA_DIR" && pwd -P)
length_args=()
if [[ "$BENCH_SUITE/$BLUEPRINT_PROFILE" == deepspec/matched ]]; then
    : "${LENGTH_REFERENCE:?Provide the natural DeepSpec result directory}"
    LENGTH_REFERENCE=$(cd "$LENGTH_REFERENCE" && pwd -P)
    length_args=(--length-reference "$LENGTH_REFERENCE")
fi
reuse_long=${CORE_MTP_BASELINE:-}
reuse_retake=${CORE_RETAKE_BASELINE:-}
strict_retake=${CORE_REQUIRE_MTP_REUSE:-0}
if [[ "$strict_retake" == 1 ]]; then
    [[ -n "$reuse_retake" && "$native_mtp" == 1 && "${CORE_PR27:-0}" == 1 ]] || {
        echo "Strict retake requires a native PR27 baseline" >&2; exit 2;
    }
fi
if [[ -n "$reuse_retake" ]]; then
    [[ "$MODE" == full && "$arm_selection" == both && -n "${cpus:-}" && -z "$reuse_long" ]]
    reuse_retake=$(cd -- "$reuse_retake" && pwd -P)
fi
if [[ -n "$reuse_long" ]]; then
    if [[ "$MODE" != full || ( "$core" != speed && "$core" != longswe && "$core" != deepspec ) ||
          "$arm_selection" != both || -z "${cpus:-}" ]]; then
        echo "CORE_MTP_BASELINE requires paired full W8/W16 with TP4_PARALLEL=1" >&2
        exit 2
    fi
    reuse_long=$(cd -- "$reuse_long" && pwd -P)
fi
reuse_baseline=0
if [[ "$BENCH_SUITE" == deepspec && "$MODE" == full && -n "${DEEPSPEC_BASELINE_RUN:-}" ]]; then
    if [[ "$arm_selection" != all ]]; then
        printf 'DeepSpec baseline reuse requires ARM=all. Use run-plan.sh.\n' >&2
        exit 2
    fi
    DEEPSPEC_BASELINE_RUN=$(cd -- "$DEEPSPEC_BASELINE_RUN" && pwd -P)
    reuse_baseline=1
fi
if [[ "$diagnose" == 0 && "$BENCH_SUITE" == deepspec && "$core" != speed && "$core" != longswe && -z "${CORE_REPLAY_FIXTURE:-}" ]]; then
    "$BENCH_PYTHON" prepare.py --data "$DATA_DIR" --sources-only "${dataset_args[@]}"
fi
if [[ "$arm_selection" != mtp3 ]]; then
    : "${PYPTO_REPO:?Set PYPTO_REPO to the Qwen3.8-27B checkout}"
    PYPTO_REPO=$(cd "$PYPTO_REPO" && pwd -P)
    GIT_REV=$(git -C "$PYPTO_REPO" rev-parse HEAD)
    if [[ "$GIT_REV" != "$PYPTO_REV" ]] || ! git -C "$PYPTO_REPO" diff --quiet HEAD -- "$PYPTO_SUBDIR"; then
        printf 'Expected a clean PyPTO serving tree at %s, found %s\n' "$PYPTO_REV" "$GIT_REV" >&2
        exit 2
    fi
    if [[ ( -n "$core" || "$wave_bp" == 1 ) && -n "$(git -C "$PYPTO_REPO" ls-files -o --exclude-standard -- "$PYPTO_SUBDIR/serving" "$PYPTO_SUBDIR/configs")" ]]; then
        echo "Untracked serving code in the pinned checkout" >&2
        exit 2
    fi
    if [[ "$arm_selection" != ar && -z "${ORTHRUS_HEAD:-}" ]]; then
        ORTHRUS_HEAD=$(MODEL_ROOT="$MODEL_ROOT" PYPTO_IMAGE="$PYPTO_IMAGE" bash prepare-head.sh)
    fi
    if [[ "$arm_selection" != ar ]]; then
        ORTHRUS_HEAD=$(cd "$ORTHRUS_HEAD" && pwd -P)
        printf 'Orthrus head: %s\n' "$ORTHRUS_HEAD"
    fi
fi

bench() {
    if [[ -z "${BENCH_IMAGE:-}" ]]; then
        "$BENCH_PYTHON" "$@"
        return
    fi
    local opts=(--rm -i --pull=never --network=host --user "$(id -u):$(id -g)" -e HOME=/tmp
        -e "BENCH_HOST=$(hostname)" -e CORE_MTP_BACKEND -e CORE_PR27 -e CORE_PR28 -e CORE_PR28_RING_FIX -e CORE_DYNAMIC_QUICK -e CORE_ULTIMATE -e CORE_ULTIMATE_MATCHED -e CORE_DEEPSPEC_WIDE_RETAKE -e CORE_AGENTX_KV_BUDGET -e AGENTX_DURATION_SECONDS -e AGENTX_PROBE -e CORE_PR27_SMOKE -e CORE_WAVE5_PAIR -e CORE_ORTHRUS_BASELINE -e LONG_VERIFY_WIDTH -e CORE_DRAFT_WINDOW_TOKENS -e CORE_DRAFT_WINDOW_POLICY -e CORE_GROUPED_CLOSED -e CORE_CELLS -e CORE_PAGED_HISTORY_NZ -e CORE_MTP_MATCH_LENGTH -e DEEPSPEC_VERIFY_WIDTH -e PYPTO_ORTHRUS_CACHE_TASK_ARGS
        -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY -e ALL_PROXY
        -e https_proxy -e http_proxy -e no_proxy -e all_proxy
        -v "$PWD:$PWD:ro" -v "$MODEL_ROOT:$MODEL_ROOT:ro"
        -v "$RUN_DIR:$RUN_DIR" -v "$DATA_DIR:$DATA_DIR" -w "$PWD")
    if [[ -n "${ORTHRUS_HEAD:-}" && "$arm_selection" != mtp3 ]]; then
        opts+=(-v "$ORTHRUS_HEAD:$ORTHRUS_HEAD:ro")
    fi
    if (( ${#length_args[@]} )); then
        opts+=(-v "$LENGTH_REFERENCE:$LENGTH_REFERENCE:ro")
    fi
    if (( reuse_baseline )) && [[ "$1" == reuse-baseline.py ]]; then
        opts+=(-v "$DEEPSPEC_BASELINE_RUN:$DEEPSPEC_BASELINE_RUN:ro")
    fi
    docker run "${cpu_opts[@]}" "${opts[@]}" --entrypoint "${BENCH_IMAGE_PYTHON:-/opt/orthrus-runtime/bin/python}" \
        "$BENCH_IMAGE" "$@"
}

exec 9>"$RUN_DIR/.lock"
flock -n 9 || { printf 'This result directory is already running\n' >&2; exit 2; }
if (( ${#cpu_opts[@]} )); then printf '%s\n' "$cpus" >"$RUN_DIR/cpuset.txt"; fi
if (( wave_bp )); then
    values=$("$BENCH_PYTHON" core_profile.py "${bp_args[@]}")
    read -r slots KV_BUDGET STEP_BUDGET dual_view capture_sizes verify_cap <<<"$values"
    profile_id=$(sha256sum "$RUN_DIR/core-profile.json" | cut -d ' ' -f1)
fi
if [[ -n "$core" ]]; then
    fixture_arg=()
    if [[ "$core" == speed || "$core" == longswe ]]; then
        fixture_arg=(--fixture "${CORE_FIXTURE:?Missing tokenized long prompts}")
    fi
    values=$("$BENCH_PYTHON" core_profile.py "$core" "$CONCURRENCY" "${fixture_arg[@]}" --out "$RUN_DIR")
    read -r slots EVAL_CONTEXT MAX_OUTPUT KV_BUDGET STEP_BUDGET vllm_step dual_view capture_sizes verify_cap <<<"$values"
    vllm_args=(--async-scheduling --generation-config vllm --block-size 128)
    GPU_FRACTION=.85
    if [[ "$EVAL_CONTEXT" == 262144 ]]; then
        pypto_shm_size=96g
    fi
    if (( ${#profile_opts[@]} )); then
        original_env="$PYPTO_REPO/$PYPTO_SUBDIR/configs/orthrus-tp4-k16.env"
        cmp "$original_env" "$TP4_DIAG_ORIGINAL/core-k16.env"
        cp "$original_env" "$RUN_DIR/core-k16.env"
        if [[ "${PYPTO_ORTHRUS_CACHE_TASK_ARGS:-1}" == 0 ]]; then
            printf '\nexport PYPTO_ORTHRUS_CACHE_TASK_ARGS=0\n' >>"$RUN_DIR/core-k16.env"
        fi
    fi
    profile_id=$(sha256sum "$RUN_DIR/core-profile.json" | cut -d ' ' -f1)
    if (( ${#profile_opts[@]} )); then
        profile_id=$(sha256sum "$RUN_DIR/core-k16.env" "$RUN_DIR/core-profile.json" | cut -d ' ' -f1 | sha256sum | cut -d ' ' -f1)
    fi
fi
npu_smi=$(command -v npu-smi || true)
[[ -n "$npu_smi" ]] || npu_smi=/usr/local/sbin/npu-smi
endpoint=$(bench - "$NPU_DEVICES" "$PORT" <<'PY'
import socket, sys
cards = sys.argv[1].split(",")
if len(cards) != 4 or len(set(cards)) != 4 or any(x not in "01234567" or len(x) != 1 for x in cards):
    raise SystemExit("NPU_DEVICES must identify four distinct physical cards 0–7")
value = sys.argv[2]
if value != "auto" and (not value.isascii() or not value.isdecimal() or not 1024 <= int(value) <= 65535):
    raise SystemExit("PORT must be auto or an integer in [1024, 65535]")
with socket.socket() as sock:
    # An immediately preceding service can leave connections in TIME_WAIT.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", 0 if value == "auto" else int(value)))
    except OSError as exc:
        raise SystemExit(f"Cannot bind benchmark port {value}: {exc}. Set PORT=auto or use a free port.")
    print(sock.getsockname()[1], *cards)
PY
)
read -r -a endpoint_fields <<<"$endpoint"
PORT=${endpoint_fields[0]}
card_ids=("${endpoint_fields[@]:1}")
lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
mkdir -p "$lock_dir"
exec {port_lock}>"$lock_dir/port${PORT}.lock"
flock -n "$port_lock" || { printf 'Port %s is reserved by another benchmark\n' "$PORT" >&2; exit 2; }
printf 'Benchmark endpoint 127.0.0.1:%s on physical cards %s\n' "$PORT" "$NPU_DEVICES"
for card in "${card_ids[@]}"; do
    exec {card_lock}>"$lock_dir/npu${card}.lock"
    flock -n "$card_lock" || { printf 'Card %s is reserved by another benchmark\n' "$card" >&2; exit 2; }
done

wait_for_cards() {
    local snapshot card attempt ready
    printf 'Checking idle physical cards %s\n' "$NPU_DEVICES"
    for ((attempt=0; attempt<12; attempt++)); do
        if ! snapshot=$(timeout 10s "$npu_smi" info); then
            echo "npu-smi info failed or timed out; attempt $((attempt+1))/12" >&2
            sleep 5
            continue
        fi
        ready=1
        for card in "${card_ids[@]}"; do
            if ! printf '%s\n' "$snapshot" | grep -Eq "No running processes found in NPU ${card}([[:space:]|]|$)"; then
                ready=0
            fi
        done
        if [[ "$ready" == 1 ]]; then
            return 0
        fi
        printf 'Waiting for physical cards %s to become idle (%s/12)\n' "$NPU_DEVICES" "$((attempt+1))"
        sleep 5
    done
    printf 'Cannot confirm all four cards are idle. Check npu-smi info.\n' >&2
    return 1
}

# This keeps source, data and runtime preparation outside the timed region.
if [[ "$arm_selection" != orthrus && "$arm_selection" != orthrus-m64 ]] &&
   { (( ! native_mtp )) || [[ "$BENCH_SUITE" != deepspec ]]; }; then
    docker_id=$(vllm_image_id)
fi
bench -c 'import httpx'
if [[ "$BENCH_SUITE" == deepspec ]]; then
    if [[ "$arm_selection" != ar && "$arm_selection" != mtp3 && "$GIT_REV" == "$M64_SOURCE_REV" ]]; then
        orthrus_source="$RUN_DIR/orthrus-source"
        mkdir -p "$orthrus_source"
        cp "$PYPTO_REPO/$PYPTO_SUBDIR/run.sh" "$orthrus_source/"
        cp -R "$PYPTO_REPO/$PYPTO_SUBDIR/serving" "$orthrus_source/"
        git -C "$orthrus_source" apply "$PWD/narrow-verifier/serving.patch"
        cp narrow-verifier/*.py "$orthrus_source/serving/orthrus/"
        orthrus_source_id=$(sha256sum narrow-verifier/*.py narrow-verifier/serving.patch | sha256sum | cut -d ' ' -f1)
    elif (( use_m64 )); then
        printf 'M64 requires the tested TP4 serving source %s\n' "$M64_SOURCE_REV" >&2
        exit 2
    fi
    incoming="$RUN_DIR/fixture.pending.json"
    if [[ "$diagnose" == 1 ]]; then
        cp -- "${TP4_DIAG_ORIGINAL:?Missing original result}/fixture.json" "$incoming"
        core_args+=(--replay-383)
    elif [[ -n "${CORE_REPLAY_FIXTURE:-}" ]]; then
        cp -- "$CORE_REPLAY_FIXTURE" "$incoming"
    elif [[ "$core" == speed || "$core" == longswe ]]; then
        cp -- "${CORE_FIXTURE:?Missing tokenized long prompts}" "$incoming"
    else
        bench prepare.py --model "$MODEL_ROOT" --data "$DATA_DIR" --output "$incoming" --limit "${DATASET_LIMIT:-64}" "${dataset_args[@]}"
    fi
    if [[ -f "$RUN_DIR/fixture.json" ]]; then
        cmp "$incoming" "$RUN_DIR/fixture.json" || { printf 'Fixture differs from saved results\n' >&2; exit 2; }
        rm -- "$incoming"
    else
        mv -- "$incoming" "$RUN_DIR/fixture.json"
    fi
    if (( reuse_baseline )); then
        baseline=$(bench reuse-baseline.py "$DEEPSPEC_BASELINE_RUN" --output "$RUN_DIR" \
            --fixture "$RUN_DIR/fixture.json" --cards "$NPU_DEVICES" --concurrency "$CONCURRENCY" \
            --mtp-launch "$VLLM_IMAGE/$docker_id/mtp3/tp4" "${length_args[@]}")
        case "$baseline" in
            reuse) arms=(orthrus) ;;
            run-mtp3) arms=(mtp3 orthrus) ;;
            *) printf 'Unexpected DeepSpec reuse decision %s\n' "$baseline" >&2; exit 2 ;;
        esac
        if (( use_m64 )); then arms+=(orthrus-m64); fi
    fi
else
    : "${BLUEPRINT_PLAN:?Use bash run-plan.sh to initialize the Blueprint plan}"
    if [[ -f "$RUN_DIR/blueprint-plan.json" ]]; then
        cmp "$BLUEPRINT_PLAN" "$RUN_DIR/blueprint-plan.json"
    else
        cp -- "$BLUEPRINT_PLAN" "$RUN_DIR/blueprint-plan.json"
    fi
    if [[ "$BENCH_SUITE" == agentx && ! -s "$BENCH_STATE/aiperf/${AGENTX_TRACE_RECEIPT:-trace-weka-full.json}" ]]; then
        printf 'Run bash setup-aiperf.sh agentx first\n' >&2
        exit 2
    fi
    if [[ "$arm_selection" != mtp3 ]]; then
        [[ -n "$PYPTO_IMAGE" ]] || { printf 'Blueprint requires the PyPTO benchmark container\n' >&2; exit 2; }
        if [[ "$PYPTO_REV" != "$CORE_SOURCE_REV" ]]; then
            overlay="$RUN_DIR/agentx-overlay"
            mkdir -p "$overlay/serving"
            for module in api.py engine.py distributed.py; do
                cp "$PYPTO_REPO/$PYPTO_SUBDIR/serving/$module" "$overlay/serving/$module"
            done
            git -C "$overlay" apply "$PWD/agentx-chat-ignore-eos.patch"
        fi
    fi
    read -r AIPERF_CLIENT <"$BENCH_STATE/aiperf/${AGENTX_CLIENT_RECEIPT:-client}"
fi
if [[ "$arm_selection" != mtp3 && "$arm_selection" != ar ]]; then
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
    if [[ "$diagnose" == 1 && "$head_hash" != abd282d848010762e95b82f91299b17ade84d744289c7d026c90b35918b18458 ]]; then
        echo "Head differs from the original 383 run" >&2; exit 2
    fi
    if [[ "${CORE_DEEPSPEC_WIDE_RETAKE:-0}" == 1 ]]; then
        [[ "$head_hash" == "$(cat "$RUN_DIR/expected-head.sha256")" ]] || { echo 'Historical Orthrus head digest differs'; exit 2; }
    fi
    printf 'Orthrus head SHA256: %s\n' "$head_hash"
    if [[ "$PYPTO_REV" == "$CORE_SOURCE_REV" ]]; then
        trained_block=$("$BENCH_PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["block_size"])' \
            "$ORTHRUS_HEAD/manifest.json")
        if [[ "$trained_block" == 32 || "${CORE_ULTIMATE:-0}" == 1 || "${CORE_DYNAMIC_QUICK:-0}" == 1 || ( "$BENCH_SUITE" == agentx && "${AGENTX_LIGHT_CAPTURE:-0}" == 1 ) ]]; then
            # Copy a private serving tree for K32 compatibility and lightweight host acceptance counters.
            orthrus_source="$RUN_DIR/orthrus-k32-compat"
            compat_tmp=$(mktemp -d "$RUN_DIR/.k32-compat.XXXXXXXX")
            cp "$PYPTO_REPO/$PYPTO_SUBDIR/run.sh" "$compat_tmp/"
            cp -R "$PYPTO_REPO/$PYPTO_SUBDIR/serving" "$compat_tmp/"
            patches=()
            if [[ "${CORE_ULTIMATE:-0}" == 1 ]]; then
                [[ "$PYPTO_REV" == "$CORE_ULTIMATE_REV" ]]
                cp -R "$PYPTO_REPO/$PYPTO_SUBDIR/configs" "$compat_tmp/"
                "$BENCH_PYTHON" ultimate-compat.py "$compat_tmp"
                patches+=(ultimate-compat.py)
                if [[ "$CORE_ULTIMATE_REV" == "$DEEPSPEC_WIDE_RETAKE_REV" ]]; then
                    git -C "$compat_tmp" apply "$PWD/deepspec-wide-metrics.patch"
                    patches+=(deepspec-wide-metrics.patch)
                fi
                if [[ "${CORE_AGENTX_SCHED_COMPARE:-0}" == 1 ]]; then
                    "$BENCH_PYTHON" agentx-scheduler-metrics.py "$compat_tmp"
                    patches+=(agentx-scheduler-metrics.py)
                fi
            elif [[ "${CORE_DYNAMIC_QUICK:-0}" == 1 ]]; then
                [[ "$PYPTO_REV" == "$PR23_DYNAMIC_QUICK_REV" ]]
                cp -R "$PYPTO_REPO/$PYPTO_SUBDIR/configs" "$compat_tmp/"
                patches+=(dynamic-6780-compat.patch)
            else
                if [[ "$trained_block" == 32 ]]; then patches+=(k32-trained-head.patch); fi
                if [[ "$BENCH_SUITE" == agentx && "${AGENTX_LIGHT_CAPTURE:-0}" == 1 ]]; then
                    patches+=(agentx-acceptance-histogram.patch)
                fi
            fi
            if [[ "${CORE_ULTIMATE:-0}" != 1 ]]; then
                for patch in "${patches[@]}"; do git -C "$compat_tmp" apply "$PWD/$patch"; done
            fi
            if [[ -d "$orthrus_source" ]]; then
                diff -qr -x __pycache__ "$compat_tmp" "$orthrus_source"
                rm -rf -- "$compat_tmp"
            else
                mv -- "$compat_tmp" "$orthrus_source"
            fi
            orthrus_source_id=$(sha256sum "${patches[@]}" | cut -d ' ' -f1 | sha256sum | cut -d ' ' -f1)
            # Keep the old single-patch identity stable for historical campaigns.
            if [[ "${patches[*]}" == k32-trained-head.patch ]]; then
                orthrus_source_id=$(sha256sum k32-trained-head.patch | cut -d ' ' -f1)
            fi
            printf 'Orthrus private serving patches: %s (%s)\n' "${patches[*]}" "$orthrus_source_id"
        fi
    fi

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
sampler_pid=
cleanup() {
    if [[ -n "$sampler_pid" ]]; then
        kill "$sampler_pid" 2>/dev/null || true
        wait "$sampler_pid" 2>/dev/null || true
        sampler_pid=
    fi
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

if [[ -n "$core" || "$wave_bp" == 1 ]]; then
    env_digest=$profile_id
fi
pypto_devices=$NPU_DEVICES
if [[ -n "$PYPTO_IMAGE" ]]; then
    pypto_devices=0,1,2,3
fi
pypto_args=(--model-root "$MODEL_ROOT"
    --devices "$pypto_devices" --tp 4 --ep 1 --dp 1 --mtp-draft-count 0
    --max-model-len "$EVAL_CONTEXT" --max-output-tokens "$MAX_OUTPUT" --max-num-seqs "$slots" --max-num-batched-tokens "$STEP_BUDGET"
    --mixed-prefill-chunk-tokens 0 --kv-page-tokens 128 --kv-admission-budget-tokens "$KV_BUDGET"
    "$prefix_flag" --startup-timeout-s 2400 --simpler-device-strace 0 --clock-alignment 0
    --host 127.0.0.1 --port "$PORT" --served-model-name qwen38-tp4)
if [[ "$BENCH_SUITE" == agentx && "${CORE_PR28:-0}" == 1 ]]; then
    pypto_args+=(--prefix-cache-policy lru --prefix-cache-max-mib 0 --queue-timeout-s 0 --device-timeout-s 120)
fi
if (( wave_bp )) && [[ "$dual_view" == 1 && "$prefix_flag" == --enable-prefix-caching ]]; then
    pypto_args+=(--mixed-prefill-chunk-tokens 512 --prefix-cache-entries 16)
fi
start_pypto() {
    local spec="$1"
    shift
    local server_source="$PYPTO_REPO/$PYPTO_SUBDIR" container_source="/serving/$PYPTO_SUBDIR" m64=0
    local abi jit_cache server_repo="$PYPTO_REPO" server_rev="$PYPTO_REV"
    if [[ "$spec" == mtp3 && "${CORE_PR27:-0}" == 1 ]]; then
        server_repo="$BENCH_STATE/serving-$PR27_SOURCE_REV"
        server_rev="$PR27_SOURCE_REV"
        [[ $(git -C "$server_repo" rev-parse HEAD) == "$server_rev" ]] && git -C "$server_repo" diff --quiet HEAD -- "$PYPTO_SUBDIR" || return 2
        server_source="$server_repo/$PYPTO_SUBDIR"
    fi
    abi=$(printf '%s\n' "$pypto_id" "$slots" "$EVAL_CONTEXT" "$KV_BUDGET" "$STEP_BUDGET" "$prefix_flag" \
        "${TP4_LONG_FUSED_VOCAB:-0}" "${orthrus_source_id:-}" "${env_digest:-}" | sha256sum | cut -d ' ' -f1)
    jit_cache="${PYPTO_CACHE_DIR:-$BENCH_STATE/jit}/$server_rev/$PYPTO_CORE_PIN/$SIMPLER_PIN/$spec/$abi"
    mkdir -p "$jit_cache"
    jit_cache=$(cd "$jit_cache" && pwd -P)
    printf '%s\n' "$jit_cache" >"$RUN_DIR/$spec-jit-path.txt"
    local spec_args=(--speculative-method none)
    local native_flags=()
    if [[ "$spec" == mtp3 ]] && (( native_mtp )); then
        if [[ "${CORE_PR27:-0}" == 1 ]]; then spec_args=(); fi
        spec_args+=(--mtp-draft-count 3 --kv-pool-tokens "$KV_BUDGET")
        if [[ "$prefix_flag" == --enable-prefix-caching ]]; then
            spec_args+=(--prefix-cache-entries "${AGENTX_PREFIX_ENTRIES:-16}")
        fi
        readarray -t native_flags < <("$BENCH_PYTHON" -c 'import native_mtp,sys; print(*[f"{k}={v}" for k,v in native_mtp.flags(int(sys.argv[1]),int(sys.argv[2])).items()],sep="\n")' "$slots" "$STEP_BUDGET")
    fi
    if [[ "$spec" == orthrus* ]]; then
        if [[ -n "${orthrus_source:-}" ]]; then
            server_source="$orthrus_source"
            container_source=/eval-orthrus
        fi
        if [[ "$spec" == orthrus-m64 ]]; then m64=1; fi
        spec_args=(--speculative-method orthrus --orthrus-head "$ORTHRUS_HEAD")
        if (( native_mtp )) || [[ "${CORE_WAVE5_PAIR:-0}" == 1 ]]; then
            spec_args+=(--kv-pool-tokens "$KV_BUDGET")
            if [[ "$prefix_flag" == --enable-prefix-caching ]]; then spec_args+=(--prefix-cache-entries "${AGENTX_PREFIX_ENTRIES:-16}"); fi
        fi
        if [[ "$PYPTO_REV" == "$CORE_SOURCE_REV" ]]; then
            spec_args+=(--orthrus-dual-view "$dual_view" --orthrus-verify-max-candidates "$verify_cap")
            if [[ ( -n "$core" || ( "$BENCH_SUITE" == agentx && "${CORE_PR28:-0}" == 1 ) ) && "${CORE_DRAFT_WINDOW_TOKENS:-0}" != 0 ]]; then
                spec_args+=(--orthrus-draft-window-tokens "$CORE_DRAFT_WINDOW_TOKENS")
                if [[ "${CORE_DRAFT_WINDOW_POLICY:-tail}" != tail ]]; then
                    spec_args+=(--orthrus-draft-window-policy "$CORE_DRAFT_WINDOW_POLICY")
                fi
            fi
        fi
    fi
    local diag=""
    if [[ "$diagnose" == 1 ]]; then
        diag="$RUN_DIR/trace-launcher.sh"
        sed 's|-m uvicorn serving.api:app|/dispatch_trace.py serving.api:app|' "$server_source/run.sh" >"$diag"
        grep -q '/dispatch_trace.py serving.api:app' "$diag" || exit 2
    fi
    if [[ -n "$PYPTO_IMAGE" ]]; then
        local opts=() dev mount logical
        if [[ -n "$diag" ]]; then
            opts+=(-v "$diag:$container_source/run.sh:ro" -v "$PWD/dispatch_trace.py:/dispatch_trace.py:ro")
        fi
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
        if [[ "$PYPTO_REV" == "$CORE_SOURCE_REV" ]]; then opts+=(-e TP4_STANDARD_CLI=1); fi
        if [[ -n "${overlay:-}" ]]; then
            for mount in "$overlay"/serving/*.py; do
                opts+=(-v "$mount:/serving/$PYPTO_SUBDIR/serving/${mount##*/}:ro")
            done
        fi
        if [[ "$spec" == orthrus* ]]; then
            opts+=(-v "$ORTHRUS_HEAD:$ORTHRUS_HEAD:ro")
            if [[ -n "${orthrus_source:-}" ]]; then
                opts+=(-v "$server_source:$container_source:ro")
            fi
        fi
        if (( ${#profile_opts[@]} )) && [[ "$spec" == orthrus ]]; then
            opts+=(-e PYPTO_ORTHRUS_PROFILE=k16 -e "ORTHRUS_DUAL_VIEW=$dual_view"
                -v "$RUN_DIR/core-k16.env:$container_source/configs/orthrus-tp4-k16.env:ro")
        fi
        if [[ "${CORE_PAGED_HISTORY_NZ:-0}" == 1 ]]; then
            opts+=(-e TP4_PAGED_HISTORY_NZ=1)
        fi
        if [[ "$spec" == orthrus && ( "${CORE_DYNAMIC_QUICK:-0}" == 1 || "${CORE_ULTIMATE:-0}" == 1 ) ]]; then
            opts+=(-e ORTHRUS_DYNAMIC_BLOCK=1 -e ORTHRUS_ENTROPY_WAVE_PACKING=1)
        fi
        if [[ "$spec" == orthrus && "${CORE_ULTIMATE:-0}" == 1 ]]; then
            opts+=(-e TP4_ORTHRUS_HOST_PREFIX_MIRROR=0)
        fi
        if [[ "$spec" == orthrus && "${CORE_AGENTX_SCHED_COMPARE:-0}" == 1 ]]; then
            opts+=(-e TP4_ORTHRUS_MAX_OVERTAKES -e TP4_ORTHRUS_HARD_WAIT_S)
            if [[ "${AGENTX_SEALED:-0}" == 1 && -n "${TP4_ORTHRUS_DECODE_QUOTA_MIN:-}" ]]; then
                opts+=(-e TP4_ORTHRUS_DECODE_QUOTA_MIN)
            fi
            if [[ "${AGENTX_FIFO_COMPARE:-0}" == 1 && -n "${TP4_ORTHRUS_SCHEDULE_MODE:-}" ]]; then
                opts+=(-e TP4_ORTHRUS_SCHEDULE_MODE)
            fi
        fi
        if [[ "$spec" == orthrus && "${CORE_DEEPSPEC_WIDE_RETAKE:-0}" == 1 ]]; then
            opts+=(-e TP4_HBM_SAMPLE_BATCHES=128)
        fi
        if [[ "$BENCH_SUITE" == agentx && "${CORE_PR28:-0}" == 1 ]]; then
            if [[ "${AGENTX_LIGHT_CAPTURE:-0}" == 1 ]]; then
                opts+=(-e TP4_HBM_SAMPLE_BATCHES=0 -e AGENTX_LIGHT_CAPTURE=1)
            else
                opts+=(-e TP4_HBM_SAMPLE_BATCHES=32)
            fi
        fi
        if [[ "$spec" == orthrus && "${CORE_ULTIMATE:-0}" == 1 && "$EVAL_CONTEXT" == 262144 ]]; then
            opts+=(-e TP4_ORTHRUS_COMPACT_HEAP=1 -e TP4_ORTHRUS_SHARDED_EMBEDDING=1 -e TP4_ORTHRUS_RESERVE_PREFILL=0)
        elif [[ "$spec" == orthrus && ( "${CORE_PR28_AGENTX_FIXED:-0}" == 1 ||
              ( "${CORE_PR28_RING_FIX:-0}" == 1 && "$EVAL_CONTEXT" == 262144 &&
                "$STEP_BUDGET" == 4096 && "$dual_view" == 0 ) ) ]]; then
            opts+=(-e TP4_ORTHRUS_COMPACT_HEAP=1 -e TP4_ORTHRUS_RESERVE_PREFILL=0)
        fi
        for flag in "${native_flags[@]}"; do opts+=(-e "$flag"); done
        if [[ "${CORE_PR27:-0}" == 1 ]]; then
            opts+=(-e HCCL_IF_BASE_PORT -e HCCL_HOST_SOCKET_PORT_RANGE -e HCCL_NPU_SOCKET_PORT_RANGE -e TMPDIR=/work/tmp)
            mkdir -p "$RUN_DIR/pypto-work/tmp"
        fi
        opts+=(-e "TP4_EVAL_M64_VERIFY=$m64" -e "TP4_LONG_FUSED_VOCAB=${TP4_LONG_FUSED_VOCAB:-0}"
            -v "$jit_cache:/eval-jit-cache")
        opts+=(-e EVAL_CONTEXT -e "TP4_EVAL_ARM=$spec" -v "$PWD/orthrus-env.sh:/orthrus-env.sh:ro")
        mkdir -p "$RUN_DIR/pypto-work/ascend-log"
        exec docker run "${cpu_opts[@]}" --rm --pull=never --network=host --runtime=runc --shm-size="$pypto_shm_size" \
            "${opts[@]}" -v "$server_repo:/serving:ro" \
            -v "$MODEL_ROOT:$MODEL_ROOT:ro" \
            -v "$RUN_DIR/pypto-work:/work" -w /work --entrypoint /bin/bash "$PYPTO_IMAGE" -c '
            set -eo pipefail
            source /opt/runtime-env.sh
            unset ASCEND_RT_VISIBLE_DEVICES PYPTO_SERVICE_TRACE_FILE PYPTO_PROG_BUILD_DIR
            export PYTHON=/opt/orthrus-runtime/bin/python TORCH_DEVICE_BACKEND_AUTOLOAD=0
            export ASCEND_PROCESS_LOG_PATH=/work/ascend-log ASCEND_GLOBAL_LOG_LEVEL=3
            if [[ "${TP4_STANDARD_CLI:-0}" != 1 && "${PYPTO_ORTHRUS_PROFILE:-}" != k16 ]]; then
                source /orthrus-env.sh "$TP4_EVAL_ARM"
            fi
            unset TP4_HOST_PROFILE TP4_MTP_PREFILL_PRESSURE
            export PYPTO_RUNTIME_LOG=warn
            export PYPTO_CACHE=1 PYPTO_CACHE_DIR=/eval-jit-cache SIMPLER_HOST_STRACE_ENABLE=0
            export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
            if [[ "${TP4_DEVICE_PREFLIGHT:-0}" == 1 ]]; then
                "$PYTHON" - <<PYJIT
from pypto.jit._toolchain import capture_toolchain
toolchain = capture_toolchain("a2a3", "tensormap_and_ringbuffer")
print("JIT toolchain usable", toolchain.usable, toolchain.failures, flush=True)
PYJIT
                "$PYTHON" /device_probe.py 0 1 2 3
            fi
            if [[ "${AGENTX_LIGHT_CAPTURE:-0}" == 1 && " $* " != *" --check-config "* ]]; then
                "$PYTHON" - "$@" <<PYREPRO
import json, os, sys
from pathlib import Path
prefixes = ("TP4_", "PYPTO_", "ORTHRUS_", "SIMPLER_", "ASCEND_", "HCCL_", "OMP_", "HF_", "TRANSFORMERS_")
secrets = ("_PASSWORD", "_SECRET", "_API_KEY", "_ACCESS_TOKEN", "_CREDENTIAL")
env = {k: v for k, v in os.environ.items() if k.startswith(prefixes)
       and k not in ("HF_TOKEN", "HF_HUB_TOKEN") and not k.endswith(secrets)}
Path("/work/agentx-launch.json").write_text(json.dumps({"argv": sys.argv[1:], "environment": env}, indent=2))
PYREPRO
            fi
            exec bash "$@"
        ' _ "$container_source/run.sh" "${pypto_args[@]}" "${spec_args[@]}" "$@"
    fi
    if [[ -n "${PYPTO_ENV:-}" ]]; then
        set +u
        source "$PYPTO_ENV"
        set -u
    fi
    unset ASCEND_RT_VISIBLE_DEVICES PYPTO_SERVICE_TRACE_FILE PYPTO_PROG_BUILD_DIR
    if [[ "$PYPTO_REV" != "$CORE_SOURCE_REV" ]]; then source ./orthrus-env.sh "$spec"; fi
    unset TP4_HOST_PROFILE TP4_MTP_PREFILL_PRESSURE
    export PYPTO_RUNTIME_LOG=warn SIMPLER_HOST_STRACE_ENABLE=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0
    export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    mkdir -p "$RUN_DIR/pypto-work/ascend-log"
    cd "$RUN_DIR/pypto-work"
    export PYPTO_CACHE=1 PYPTO_CACHE_DIR="$jit_cache"
    export TP4_EVAL_M64_VERIFY="$m64"
    exec bash "$server_source/run.sh" "${pypto_args[@]}" "${spec_args[@]}" "$@"
}
if [[ "$arm_selection" != mtp3 || "$native_mtp" == 1 ]]; then
    if [[ "$arm_selection" == mtp3 ]]; then
        native_repo="$PYPTO_REPO"
        if [[ "${CORE_PR27:-0}" == 1 ]]; then native_repo="$BENCH_STATE/serving-$PR27_SOURCE_REV"; fi
        GIT_REV=$(git -C "$native_repo" rev-parse HEAD)
    fi
    pypto_id=host
    if [[ -n "$PYPTO_IMAGE" ]]; then
        pypto_id=$(docker image inspect --format '{{.Id}}' "$PYPTO_IMAGE")
        TP4_BOUND_CPUS="${cpus:-}" bash setup.sh --check-runtime "$pypto_id" >"$RUN_DIR/pypto-runtime.log"
    fi
    if (( native_mtp )) && [[ "$arm_selection" == both || "$arm_selection" == mtp3 ]]; then
        (start_pypto mtp3 --check-config) >"$RUN_DIR/mtp3-config.json"
        "$BENCH_PYTHON" - "$RUN_DIR/mtp3-config.json" "$slots" "$EVAL_CONTEXT" "$MAX_OUTPUT" "$STEP_BUDGET" "$KV_BUDGET" "$prefix_flag" <<'PYCFG'
import json,os,sys
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_bytes())
slots,context,output,step,kv=map(int,sys.argv[2:7])
expected=dict(tp=4,dp=1,ep=1,max_num_seqs=slots,max_model_len=context,max_output_tokens=output,
              mtp_draft_count=3,kv_page_tokens=128,max_num_batched_tokens=step,
              kv_admission_budget_tokens=kv,kv_pool_tokens=kv,prefix_cache=sys.argv[7]=="--enable-prefix-caching")
if os.getenv("CORE_PR28") == "1" and expected["prefix_cache"]:
    expected.update(prefix_cache_entries=64, prefix_cache_policy="lru")
if any(cfg.get(k)!=v for k,v in expected.items()):
    raise ValueError(f"Unexpected native MTP3 config: {cfg}")
print("Checked native PyPTO MTP3 profile", expected)
PYCFG
    fi
    if [[ "$arm_selection" != ar && "$arm_selection" != mtp3 ]]; then
        (start_pypto orthrus --check-config) >"$RUN_DIR/pypto-config.json"
        if (( use_m64 )); then
            (start_pypto orthrus-m64 --check-config) >"$RUN_DIR/orthrus-m64-config.json"
        fi
    fi
    if (( ! reuse_baseline )) && [[ "$arm_selection" == all || "$arm_selection" == ar ]]; then
        (start_pypto ar --check-config) >"$RUN_DIR/ar-config.json"
    fi
fi

if (( wave_bp )) && [[ "$arm_selection" != ar && "$arm_selection" != mtp3 ]]; then
    "$BENCH_PYTHON" core_profile.py "${bp_args[@]}" --check
fi
if [[ -n "$core" ]]; then
    "$BENCH_PYTHON" core_profile.py "$core" "$CONCURRENCY" --out "$RUN_DIR" --model "$MODEL_ROOT" --check "${profile_opts[@]}"
    if [[ "$core" != w8 && "$core" != w16 ]]; then
        "$BENCH_PYTHON" kv_audit.py plan "$RUN_DIR"
        if grep -qx SKIPPED_KV "$RUN_DIR/resource-status.txt"; then exit 0; fi
    fi
    if [[ "$MODE" == check ]]; then exit 0; fi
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
    exec docker run "${cpu_opts[@]}" "${opts[@]}" --entrypoint bash "$docker_id" -lc '
      export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/dcmi:${LD_LIBRARY_PATH:-}
      exec env -u ASCEND_RT_VISIBLE_DEVICES python -u -m vllm.entrypoints.openai.api_server "$@"
    ' _ --host 127.0.0.1 --port "$PORT" --model /models/qwen --served-model-name qwen38-tp4 \
        --tensor-parallel-size 4 --dtype bfloat16 --max-model-len "$EVAL_CONTEXT" --max-num-seqs "$slots" \
        --max-num-batched-tokens "$vllm_step" --gpu-memory-utilization "$GPU_FRACTION" --enable-chunked-prefill \
        "$prefix_flag" "${vllm_prefix_metrics[@]}" --limit-mm-per-prompt '{"image":0,"video":0}' \
        "${vllm_args[@]}" --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":['"$capture_sizes"']}' \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
}

capture_hbm() {
    if [[ -n "$core" && "$core" != w8 && "$core" != w16 ]]; then
        { "$npu_smi" info || true; } | "$BENCH_PYTHON" kv_audit.py "$1" "$RUN_DIR" --arm "$arm" --cards "$NPU_DEVICES"
    fi
}

if [[ -n "$reuse_long" ]]; then
    BENCH_HOST=$(hostname) "$BENCH_PYTHON" reuse-long-mtp.py "$reuse_long" "$RUN_DIR" \
        "$NPU_DEVICES" "$CONCURRENCY" "$VLLM_IMAGE/$docker_id/mtp3/tp4" "$head_hash"
    arms=(orthrus)
fi

if (( native_mtp )); then
    mtp_rev="$GIT_REV"
    if [[ "${CORE_PR27:-0}" == 1 ]]; then mtp_rev="$PR27_SOURCE_REV"; fi
    mtp_identity="$mtp_rev/$pypto_id/native-mtp3/tp4"
else
    mtp_identity="$VLLM_IMAGE/${docker_id:-}/mtp3/tp4"
fi
if [[ -n "$reuse_retake" ]]; then
    reuse_opts=()
    if [[ "$strict_retake" == 1 ]]; then reuse_opts+=(--require-complete); fi
    if [[ "${CORE_RETAKE_NEW_HEAD:-0}" == 1 ]]; then
        [[ "$strict_retake" == 1 ]] || { echo "New-head reuse requires strict baseline reuse" >&2; exit 2; }
        reuse_opts+=(--allow-new-head)
    fi
    if ! decision=$(BENCH_HOST=$(hostname) "$BENCH_PYTHON" retake_baseline.py "$reuse_retake" "$RUN_DIR" \
        "$NPU_DEVICES" "$CONCURRENCY" "$mtp_identity" "$head_hash" "${reuse_opts[@]}"); then
        if [[ "$strict_retake" == 1 || "${CORE_WAVE5_PAIR:-0}" != 1 || -e "$RUN_DIR/retake-mtp-reuse.json" || -e "$RUN_DIR/mtp3" || -e "$RUN_DIR/kv-effective.json" ]]; then
            exit 2
        fi
        if [[ "${CORE_MTP_MATCH_LENGTH:-0}" == 1 ]]; then
            echo "Rejected matched-length natural baseline; cannot choose a different cohort silently." >&2
            exit 2
        fi
        echo "Historical MTP3 reuse rejected; measuring this cohort on its assigned cards." >&2
        decision=fill
    fi
    if [[ "$strict_retake" == 1 && "$decision" != reuse ]]; then
        echo "Strict retake refused to run any MTP3 cells" >&2; exit 2
    fi
    case "$decision" in
        reuse) arms=(orthrus) ;;
        fill) arms=(mtp3 orthrus) ;;
        *) exit 2 ;;
    esac
fi

if (( ! native_mtp )) && [[ "$BENCH_SUITE" == agentx && -n "${CORE_AGENTX_BASELINE:-}" && "$arm_selection" == both ]]; then
    decision=$("$BENCH_PYTHON" reuse-agentx.py "$CORE_AGENTX_BASELINE" "$RUN_DIR" "$MODEL_ROOT" \
        "$BENCH_STATE/aiperf/${AGENTX_TRACE_RECEIPT:-trace-weka-full.json}" "$NPU_DEVICES" "$VLLM_IMAGE/$docker_id/mtp3/tp4" "$CONCURRENCY")
    case "$decision" in
        reuse) arms=(orthrus) ;;
        fill) arms=(mtp3 orthrus) ;;
        *) exit 2 ;;
    esac
fi

if (( native_mtp )) && [[ -n "${CORE_ORTHRUS_BASELINE:-}" ]]; then
    orth_identity="$GIT_REV/$pypto_id/$head_hash/orthrus/tp4"
    if [[ -n "${orthrus_source_id:-}" ]]; then orth_identity="$orth_identity/deepspec-verifier-$orthrus_source_id"; fi
    if [[ "$BENCH_SUITE" == agentx ]]; then
        cp "$BENCH_STATE/aiperf/${AGENTX_TRACE_RECEIPT:-trace-weka-full.json}" "$RUN_DIR/agentx-trace.json"
        "$BENCH_PYTHON" reuse_orthrus.py "$CORE_ORTHRUS_BASELINE" "$RUN_DIR" \
            "$NPU_DEVICES" "$CONCURRENCY" "$head_hash" "$orth_identity" --agentx
    else
        BENCH_HOST=$(hostname) "$BENCH_PYTHON" reuse_orthrus.py "$CORE_ORTHRUS_BASELINE" "$RUN_DIR" \
            "$NPU_DEVICES" "$CONCURRENCY" "$head_hash" "$orth_identity"
        if "$BENCH_PYTHON" -c 'import json,sys; sys.exit(bool(json.load(open(sys.argv[1]))["reports"]))' "$RUN_DIR/orth-reuse.json"; then
            "$BENCH_PYTHON" -c 'from pathlib import Path; import sys,json; from prepare import write_json; p=Path(sys.argv[1]); write_json(p/"kv-effective.json",json.loads((p/"orth-reuse.json").read_bytes())["plan"])' "$RUN_DIR"
            printf 'SKIPPED_KV\n' >"$RUN_DIR/resource-status.txt"
            exit 0
        fi
    fi
    remaining=()
    for arm in "${arms[@]}"; do
        [[ "$arm" != orthrus ]] || continue
        remaining+=("$arm")
    done
    arms=("${remaining[@]}")
fi

if [[ "${CORE_PR27_SMOKE:-0}" == 1 ]]; then arms=(mtp3); fi

phase_lock=0
if (( ${#cpu_opts[@]} )); then
    if [[ "${TP4_ALLOW_PARALLEL_STARTUP:-0}" == 1 ]]; then
        echo "Cross-group startup barrier disabled; card locks and CPU affinity remain active."
        printf 'independent-startup\n' >"$RUN_DIR/startup-policy.txt"
    else
        phase_lock=1
    fi
fi
if [[ ( "$strict_retake" == 1 || "${CORE_DEEPSPEC_WIDE_RETAKE:-0}" == 1 || "${TP4_ACCEPTANCE_8688:-0}" == 1 ) && "${arms[*]}" != orthrus ]]; then
    echo "Strict retake must launch Orthrus only" >&2; exit 2
fi
failures=()
for arm in "${arms[@]}"; do
    if [[ -n "$core" && "$arm" == orthrus && -f "$RUN_DIR/kv-effective.json" ]] &&
        "$BENCH_PYTHON" -c 'import json,sys; sys.exit(any(v["status"] == "READY" for v in json.load(open(sys.argv[1])).values()))' "$RUN_DIR/kv-effective.json"; then
        printf 'SKIPPED_KV\n' >"$RUN_DIR/resource-status.txt"
        echo "Both arms skipped. See $RUN_DIR/kv-effective.json"
        exit 0
    fi
    arm_concurrency=$CONCURRENCY
    if [[ "$arm" == orthrus-m64 ]]; then arm_concurrency=8; fi
    wait_for_cards
    if (( phase_lock )); then
        # Both groups can compile together or measure together, never across phases.
        exec 5>"$lock_dir/start-0123" 6>"$lock_dir/start-4567"
        if [[ "$group" == 0123 ]]; then startup_fd=5; else startup_fd=6; fi
        echo "Waiting for cross-group startup barrier: $lock_dir/start-$group"
        flock -x "$startup_fd"
    fi
    printf '\nStarting %s on physical cards %s\n' "$arm" "$NPU_DEVICES"
    if [[ "$arm" == mtp3 ]]; then
        container="qwen38-deepspec-${PORT}-$$"
        identity="$mtp_identity"
        if [[ -n "$core" ]]; then identity="$identity/core-$profile_id"; fi
        if (( wave_bp && native_mtp )); then identity="$identity/wave2-$profile_id"; fi
        if (( native_mtp )); then
            (start_pypto mtp3) >>"$RUN_DIR/mtp3-server.log" 2>&1 &
        else
            (start_vllm) >>"$RUN_DIR/mtp3-server.log" 2>&1 &
        fi
    else
        [[ -z "$PYPTO_IMAGE" ]] || container="qwen38-deepspec-pypto-${PORT}-$$"
        identity="$GIT_REV/$pypto_id/${head_hash:-}/$arm/tp4"
        if [[ "$arm" == orthrus* && -n "${orthrus_source_id:-}" ]]; then
            identity="$identity/deepspec-verifier-$orthrus_source_id"
        fi
        if [[ -n "${overlay:-}" ]]; then
            identity="$identity/agentx-chat-$(sha256sum agentx-chat-ignore-eos.patch | cut -d ' ' -f1)"
        fi
        if [[ -n "$core" ]]; then
            identity="$identity/core-$profile_id"
        elif (( wave_bp )); then
            identity="$identity/wave2-$profile_id"
        elif [[ "$arm" == orthrus && "$EVAL_CONTEXT" == 262144 ]]; then
            identity="$identity/narrow-tail-and-fused-vocab-${TP4_LONG_FUSED_VOCAB:-0}"
        fi
        if [[ "$diagnose" == 1 ]]; then
            identity="$identity/diagnostic-trace"
            echo "Diagnostic graph trace enabled. Exclude this run from performance comparisons."
        fi
        (start_pypto "$arm") >>"$RUN_DIR/$arm-server.log" 2>&1 &
    fi
    server_pid=$!
    healthy=0
    start_wait=$SECONDS
    next_progress=60
    while (( SECONDS - start_wait < 2400 )); do
        if ! kill -0 "$server_pid" 2>/dev/null; then
            server_status=0
            wait "$server_pid" || server_status=$?
            printf '%s exited during startup (exit %s). See %s/%s-server.log\n' \
                "$arm" "$server_status" "$RUN_DIR" "$arm" >&2
            tail -n 16 "$RUN_DIR/$arm-server.log" >&2
            exit 1
        fi
        if curl --noproxy '*' --silent --fail --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
            healthy=1
            break
        fi
        if (( SECONDS - start_wait >= next_progress )); then
            printf 'Waiting for %s health: %ss elapsed. Server log: %s/%s-server.log\n' \
                "$arm" "$((SECONDS-start_wait))" "$RUN_DIR" "$arm"
            next_progress=$((SECONDS-start_wait+60))
        fi
        sleep 2
    done
    [[ "$healthy" == 1 ]] || { printf "%s health check timed out after 2400s\n" "$arm" >&2; exit 1; }
    if [[ "$arm" == orthrus && ( "${CORE_DYNAMIC_QUICK:-0}" == 1 || "${CORE_ULTIMATE:-0}" == 1 ) ]]; then
        curl --noproxy '*' --silent --fail --max-time 10 "http://127.0.0.1:$PORT/metrics" >"$RUN_DIR/dynamic-ready.json"
        "$BENCH_PYTHON" - "$RUN_DIR/dynamic-ready.json" "${CORE_ULTIMATE:-0}" "${CORE_DEEPSPEC_WIDE_RETAKE:-0}" <<'PYDYNAMIC'
import json, sys
spec = json.load(open(sys.argv[1]))['tp4']['speculative']
if spec.get('dynamic_width', {}).get('widths') != [4, 8, 16] or spec.get('entropy_wave_packing') is not True:
    raise SystemExit('Dynamic block and entropy wave packing did not initialize')
if sys.argv[2] == '1':
    cache = json.load(open(sys.argv[1]))['tp4']['cache']
    if spec.get('host_prefix_mirror_active') is not False or any(cache.get(k) != 0 for k in ('host_snapshot_spills','host_snapshot_restores')):
        raise SystemExit('Host prefix mirror is not confirmed disabled')
if sys.argv[3] == '1':
    if set(spec.get('wide_short_graphs', [])) != {'L16/K8', 'L32/K4'}:
        raise SystemExit('Both DeepSpec wide single-wave graphs must be registered')
    print('Runtime verified: both wide short single-wave graphs', flush=True)
print('Runtime verified: dynamic K4/K8/K16 and entropy wave packing', flush=True)
PYDYNAMIC
    fi
    if (( phase_lock )); then
        flock -u "$startup_fd"
        echo "Waiting for other startup to finish before timing $arm"
        flock -s 5
        flock -s 6
    fi
    if [[ "${ARTICLE_SMOKE:-0}" == 1 ]]; then
        bash article-client.sh "$arm" "$PORT"
    elif [[ "$BENCH_SUITE" == deepspec ]]; then
        capture_hbm ready
        bench bench.py "$arm" "${core_args[@]}" --fixture "$RUN_DIR/fixture.json" --output "$RUN_DIR" \
            --cards "$NPU_DEVICES" --url "http://127.0.0.1:$PORT" --concurrency "$arm_concurrency" \
            --orthrus-runtime-devices "$pypto_devices" \
            --launch-identity "$identity" --ready-timeout 10 "${smoke_flag[@]}" "${length_args[@]}"
    else
        if [[ ! -d "$RUN_DIR/$arm" || "$BENCH_SUITE" == agentx ]]; then
            deployed_step=$STEP_BUDGET
            if [[ "$arm" == mtp3 ]] && (( ! native_mtp )); then deployed_step=$vllm_step; fi
            bench - "$RUN_DIR/$arm-deployment.json" "$arm" "$NPU_DEVICES" "$MODEL_ROOT" "$identity" "${head_hash:-}" "$EVAL_CONTEXT" "$prefix_flag" "$deployed_step" "$KV_BUDGET" "$slots" <<'PYMETA'
import json, hashlib, os, socket, sys
from pathlib import Path
result, arm, cards, model, software, head, context, prefix, step, kv, slots = sys.argv[1:]
root = Path(model)
def digest(file):
    return hashlib.sha256((root / file).read_bytes()).hexdigest()
data = dict(arm=arm, host=os.getenv("BENCH_HOST") or socket.gethostname(),
            physical_cards=list(map(int, cards.split(","))), tp=4, dp=1, pd_mode="pd-hybrid",
            model_index_sha256=digest("model.safetensors.index.json"),
            tokenizer_sha256=digest("tokenizer.json"), software=software,
            model_context=int(context), max_active=int(slots), prefix_cache=prefix == "--enable-prefix-caching",
            step_budget=int(step), pypto_kv_admission_tokens=int(kv) if arm != "mtp3" or os.getenv("CORE_MTP_BACKEND") == "pypto" else None)
if arm == "mtp3" and os.getenv("CORE_MTP_BACKEND") == "pypto":
    import native_mtp
    data["mtp_flags"] = native_mtp.flags(int(slots), int(step))
if arm == "orthrus":
    data["head_sha256"] = head
    config_path = Path(result).parent / "pypto-config.json"
    if config_path.is_file():
        data["orthrus_config"] = json.loads(config_path.read_bytes()).get("orthrus")

launch = Path(result).parent / "pypto-work/agentx-launch.json"
if launch.is_file():
    data["server_launch"] = json.loads(launch.read_bytes())
    config_file = Path(result).parent / ("mtp3-config.json" if arm == "mtp3" else "pypto-config.json")
    data["effective_config"] = json.loads(config_file.read_bytes())
Path(result).write_text(json.dumps(data, indent=2) + "\n")
PYMETA
            # The client container has no NPU devices.
            client_opts=(--rm --pull=never --network=host --user "$(id -u):$(id -g)"
                --entrypoint "$AIPERF_CLIENT/bin/python"
                -e CORE_MTP_BACKEND -e CORE_PR27 -e CORE_PR28 -e CORE_PR28_AGENTX_FIXED -e CORE_ULTIMATE -e AGENTX_SCHED_ARM -e AGENTX_FIFO_COMPARE -e AGENTX_SEALED -e AGENTX_DIAG -e AGENTX_LIGHT_CAPTURE -e AGENTX_FIXED32 -e AGENTX_DURATION_SECONDS -e AGENTX_PROBE -e HOME=/tmp -e PYTHONPATH= -e PYTHONNOUSERSITE=1 -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1
                -e "HF_HOME=$BENCH_STATE/aiperf" -e "HF_HUB_CACHE=$BENCH_STATE/aiperf/hub"
                -e NO_PROXY=localhost,127.0.0.1 -e no_proxy=localhost,127.0.0.1
                -v "$BENCH_STATE/aiperf:$BENCH_STATE/aiperf" -v "$PWD:$PWD:ro"
                -v "$RUN_DIR:$RUN_DIR")
            client_args=(--aiperf "$AIPERF_CLIENT/bin/aiperf" --url "http://127.0.0.1:$PORT" --out "$RUN_DIR/$arm")
            if [[ "$BENCH_SUITE" == agentx ]]; then
                if [[ "${AGENTX_LIGHT_CAPTURE:-0}" == 1 ]]; then
                    [[ "$CONCURRENCY" =~ ^[0-9]+$ ]] || { echo "Use separate AgentX captures per client concurrency" >&2; exit 2; }
                    "$BENCH_PYTHON" agentx_capture.py "$RUN_DIR/$arm/c$CONCURRENCY"                         "http://127.0.0.1:$PORT" "$NPU_DEVICES" "$npu_smi" &
                    sampler_pid=$!
                fi
                client_opts+=(
                    -e AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800
                    -e AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800
                    -e "AIPERF_DATASET_MMAP_CACHE_DIR=${AGENTX_MMAP_CACHE_DIR:-$BENCH_STATE/aiperf/mmap}"
                )
                docker run "${cpu_opts[@]}" "${client_opts[@]}" "$VLLM_IMAGE" "$PWD/blueprint-agentx.py" \
                    "${client_args[@]}" --trace "$BENCH_STATE/aiperf/${AGENTX_TRACE_RECEIPT:-trace-weka-full.json}" --concurrency "$CONCURRENCY" \
                    --deployment "$RUN_DIR/$arm-deployment.json" || failures+=("$arm")
            else
                docker run "${cpu_opts[@]}" "${client_opts[@]}" "$VLLM_IMAGE" "$PWD/blueprint.py" run \
                    "${client_args[@]}" --plan "$RUN_DIR/blueprint-plan.json" --profile "$BLUEPRINT_PROFILE" \
                    --deployment "$RUN_DIR/$arm-deployment.json" || failures+=("$arm")
            fi
        else
            printf 'Existing Blueprint plan for %s. Use a fresh directory for a rerun.\n' "$arm" >&2
            exit 2
        fi
    fi
    capture_hbm end
    cleanup
    if [[ "$BENCH_SUITE" == agentx && "${AGENTX_LIGHT_CAPTURE:-0}" == 1 ]] &&
        "$BENCH_PYTHON" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); sys.exit(not (p.is_file() and json.loads(p.read_bytes())["valid"]))' "$RUN_DIR/$arm/c$CONCURRENCY/validation.json"; then
        # Preserve diagnostics for failures; discard successful-run verbose device logs.
        rm -f "$RUN_DIR/$arm-server.log"
        rm -rf "$RUN_DIR/pypto-work/ascend-log"
    fi
    if (( phase_lock )); then exec 5>&- 6>&-; fi
done
if [[ "${CORE_PR27_SMOKE:-0}" == 1 ]]; then
    "$BENCH_PYTHON" wave7-summary.py --smoke "$RUN_DIR"
    printf 'PASS\n' >"$RUN_DIR/resource-status.txt"
    exit 0
fi
if [[ "$BENCH_SUITE" == deepspec && -d "$RUN_DIR/mtp3" && -d "$RUN_DIR/orthrus" ]]; then
    report_args=()
    if (( use_m64 )); then report_args=(--include-m64); fi
    bench bench.py report "${core_args[@]}" --output "$RUN_DIR" --concurrency "$CONCURRENCY" \
        "${smoke_flag[@]}" "${report_args[@]}" "${length_args[@]}"
elif [[ "$BENCH_SUITE" == agentx && -d "$RUN_DIR/mtp3" && -d "$RUN_DIR/orthrus" ]]; then
    bench blueprint-agentx.py --summarize "$RUN_DIR"
elif [[ "$BENCH_SUITE" == blueprint && -d "$RUN_DIR/ar" && -d "$RUN_DIR/mtp3" && -d "$RUN_DIR/orthrus" ]]; then
    bench blueprint.py summarize --plan "$RUN_DIR/blueprint-plan.json" --profile "$BLUEPRINT_PROFILE" --out "$RUN_DIR"
fi
if (( ${#failures[@]} )); then
    printf 'Failed benchmark arms: %s\n' "${failures[*]}" >&2
    exit 1
fi
