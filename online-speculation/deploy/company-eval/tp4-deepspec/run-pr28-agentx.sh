#!/usr/bin/env bash
# AIPerf 0.13.0 AgentX PR28 baseline or capacity trials and formal paired runs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CORE_PR28=1 CORE_PR27=1 CORE_MTP_BACKEND=pypto CORE_WAVE5_PAIR=1
export AGENTX_LIGHT_CAPTURE=${AGENTX_LIGHT_CAPTURE:-1}
: "${RUN_DIR:?Set a new result directory}"
export AGENTX_CAMPAIGN=${AGENTX_CAMPAIGN:-mtp3-only}
export AGENTX_CONCURRENCIES=${AGENTX_CONCURRENCIES:-32,16}
export AGENTX_ORTHRUS_SLOTS=${AGENTX_ORTHRUS_SLOTS:-32}
export AGENTX_PREFIX_RETAKE=${AGENTX_PREFIX_RETAKE:-0}
unset CORE_PR28_AGENTX_PREFIX_FIX CORE_PR28_AGENTX_NEXT_REV
if [[ -n "${AGENTX_NEXT_REV:-}" ]]; then
    [[ "$AGENTX_PREFIX_RETAKE" == 1 && "$AGENTX_NEXT_REV" =~ ^[0-9a-f]{40}$ ]] ||
        { echo 'AGENTX_NEXT_REV requires an explicit full commit and the formal C32 retake' >&2; exit 2; }
    : "${AGENTX_RESERVE_REFERENCE:?Set the completed 3746780 C32 result}"
    AGENTX_RESERVE_REFERENCE=$(cd "$AGENTX_RESERVE_REFERENCE" && pwd -P)
    export AGENTX_RESERVE_REFERENCE CORE_PR28_AGENTX_NEXT_REV="$AGENTX_NEXT_REV"
fi
if [[ "$AGENTX_PREFIX_RETAKE" == 1 ]]; then
    [[ "$AGENTX_CAMPAIGN" == orthrus-only && "$AGENTX_CONCURRENCIES" == 32 && "$AGENTX_ORTHRUS_SLOTS" == 32 ]] ||
        { echo 'Prefix-fix retake requires Orthrus-only C32 with 32 service slots' >&2; exit 2; }
    : "${AGENTX_ORTHRUS_REFERENCE:?Set the previous 32-slot Orthrus C32 result}"
    : "${AGENTX_SLOTS8_REFERENCE:?Set the previous 8-slot Orthrus C32 result}"
    : "${AGENTX_C886_REFERENCE:?Set the previous c886ad8 C32 result}"
    AGENTX_ORTHRUS_REFERENCE=$(cd "$AGENTX_ORTHRUS_REFERENCE" && pwd -P)
    AGENTX_SLOTS8_REFERENCE=$(cd "$AGENTX_SLOTS8_REFERENCE" && pwd -P)
    AGENTX_C886_REFERENCE=$(cd "$AGENTX_C886_REFERENCE" && pwd -P)
    export AGENTX_ORTHRUS_REFERENCE AGENTX_SLOTS8_REFERENCE AGENTX_C886_REFERENCE CORE_PR28_AGENTX_PREFIX_FIX=1
    export AGENTX_LIGHT_CAPTURE=1
fi
if [[ "$AGENTX_ORTHRUS_SLOTS" != 32 ]]; then
    [[ "$AGENTX_ORTHRUS_SLOTS" == 8 && "$AGENTX_CAMPAIGN" == orthrus-only && "$AGENTX_CONCURRENCIES" == 32 ]] ||
        { echo "Eight slots are supported only for Orthrus-only AgentX client C32" >&2; exit 2; }
    : "${AGENTX_ORTHRUS_REFERENCE:?Set the previous 32-slot Orthrus C32 result}"
    AGENTX_ORTHRUS_REFERENCE=$(cd "$AGENTX_ORTHRUS_REFERENCE" && pwd -P)
    export AGENTX_ORTHRUS_REFERENCE
fi
case "$AGENTX_CONCURRENCIES" in 32|16|32,16) ;; *) echo "Expected AGENTX_CONCURRENCIES=32, 16 or 32,16" >&2; exit 2 ;; esac
IFS=, read -ra concurrencies <<<"$AGENTX_CONCURRENCIES"
unset CORE_PR28_AGENTX_FIXED CORE_PR28_RING_FIX AGENTX_FIXED32
case "$AGENTX_CAMPAIGN" in
    mtp3-only) ;;
    orthrus-only)
        : "${HEAD_PT:?Set updated HEAD_PT}" "${AGENTX_MTP3_BASELINE:?Set the completed PR28 MTP3 AgentX campaign}"
        export CORE_PR28_AGENTX_FIXED=1
        export TP4_ORTHRUS_COMPACT_HEAP=1 TP4_ORTHRUS_RESERVE_PREFILL=0
        AGENTX_MTP3_BASELINE=$(cd "$AGENTX_MTP3_BASELINE" && pwd -P)
        export AGENTX_MTP3_BASELINE
        ;;
    fixed32)
        : "${HEAD_PT:?Set updated HEAD_PT}" "${PRIOR_AGENTX_C32:?Set completed official C32 comparison}"
        export CORE_PR28_AGENTX_FIXED=1 AGENTX_FIXED32=1 AGENTX_LIGHT_CAPTURE=1
        export TP4_ORTHRUS_COMPACT_HEAP=1 TP4_ORTHRUS_RESERVE_PREFILL=0
        PRIOR_AGENTX_C32=$(cd "$PRIOR_AGENTX_C32" && pwd -P)
        export PRIOR_AGENTX_C32
        ;;
    fixed32-orthrus-only)
        : "${HEAD_PT:?Set updated HEAD_PT}" "${PRIOR_AGENTX_C32:?Set official 6d7e1bd C32 result}"
        [[ "$AGENTX_CONCURRENCIES" == 32 && "$AGENTX_ORTHRUS_SLOTS" == 32 ]] || { echo 'Fixed-tree replay requires C32 and 32 slots' >&2; exit 2; }
        export CORE_PR28_AGENTX_FIXED=1 AGENTX_FIXED32=1 AGENTX_LIGHT_CAPTURE=1
        export CORE_PR28_AGENTX_PREFIX_FIX=1 CORE_PR28_AGENTX_NEXT_REV=6d7e1bd0e98f3a34a4f52e67bf5759f08e15700f
        export TP4_ORTHRUS_COMPACT_HEAP=1 TP4_ORTHRUS_RESERVE_PREFILL=0
        PRIOR_AGENTX_C32=$(cd "$PRIOR_AGENTX_C32" && pwd -P)
        export PRIOR_AGENTX_C32
        ;;
    paired) : "${HEAD_PT:?Set updated HEAD_PT}"; export AGENTX_LIGHT_CAPTURE=0 ;;
    *) echo "Expected AGENTX_CAMPAIGN=mtp3-only, orthrus-only, fixed32, fixed32-orthrus-only or paired" >&2; exit 2 ;;
esac
source ./pins.sh
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export MODEL_ROOT=${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}
export NPU_DEVICES=4,5,6,7 HCCL_IF_BASE_PORT=42000
export HCCL_HOST_SOCKET_PORT_RANGE=42000-42099 HCCL_NPU_SOCKET_PORT_RANGE=42100-42199
export TP4_PARALLEL=1 TP4_ALLOW_PARALLEL_STARTUP=1 MAX_JOBS=8
export AGENTX_PORT=39070
export AGENTX_CLIENT_RECEIPT=client-pr28 AGENTX_TRACE_RECEIPT=trace-weka-256k.json AGENTX_PREFIX_ENTRIES=64
unset CORE_AGENTX_BASELINE CORE_ORTHRUS_BASELINE CORE_MTP_BASELINE CORE_PREFILL_RETAKE CORE_BALANCED_RETAKE TP4_MTP_PREFILL_PRESSURE TP4_HOST_PROFILE
mkdir -p "$RUN_DIR/tmp"
export RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
export TMPDIR="$RUN_DIR/tmp"
if [[ "${1:-}" != bound ]]; then
    export TP4_EVAL_CPUSET=$(python3 cpu_layout.py 4567)
    exec taskset -c "$TP4_EVAL_CPUSET" bash "$0" bound
fi
export TP4_BOUND_CPUS="$TP4_EVAL_CPUSET"
exec 8>"$RUN_DIR/.agentx-campaign.lock"
flock -n 8 || { echo 'AgentX campaign already running'; exit 2; }
campaign=$RUN_DIR
if [[ "$AGENTX_CAMPAIGN" == fixed32-orthrus-only ]]; then
    # Reserve the idle quartet without launching any process on its accelerators.
    lock_dir=${NPU_LOCK_DIR:-/tmp/qwen38-tp4-deepspec-${UID}}
    mkdir -p "$lock_dir"
    for c in 0 1 2 3; do
        exec {idle_fd}>"$lock_dir/npu${c}.lock"
        flock -n "$idle_fd" || { echo "Cannot reserve idle card $c" >&2; exit 2; }
    done
    snapshot=$(timeout 10s npu-smi info)
    for c in 0 1 2 3 4 5 6 7; do
        grep -Eq "No running processes found in NPU ${c}([[:space:]|]|$)" <<<"$snapshot" || { echo "Card $c is not confirmed idle" >&2; exit 2; }
    done
    echo 'All eight physical cards idle; 0-3 reserved idle for this campaign'
    cp agentx-fixed32-progress.py "$campaign/progress.py"
fi
mkdir -p "$BENCH_STATE"
exec 6>"$BENCH_STATE/pr28-bootstrap.lock"
flock -w 900 6 || { echo "Timed out waiting for shared source preparation" >&2; exit 2; }
revs=("$PR27_SOURCE_REV")
if [[ "$AGENTX_CAMPAIGN" == paired || "$AGENTX_CAMPAIGN" == fixed32 ]]; then revs+=("$CORE_SOURCE_REV"); fi
if [[ "$AGENTX_CAMPAIGN" == orthrus-only || "$AGENTX_CAMPAIGN" == fixed32-orthrus-only ]]; then revs=("$CORE_SOURCE_REV"); fi
for rev in "${revs[@]}"; do
    if [[ ! -f "$BENCH_STATE/serving-$rev/$PYPTO_SUBDIR/run.sh" || ! -s "$BENCH_STATE/pypto-image" ]]; then
        PYPTO_REV="$rev" PYPTO_REPO="$BENCH_STATE/serving-$rev" bash setup.sh
    fi
    [[ $(git -C "$BENCH_STATE/serving-$rev" rev-parse HEAD) == "$rev" ]]
    git -C "$BENCH_STATE/serving-$rev" diff --quiet HEAD -- "$PYPTO_SUBDIR"
done
export PYPTO_IMAGE=${PYPTO_IMAGE:-$(cat "$BENCH_STATE/pypto-image")}
flock -u 6
exec 6>&-
if [[ "$AGENTX_CAMPAIGN" != mtp3-only ]]; then
    export ORTHRUS_HEAD
    ORTHRUS_HEAD=$(bash prepare-head.sh)
    if [[ -f "$campaign/head-conversion.json" ]]; then
        cmp "$ORTHRUS_HEAD/conversion.json" "$campaign/head-conversion.json"
    else
        cp "$ORTHRUS_HEAD/conversion.json" "$campaign/head-conversion.json"
    fi
else
    unset ORTHRUS_HEAD CORE_AGENTX_SERVER_SLOTS
fi
bash setup-aiperf.sh agentx
run_case() {
    local arm=$1 conc=$2 kv=$3 duration=$4 probe=$5 dest=$6 grouped=0 window=0 policy=tail
    local fixed_profile=${CORE_PR28_AGENTX_FIXED:-0}
    if [[ "$arm" == mtp3 ]]; then fixed_profile=0; fi
    if (( conc > 8 )) && [[ "${CORE_AGENTX_SERVER_SLOTS:-32}" != 8 ]]; then grouped=1; fi
    if [[ "$arm" == orthrus ]]; then window=8192; policy=mean; fi
    mkdir -p "$dest"
    printf '%s\tC%s\t%s\t%s\tRUNNING\n' "$arm" "$conc" "$kv" "$duration" | tee -a "$campaign/status.tsv"
    RUN_DIR="$dest" AGENTX_CONCURRENCY="$conc" AGENTX_ARM="$arm" CORE_AGENTX_KV_BUDGET="$kv" CORE_PR28_AGENTX_FIXED="$fixed_profile" \
        AGENTX_DURATION_SECONDS="$duration" AGENTX_PROBE="$probe" CORE_GROUPED_CLOSED="$grouped" \
        CORE_PAGED_HISTORY_NZ=1 CORE_DRAFT_WINDOW_TOKENS="$window" CORE_DRAFT_WINDOW_POLICY="$policy" \
        bash run-agentx.sh 16
}
probe_arm() {
    local arm=$1 kv dest receipt
    shift
    for kv in "$@"; do
        dest="$campaign/probe/$arm-$kv"
        receipt="$dest/$arm/c32/validation.json"
        if [[ -f "$receipt" ]] && python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["probe_pass"])' "$receipt"; then
            echo "$kv" >"$campaign/$arm-kv.txt"
            return
        fi
        if run_case "$arm" 32 "$kv" 600 1 "$dest"; then
            if python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["probe_pass"])' "$receipt"; then
                echo "$kv" >"$campaign/$arm-kv.txt"
                printf '%s\tC32\t%s\t600\tPASS\n' "$arm" "$kv" | tee -a "$campaign/status.tsv"
                return
            fi
        fi
        # Reduce the pool only for explicit memory/capacity failures; preserve other faults.
        if { [[ -f "$receipt" ]] && python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(not ((s.get("peak_hbm_gib") or 0) >= 63))' "$receipt"; } ||
            { [[ -f "$dest/$arm-server.log" ]] && grep -qiE 'out of memory|memory allocation failed|alloc.*failed.*HBM|ACL_ERROR_RT_MEMORY_ALLOCATION' "$dest/$arm-server.log"; }; then
            printf '%s\tC32\t%s\t600\tCAPACITY_REJECTED\n' "$arm" "$kv" | tee -a "$campaign/status.tsv"
        else
            echo "Capacity trial failed for an unclassified reason: $dest" >&2
            return 1
        fi
    done
    echo "No safe tested C32 KV pool for $arm" >&2
    return 1
}
# The published PR28 32-slot, 1,835,008-token configuration is already validated upstream.
# Keep it unchanged also for the C16 client comparison, so all five speedups remain active.
if [[ "$AGENTX_CAMPAIGN" == mtp3-only ]]; then
    export CORE_AGENTX_SERVER_SLOTS=32
    printf '1835008\n' >"$campaign/mtp3-kv.txt"
    for c in "${concurrencies[@]}"; do
        dir="$campaign/formal-c$c"
        mkdir -p "$dir"
        run_case mtp3 "$c" 1835008 1800 0 "$dir/mtp3-run"
        ln -sfn mtp3-run/mtp3 "$dir/mtp3"
        AGENTX_DURATION_SECONDS=1800 python3 blueprint-agentx.py --summarize "$dir"
        python3 agentx-pr28-report.py "$dir" | tee "$dir/summary.tsv"
        python3 agentx-report-html.py "$campaign" --out "$campaign/agentx-report.html"
        printf 'mtp3\tC%s\t1835008\t1800\tPASS\n' "$c" | tee -a "$campaign/status.tsv"
    done
    echo "PR28 AgentX MTP3 baseline complete: $campaign"
    exit 0
fi
# Use the independently validated compact-heap configuration and the existing formal baseline.
if [[ "$AGENTX_CAMPAIGN" == orthrus-only ]]; then
    export CORE_AGENTX_SERVER_SLOTS="$AGENTX_ORTHRUS_SLOTS"
    trace="$BENCH_STATE/aiperf/$AGENTX_TRACE_RECEIPT"
    summary_opts=()
    reference_opts=()
    if [[ "$AGENTX_ORTHRUS_SLOTS" == 8 || "$AGENTX_PREFIX_RETAKE" == 1 ]]; then
        [[ "$campaign" != "$AGENTX_ORTHRUS_REFERENCE" && "$campaign" != "$AGENTX_ORTHRUS_REFERENCE/"* ]]
        cmp "$ORTHRUS_HEAD/conversion.json" "$AGENTX_ORTHRUS_REFERENCE/head-conversion.json"
        reference_opts+=(--orth-reference "$AGENTX_ORTHRUS_REFERENCE")
        printf '%s\n' "$AGENTX_ORTHRUS_REFERENCE" >"$campaign/orth-reference-source.txt"
        if [[ "$AGENTX_PREFIX_RETAKE" == 1 ]]; then
            [[ "$campaign" != "$AGENTX_SLOTS8_REFERENCE" && "$campaign" != "$AGENTX_SLOTS8_REFERENCE/"* ]]
            cmp "$ORTHRUS_HEAD/conversion.json" "$AGENTX_SLOTS8_REFERENCE/head-conversion.json"
            [[ "$campaign" != "$AGENTX_C886_REFERENCE" && "$campaign" != "$AGENTX_C886_REFERENCE/"* ]]
            cmp "$ORTHRUS_HEAD/conversion.json" "$AGENTX_C886_REFERENCE/head-conversion.json"
            reference_opts+=(--slots8-reference "$AGENTX_SLOTS8_REFERENCE" --c886-reference "$AGENTX_C886_REFERENCE")
            printf '%s\n' "$AGENTX_SLOTS8_REFERENCE" >"$campaign/slots8-reference-source.txt"
            printf '%s\n' "$AGENTX_C886_REFERENCE" >"$campaign/c886-reference-source.txt"
            if [[ -n "${AGENTX_NEXT_REV:-}" ]]; then
                [[ "$campaign" != "$AGENTX_RESERVE_REFERENCE" && "$campaign" != "$AGENTX_RESERVE_REFERENCE/"* ]]
                cmp "$ORTHRUS_HEAD/conversion.json" "$AGENTX_RESERVE_REFERENCE/head-conversion.json"
                reference_opts+=(--reserve-reference "$AGENTX_RESERVE_REFERENCE" --next-revision "$AGENTX_NEXT_REV")
                printf '%s\n' "$AGENTX_RESERVE_REFERENCE" >"$campaign/reserve-reference-source.txt"
            fi
        else
            summary_opts+=(--allow-slot-difference)
        fi
    fi
    [[ "$campaign" != "$AGENTX_MTP3_BASELINE" && "$campaign" != "$AGENTX_MTP3_BASELINE/"* ]]
    for c in "${concurrencies[@]}"; do
        python3 agentx-pr28-reuse.py "$AGENTX_MTP3_BASELINE" "$trace" "$MODEL_ROOT" --concurrency "$c" "${reference_opts[@]}"
    done
    printf '%s\n' "$AGENTX_MTP3_BASELINE" >"$campaign/mtp3-baseline-source.txt"
    printf '1638400\n' >"$campaign/orthrus-kv.txt"
    for c in "${concurrencies[@]}"; do
        dir="$campaign/formal-c$c"
        mkdir -p "$dir"
        ln -sfn "$AGENTX_MTP3_BASELINE/formal-c$c/mtp3" "$dir/mtp3"
        run_case orthrus "$c" 1638400 1800 0 "$dir/orthrus-run"
        ln -sfn orthrus-run/orthrus "$dir/orthrus"
        python3 agentx-pr28-reuse.py "$AGENTX_MTP3_BASELINE" "$trace" "$MODEL_ROOT" \
            --compare "$dir/orthrus" --concurrency "$c" "${reference_opts[@]}"
        AGENTX_DURATION_SECONDS=1800 python3 blueprint-agentx.py --summarize "$dir" "${summary_opts[@]}"
        python3 agentx-pr28-report.py "$dir" | tee "$dir/summary.tsv"
        python3 agentx-report-html.py "$campaign" --out "$campaign/agentx-report.html"
        {
            first=1
            for completed_c in 32 16; do
                summary="$campaign/formal-c$completed_c/summary.tsv"
                [[ -f "$summary" ]] || continue
                if (( first )); then cat "$summary"; first=0; else tail -n +2 "$summary"; fi
            done
        } >"$campaign/summary.tsv.tmp"
        mv "$campaign/summary.tsv.tmp" "$campaign/summary.tsv"
        if [[ "$AGENTX_PREFIX_RETAKE" == 1 ]]; then
            report_opts=()
            if [[ -n "${AGENTX_NEXT_REV:-}" ]]; then report_opts+=("$AGENTX_RESERVE_REFERENCE"); fi
            python3 agentx-pr28-prefix-report.py "$AGENTX_ORTHRUS_REFERENCE" "$AGENTX_SLOTS8_REFERENCE" "$AGENTX_C886_REFERENCE" "$campaign" "${report_opts[@]}"
        fi
        printf 'orthrus\tC%s\t1638400\t1800\tPASS\n' "$c" | tee -a "$campaign/status.tsv"
    done
    echo "Orthrus AgentX formal comparison complete: $campaign"
    exit 0
fi
# Complete fixed-tree custom replay. The 48h duration is only a stop guard.
if [[ "$AGENTX_CAMPAIGN" == fixed32 || "$AGENTX_CAMPAIGN" == fixed32-orthrus-only ]]; then
    export CORE_AGENTX_SERVER_SLOTS=32
    [[ "$campaign" != "$PRIOR_AGENTX_C32" && "$campaign" != "$PRIOR_AGENTX_C32/"* ]]
    cmp "$ORTHRUS_HEAD/conversion.json" "$PRIOR_AGENTX_C32/head-conversion.json"
    python3 - "$PRIOR_AGENTX_C32" "$CORE_SOURCE_REV" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])/"formal-c32"
for arm in ("mtp3","orthrus"):
    v=json.loads((root/arm/"c32/validation.json").read_bytes())
    d=json.loads((root/arm/"deployment.json").read_bytes())
    expected=sys.argv[2] if arm=="orthrus" else "27b5d34e7ba4cc5dcc472c8e8fd0e436c82d43bf"
    if (not v.get("valid") or v.get("submission_valid") is not True or d.get("physical_cards") != [4,5,6,7]
        or d.get("max_active") != 32 or not d.get("software","").startswith(expected+"/")):
        raise SystemExit(f"Official C32 prerequisite invalid: {arm}")
print("Both formal C32 prerequisites verified")
PY
    printf '%s\n' "$PRIOR_AGENTX_C32" >"$campaign/official-c32-source.txt"
    dir="$campaign/formal-c32"
    mkdir -p "$dir"
    # Run the repaired Orthrus first, freeze its manifest for the PR28 arm.
    run_case orthrus 32 1638400 172800 0 "$dir/orthrus-run"
    ln -sfn orthrus-run/orthrus "$dir/orthrus"
    python3 agentx-report-html.py "$campaign" --out "$campaign/agentx-32trees.html"
    printf 'orthrus\tC32\t1638400\t172800\tFIXED32_PASS\n' | tee -a "$campaign/status.tsv"
    if [[ "$AGENTX_CAMPAIGN" == fixed32-orthrus-only ]]; then
        echo "Fixed 32-tree Orthrus evaluation complete: $campaign"
        exit 0
    fi
    mkdir -p "$dir/mtp3-run"
    cp "$dir/orthrus/c32/fixed-trees.json" "$dir/mtp3-run/expected-fixed-trees.json"
    run_case mtp3 32 1835008 172800 0 "$dir/mtp3-run"
    ln -sfn mtp3-run/mtp3 "$dir/mtp3"
    python3 agentx-fixed32.py "$dir/orthrus/c32" "$dir/mtp3/c32" >"$campaign/fixed-comparison.json"
    AGENTX_DURATION_SECONDS=172800 python3 blueprint-agentx.py --summarize "$dir"
    python3 agentx-pr28-report.py "$dir" | tee "$campaign/summary.tsv"
    python3 agentx-report-html.py "$campaign" --out "$campaign/agentx-report.html"
    printf 'mtp3\tC32\t1835008\t172800\tFIXED32_PASS\n' | tee -a "$campaign/status.tsv"
    echo "Fixed 32-tree AgentX comparison complete: $campaign"
    exit 0
fi
# The upper candidate is the published PR28 MTP3 pool. Larger pools are not certified here.
probe_arm mtp3 1835008 1703936 1572864 1310720 1048576
probe_arm orthrus 1835008 1703936 1572864 1310720 1048576
for c in 32 8; do
    dir="$campaign/formal-c$c"
    mkdir -p "$dir"
    for arm in mtp3 orthrus; do
        kv=$(cat "$campaign/$arm-kv.txt")
        if [[ "$c" == 8 && "$kv" -gt 1048576 ]]; then kv=1048576; fi
        run_case "$arm" "$c" "$kv" 1800 0 "$dir/$arm-run"
        ln -sfn "$arm-run/$arm" "$dir/$arm"
        printf '%s\tC%s\t%s\t1800\tPASS\n' "$arm" "$c" "$kv" | tee -a "$campaign/status.tsv"
    done
    AGENTX_DURATION_SECONDS=1800 python3 blueprint-agentx.py --summarize "$dir"
    python3 agentx-pr28-report.py "$dir" | tee "$dir/summary.tsv"
done
