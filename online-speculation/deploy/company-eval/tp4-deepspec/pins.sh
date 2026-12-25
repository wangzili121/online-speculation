#!/usr/bin/env bash
BENCH_STATE=${BENCH_STATE:-/workspace/models/wangzili/orthrus-eval-work/tp4-deepspec}
PYPTO_URL=${PYPTO_URL:-https://github.com/wangzili121/Qwen3.8-27B.git}
M64_SOURCE_REV=5037927d13076bea6e75ca4002db9eac98263d4b
WAVE7_SOURCE_REV=b12c3e7076c3a3c99ee6a46332cc6e015e344722
PREFILL_SOURCE_REV=63493da436dfa375ec69951931850ff28f8f2221
BALANCED_PREFILL_SOURCE_REV=3ead0efb085b03286be54b41b37edadde9d029a4
CORE_SOURCE_REV=$WAVE7_SOURCE_REV
if [[ "${CORE_PREFILL_RETAKE:-0}" == 1 ]]; then
    CORE_SOURCE_REV=$PREFILL_SOURCE_REV
    if [[ "${CORE_BALANCED_RETAKE:-0}" == 1 ]]; then CORE_SOURCE_REV=$BALANCED_PREFILL_SOURCE_REV; fi
fi
PR27_SOURCE_REV=6b92820d710279e443614bd197ee8af150765760
PR28_SOURCE_REV=27b5d34e7ba4cc5dcc472c8e8fd0e436c82d43bf
PR23_LATEST_REV=373dcafaf527f77e8af1cbb2a216c7bc36d83a91
PR23_AGENTX_FIXED_REV=de2fd45cd5fd32b4d3c26e525f8407d5d0cfc585
PR23_AGENTX_PREFIX_REV=37467806b838722a0897eb27a6a8b7e13b8dd2b8
PR23_AGENTX_WAVE_REV=6d7e1bd0e98f3a34a4f52e67bf5759f08e15700f
PR23_AGENTX_DUAL_REV=f616e3ea593e14153bee23790890d04f0ee1c03c
PR23_DYNAMIC_QUICK_REV=6780b521cfa401716e449afa08ff73c43d777699
ULTIMATE_SOURCE_REV=1a5426883d7820c0ebd17d40c92b8218718e0e89
AGENTX_FIFO_REV=8688d8337de4c776bf4818ff343775e0ffd3b249
AGENTX_SEALED_REV=b3bfd0815d5e1f2fe687b5290888f1532bbd25cb
AGENTX_DIAG_REV=d0d9bedcfefc0dae38b5cef63567d7c047f042f9
AGENTX_SCHED_REV=ac7ee494bce4509615f5b7d04e78c7ac9f1a9084
DEEPSPEC_WIDE_RETAKE_REV=85db479bc441bef70819ff92b30fce68e99d3615
if [[ "${CORE_PR28:-0}" == 1 ]]; then
    CORE_SOURCE_REV=$PR23_LATEST_REV
    if [[ "${CORE_PR28_AGENTX_FIXED:-0}" == 1 || "${CORE_PR28_RING_FIX:-0}" == 1 ]]; then CORE_SOURCE_REV=$PR23_AGENTX_FIXED_REV; fi
    if [[ "${CORE_PR28_AGENTX_FIXED:-0}" == 1 && "${CORE_PR28_AGENTX_PREFIX_FIX:-0}" == 1 ]]; then CORE_SOURCE_REV=$PR23_AGENTX_PREFIX_REV; fi
    if [[ "${CORE_PR28_AGENTX_FIXED:-0}" == 1 && "${CORE_PR28_AGENTX_PREFIX_FIX:-0}" == 1 && -n "${CORE_PR28_AGENTX_NEXT_REV:-}" ]]; then
        [[ "$CORE_PR28_AGENTX_NEXT_REV" == "$PR23_AGENTX_WAVE_REV" ]] || { echo 'AgentX wave retake must use the validated 6d7e1bd revision' >&2; return 2; }
        CORE_SOURCE_REV=$PR23_AGENTX_WAVE_REV
    fi
    if [[ "${CORE_PR28_AGENTX_FIXED:-0}" == 1 && "${CORE_PR28_AGENTX_DUAL_F616:-0}" == 1 ]]; then CORE_SOURCE_REV=$PR23_AGENTX_DUAL_REV; fi
    if [[ "${CORE_DYNAMIC_QUICK:-0}" == 1 ]]; then CORE_SOURCE_REV=$PR23_DYNAMIC_QUICK_REV; fi
    if [[ "${CORE_ULTIMATE:-0}" == 1 ]]; then
        CORE_ULTIMATE_REV=${CORE_ULTIMATE_REV:-$ULTIMATE_SOURCE_REV}
        expected_ultimate_rev=$ULTIMATE_SOURCE_REV
        if [[ "${CORE_DEEPSPEC_WIDE_RETAKE:-0}" == 1 ]]; then expected_ultimate_rev=$DEEPSPEC_WIDE_RETAKE_REV; fi
        if [[ "${CORE_AGENTX_SCHED_COMPARE:-0}" == 1 ]]; then expected_ultimate_rev=$AGENTX_SCHED_REV; fi
        if [[ "${AGENTX_DIAG:-0}" == 1 ]]; then expected_ultimate_rev=$AGENTX_DIAG_REV; fi
        if [[ "${AGENTX_SEALED:-0}" == 1 ]]; then expected_ultimate_rev=$AGENTX_SEALED_REV; fi
        if [[ "${AGENTX_FIFO_COMPARE:-0}" == 1 ]]; then expected_ultimate_rev=$AGENTX_FIFO_REV; fi
        [[ "$CORE_ULTIMATE_REV" == "$expected_ultimate_rev" ]] || { echo 'Unexpected ultimate campaign pin' >&2; return 2; }
        CORE_SOURCE_REV=$CORE_ULTIMATE_REV
    fi
    PR27_SOURCE_REV=$PR28_SOURCE_REV
fi
PYPTO_REV=${PYPTO_REV:-$M64_SOURCE_REV}
PYPTO_REPO=${PYPTO_REPO:-$BENCH_STATE/serving-$PYPTO_REV}
PYPTO_SUBDIR=pypto-serving-qwen3.8-27B-tp4
HEAD_CONVERTER_REV=cf702309e9826679bf89e4c6a8bb3354e10c9182
HEAD_CONVERTER_SUBDIR=pypto-serving-qwen3.8-27B
HEAD_CONVERTER_DIR="$BENCH_STATE/converter-$HEAD_CONVERTER_REV"
PYPTO_CORE_PIN=98752784548b777b2377a9084411c3716eb341d6
SIMPLER_PIN=c1f89ea431f5306f78c0e4ab9573c829756d7f1e
PTOAS_VERSION=0.65
VLLM_A2_TAG=v0.32.0rc1
VLLM_A2_IMAGE_ID=sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1
VLLM_IMAGE=${VLLM_IMAGE:-quay.io/ascend/vllm-ascend:$VLLM_A2_TAG}

vllm_image_id() {
    local info platform image_id
    info=$(docker image inspect --format '{{.Os}}/{{.Architecture}} {{.Id}}' "$VLLM_IMAGE") || return
    read -r platform image_id <<<"$info"
    if [[ "$platform" != linux/arm64 || -z "$image_id" ]]; then
        printf 'Expected linux/arm64 vLLM image, found %s\n' "$info" >&2
        return 1
    fi
    if [[ "$VLLM_IMAGE" == */ascend/vllm-ascend:"$VLLM_A2_TAG" && "$image_id" != "$VLLM_A2_IMAGE_ID" ]]; then
        printf 'Unexpected ARM64 image for %s: %s (expected %s)\n' "$VLLM_IMAGE" "$image_id" "$VLLM_A2_IMAGE_ID" >&2
        return 1
    fi
    printf '%s\n' "$image_id"
}
