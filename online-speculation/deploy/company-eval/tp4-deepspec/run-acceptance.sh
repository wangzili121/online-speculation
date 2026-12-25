#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export WORK=/workspace/models/wangzili/orthrus-eval-work
export TP4_ACCEPTANCE_8688=1 CORE_ULTIMATE=1 CORE_PR28=1 AGENTX_FIFO_COMPARE=1
export CORE_ULTIMATE_REV=8688d8337de4c776bf4818ff343775e0ffd3b249
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B HEAD_PT=/workspace/models/wangzili/best_tpf_draft
unset ULTIMATE_GROUP ULTIMATE_REUSE_ROOT CORE_FROZEN_HEAD PYPTO_IMAGE PYPTO_REV PYPTO_REPO
unset CORE_AGENTX_SCHED_COMPARE AGENTX_SEALED AGENTX_DIAG AGENTX_SCHED_ARM CORE_DEEPSPEC_WIDE_RETAKE
unset TP4_ORTHRUS_DECODE_QUOTA_MIN TP4_ORTHRUS_SCHEDULE_MODE TP4_ORTHRUS_MAX_OVERTAKES TP4_ORTHRUS_HARD_WAIT_S
case "$(hostname -s)" in
  node7) export BENCH_STATE="$WORK/tp4-deepspec" NPU_DEVICES=0,1,2,3 ;;
  node8) export BENCH_STATE="$WORK/tp4-ultimate-node8" ;;
  *) echo 'Expected node7 or node8'; exit 2 ;;
esac
source ./pins.sh
: "${RUN_DIR:?Set a new result directory}"
repo="$BENCH_STATE/serving-$CORE_SOURCE_REV"
mkdir -p "$repo"
[[ -d "$repo/.git" ]] || git init -q "$repo"
if [[ $(hostname -s) == node7 ]]; then
    if ! GIT_TERMINAL_PROMPT=0 git -C "$repo" -c http.version=HTTP/1.1 fetch --no-tags --depth 16 "$PYPTO_URL" refs/heads/4cardtp4; then
        git -C "$repo" -c core.sshCommand='ssh -o BatchMode=yes' fetch --no-tags --depth 16 \
           git@github.com:wangzili121/Qwen3.8-27B.git refs/heads/4cardtp4
    fi
else
    : "${PYPTO_SOURCE_BUNDLE:?Provide the verified incremental bundle from node7}"
    git -C "$repo" fetch -q --update-shallow "$BENCH_STATE/serving-$ULTIMATE_SOURCE_REV" "$ULTIMATE_SOURCE_REV"
    git -C "$repo" bundle verify "$PYPTO_SOURCE_BUNDLE"
    git -C "$repo" fetch -q "$PYPTO_SOURCE_BUNDLE" refs/heads/acceptance-8688d83
fi
[[ $(git -C "$repo" rev-parse FETCH_HEAD) == "$CORE_SOURCE_REV" ]] || { echo 'Unexpected serving revision'; exit 2; }
git -C "$repo" checkout -q --detach "$CORE_SOURCE_REV"
git -C "$repo" diff --quiet HEAD -- "$PYPTO_SUBDIR"
[[ $(cat "$repo/$PYPTO_SUBDIR/pypto.pin") == "$PYPTO_CORE_PIN" ]]
echo "Verified serving $CORE_SOURCE_REV"
if [[ $(hostname -s) == node7 ]]; then
    git -C "$repo" merge-base --is-ancestor "$ULTIMATE_SOURCE_REV" "$CORE_SOURCE_REV"
    git -C "$repo" update-ref refs/heads/acceptance-8688d83 "$CORE_SOURCE_REV"
    git -C "$repo" bundle create "$RUN_DIR/serving.bundle" refs/heads/acceptance-8688d83 "^$ULTIMATE_SOURCE_REV"
    exec bash run-ultimate.sh agentx
fi
exec bash run-ultimate-dual.sh
